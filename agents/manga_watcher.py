"""मंगा वॉचर और सीरीज़ हिस्ट्री एजेंट:
1. एक बार में एक ही मंगा चैप्टर/बुक को पूरा प्रोसेस करवाता है।
2. series_history.json में हर सीरीज़ की हिस्ट्री रखता है।
3. रोज़ाना चेक करता है कि किसी पुरानी सीरीज़ का नया चैप्टर/नई बुक आई या नहीं,
   और AniList पब्लिक API से ट्रेंडिंग रीबर्थ/फ़ैंटेसी मंगा की लिस्ट अपडेट रखता है।"""
import datetime
import json
import os
import re

import requests

from . import drive
from .common import count, secret

HISTORY_FILE = "series_history.json"
TRENDING_FILE = "trending_recommendations.json"
ANILIST_URL = "https://graphql.anilist.co"
MANGADEX_API = "https://api.mangadex.org"


def _today_str():
    return datetime.datetime.utcnow().strftime("%Y-%m-%d")


def _natural_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text or "")]


def load_history():
    if drive.download(HISTORY_FILE, HISTORY_FILE):
        try:
            return json.load(open(HISTORY_FILE, encoding="utf-8"))
        except Exception:  # noqa
            pass
    return {"series": {}, "last_checked": None}


def save_history(hist):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=2)
    drive.upload(HISTORY_FILE)


def fetch_trending_manga(limit=10):
    """AniList पब्लिक API से ट्रेंडिंग रीबर्थ/फ़ैंटेसी/एक्शन मंगा और मनहवा लाता है।"""
    query = """
    query ($perPage: Int) {
      Page(page: 1, perPage: $perPage) {
        media(type: MANGA, sort: TRENDING_DESC, genre_in: ["Action", "Fantasy", "Adventure"]) {
          id
          title { romaji english }
          chapters
          status
          genres
          popularity
          siteUrl
        }
      }
    }
    """
    try:
        r = requests.post(
            ANILIST_URL,
            json={"query": query, "variables": {"perPage": limit}},
            timeout=20,
        )
        r.raise_for_status()
        items = r.json().get("data", {}).get("Page", {}).get("media", [])
        results = []
        for m in items:
            t = m.get("title") or {}
            results.append({
                "anilist_id": m.get("id"),
                "title": t.get("english") or t.get("romaji") or "Unknown",
                "chapters": m.get("chapters"),
                "status": m.get("status"),
                "genres": m.get("genres") or [],
                "url": m.get("siteUrl"),
            })
        payload = {"updated_at": _today_str(), "trending": results}
        with open(TRENDING_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        drive.upload(TRENDING_FILE)
        return results
    except Exception as e:  # noqa
        print(f"[watcher] ट्रेंडिंग मंगा फेच नहीं हो सका: {e}")
        return []


def list_drive_manga_files():
    """Drive फ़ोल्डर में मौजूद CBZ/ZIP/PDF मंगा फ़ाइलें क्रम से ढूँढता है।"""
    folder = secret("DRIVE_ROOT_ID")
    if not folder:
        return []
    q = f"'{folder}' in parents and trashed=false"
    res = drive._retry(
        lambda: drive._service().files().list(q=q, fields="files(id,name)", pageSize=200).execute()
    )
    files = [
        f["name"]
        for f in res.get("files", [])
        if f["name"].lower().endswith((".cbz", ".zip", ".pdf"))
        and not f["name"].lower().endswith("_panels.zip")
    ]
    return sorted(files, key=_natural_key)


def _series_key_from_filename(filename):
    stem = os.path.splitext(filename)[0]
    cleaned = re.sub(r"[\s_\-]*(ch|chapter|ep|vol|book|part)[\s_\-]*\d+.*$", "", stem, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_") or "manga"


def record_completed_tasks(q, hist):
    """पूरे हो चुके टास्क को series_history.json में सेव करता है और Drive पर कचरा साफ़ करता है।"""
    changed = False
    for t in q.get("tasks", []):
        if t.get("status") != "finished" or t.get("history_recorded"):
            continue
        mfile = t.get("manga_file")
        if not mfile:
            continue
        skey = t.get("series_id") or _series_key_from_filename(mfile)
        entry = hist["series"].setdefault(
            skey,
            {
                "title": t.get("series_title") or skey,
                "completed_files": [],
                "status": "ongoing",
                "mangadex_id": t.get("mangadex_id"),
                "last_chapter_num": 0,
            },
        )
        if mfile not in entry["completed_files"]:
            entry["completed_files"].append(mfile)
        entry["last_completed_at"] = _today_str()
        if t.get("chapter_num"):
            entry["last_chapter_num"] = max(float(entry.get("last_chapter_num", 0)), float(t["chapter_num"]))
        t["history_recorded"] = True
        changed = True
    return changed


def check_mangadex_new_chapters(hist):
    """अगर किसी सीरीज़ में mangadex_id जुड़ा है, तो नया चैप्टर रिलीज़ होने पर अलर्ट/रिकॉर्ड बनाता है।"""
    updates = []
    for skey, entry in hist.get("series", {}).items():
        mid = entry.get("mangadex_id")
        if not mid:
            continue
        try:
            r = requests.get(
                f"{MANGADEX_API}/manga/{mid}/feed",
                params={"translatedLanguage[]": ["en"], "order[chapter]": "desc", "limit": 5},
                timeout=20,
            )
            r.raise_for_status()
            for ch in r.json().get("data", []):
                attr = ch.get("attributes") or {}
                ch_str = attr.get("chapter")
                if not ch_str:
                    continue
                try:
                    ch_num = float(ch_str)
                except ValueError:
                    continue
                if ch_num > float(entry.get("last_chapter_num", 0)):
                    entry["latest_available_chapter"] = ch_num
                    entry["new_release_detected"] = _today_str()
                    entry["status"] = "new_release_available"
                    updates.append((skey, ch_num, ch.get("id")))
                    break
        except Exception as e:  # noqa
            print(f"[watcher] MangaDex चेक ({skey}) में समस्या: {e}")
    return updates


def sync_and_queue_next(q):
    """एक बार में एक ही सक्रिय मंगा टास्क रखता है; पिछला पूरा होते ही हिस्ट्री से अगला जोड़ता है।"""
    hist = load_history()
    hist_changed = record_completed_tasks(q, hist)

    today = _today_str()
    if hist.get("last_checked") != today:
        fetch_trending_manga(limit=10)
        check_mangadex_new_chapters(hist)
        hist["last_checked"] = today
        hist_changed = True

    active_count = count(q, "pending", "script_done", "audio_done", "clips_done")
    queue_changed = hist_changed

    if active_count == 0:
        known_files = {t.get("manga_file") for t in q.get("tasks", []) if t.get("manga_file")}
        drive_files = list_drive_manga_files()
        for fname in drive_files:
            if fname in known_files:
                continue
            skey = _series_key_from_filename(fname)
            was_waiting = skey in hist["series"]
            tid = re.sub(r"[^a-z0-9]+", "_", os.path.splitext(fname)[0].lower()).strip("_")
            if any(t["id"] == tid for t in q["tasks"]):
                tid = f"{tid}_{len(q['tasks']) + 1}"

            new_task = {
                "id": tid,
                "type": "manga",
                "series_id": skey,
                "manga_file": fname,
                "idea": f"{skey.replace('_', ' ').title()} - {fname}",
                "languages": ["hi", "en"],
                "format": "long",
                "reading_order": "rtl",
                "youtube_upload": True,
                "status": "pending",
            }
            if was_waiting:
                new_task["restarted_from_history"] = True
                hist["series"][skey]["status"] = "restarted_new_release"
                hist_changed = True
                print(f"[watcher] पुरानी सीरीज़ '{skey}' की नई फ़ाइल/बुक मिली — फिर से शुरू: {fname}")
            else:
                print(f"[watcher] नया मंगा क्यू में जोड़ा गया: {fname}")
            q["tasks"].append(new_task)
            queue_changed = True
            break  # एक बार में एक ही नया मंगा उठाएँ

    if hist_changed:
        save_history(hist)
    return q, queue_changed
