"""मंगा वॉचर और सीरीज़ हिस्ट्री एजेंट:
1. बिना Drive में मैनुअल फ़ाइल डाले MangaDex पब्लिक API से ट्रेंडिंग और नई रिलीज़ मंगा खोजता है।
2. एक बार में एक ही मंगा सीरीज़ का चैप्टर पूरा करवाता है; सीरीज़ के लेटेस्ट चैप्टर तक पहुँचते ही
   उसे `waiting_next_release` पर रखकर अगली ट्रेंडिंग सीरीज़ शुरू करता है।
3. रोज़ाना चेक करता है कि किसी पुरानी सीरीज़ का नया चैप्टर/नई बुक आई या नहीं, और आते ही
   उसे फिर से क्यू में जोड़ देता है।"""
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
HTTP_HEADERS = {"User-Agent": "ai-video-channel/1.0"}


def _today_str():
    return datetime.datetime.utcnow().strftime("%Y-%m-%d")


def _natural_key(text):
    return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", text or "")]


def _slugify(text):
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_") or "manga"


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


def discover_mangadex_trending(limit=15):
    """MangaDex पब्लिक API से लोकप्रिय एक्शन/फ़ैंटेसी/रीबर्थ मंगा व मनहवा की लिस्ट लाता है।"""
    try:
        r = requests.get(
            f"{MANGADEX_API}/manga",
            params={
                "limit": limit,
                "order[followedCount]": "desc",
                "availableTranslatedLanguage[]": ["en"],
                "contentRating[]": ["safe", "suggestive"],
                "hasAvailableChapters": "true",
            },
            headers=HTTP_HEADERS,
            timeout=25,
        )
        r.raise_for_status()
        out = []
        for item in r.json().get("data", []):
            attr = item.get("attributes") or {}
            titles = attr.get("title") or {}
            title = titles.get("en") or next(iter(titles.values()), "Unknown")
            orig_lang = (attr.get("originalLanguage") or "ja").lower()
            reading_order = "webtoon" if orig_lang in ("ko", "zh", "zh-hk") else "rtl"
            out.append({
                "mangadex_id": item["id"],
                "title": title,
                "original_language": orig_lang,
                "reading_order": reading_order,
            })
        return out
    except Exception as e:  # noqa
        print(f"[watcher] MangaDex ट्रेंडिंग लिस्ट फेच नहीं हुई: {e}")
        return []


def get_mangadex_chapters(mangadex_id, lang="en"):
    """MangaDex सीरीज़ के वे सभी चैप्टर्स क्रम से लौटाता है जिनके पेज MangaDex पर उपलब्ध हैं।"""
    r = requests.get(
        f"{MANGADEX_API}/manga/{mangadex_id}/feed",
        params={
            "translatedLanguage[]": [lang],
            "order[chapter]": "asc",
            "contentRating[]": ["safe", "suggestive"],
            "limit": 100,
        },
        headers=HTTP_HEADERS,
        timeout=25,
    )
    r.raise_for_status()
    chapters = []
    seen_nums = set()
    for ch in r.json().get("data", []):
        attr = ch.get("attributes") or {}
        if attr.get("externalUrl") or int(attr.get("pages") or 0) <= 0:
            continue
        ch_str = attr.get("chapter") or ""
        try:
            ch_num = float(ch_str)
        except ValueError:
            continue
        if ch_num in seen_nums:
            continue
        seen_nums.add(ch_num)
        chapters.append({
            "chapter_id": ch["id"],
            "chapter_num": ch_num,
            "chapter_str": ch_str,
            "title": (attr.get("title") or "").strip(),
        })
    chapters.sort(key=lambda c: c["chapter_num"])
    return chapters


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
    return _slugify(cleaned)


def record_completed_tasks(q, hist):
    """पूरे हो चुके टास्क को series_history.json में सेव करता है।"""
    changed = False
    for t in q.get("tasks", []):
        if t.get("status") != "finished" or t.get("history_recorded"):
            continue
        mfile = t.get("manga_file")
        mid = t.get("mangadex_id")
        if not mfile and not mid:
            continue
        skey = t.get("series_id") or (_series_key_from_filename(mfile) if mfile else _slugify(t.get("series_title")))
        entry = hist["series"].setdefault(
            skey,
            {
                "title": t.get("series_title") or skey.replace("_", " ").title(),
                "completed_files": [],
                "completed_chapters": [],
                "status": "ongoing",
                "mangadex_id": mid,
                "reading_order": t.get("reading_order", "rtl"),
                "last_chapter_num": -1.0,
            },
        )
        if mid and not entry.get("mangadex_id"):
            entry["mangadex_id"] = mid
        if mfile and mfile not in entry.get("completed_files", []):
            entry.setdefault("completed_files", []).append(mfile)
        if t.get("chapter_num") is not None:
            ch_num = float(t["chapter_num"])
            if ch_num not in entry.get("completed_chapters", []):
                entry.setdefault("completed_chapters", []).append(ch_num)
            entry["last_chapter_num"] = max(float(entry.get("last_chapter_num", -1.0)), ch_num)
        entry["last_completed_at"] = _today_str()
        t["history_recorded"] = True
        changed = True
    return changed


def check_mangadex_new_chapters(hist):
    """पुरानी/रुकी हुई सीरीज़ के लिए रोज़ाना चेक करता है कि नया चैप्टर रिलीज़ हुआ या नहीं।"""
    updates = []
    for skey, entry in hist.get("series", {}).items():
        mid = entry.get("mangadex_id")
        if not mid:
            continue
        try:
            chapters = get_mangadex_chapters(mid)
            last_done = float(entry.get("last_chapter_num", -1.0))
            newer = [c for c in chapters if c["chapter_num"] > last_done]
            if newer:
                nxt = newer[0]
                was_waiting = entry.get("status") == "waiting_next_release"
                entry["latest_available_chapter"] = newer[-1]["chapter_num"]
                entry["new_release_detected"] = _today_str()
                entry["status"] = "new_release_available" if was_waiting else "ongoing"
                updates.append((skey, nxt))
        except Exception as e:  # noqa
            print(f"[watcher] MangaDex चेक ({skey}) में समस्या: {e}")
    return updates


def _default_languages():
    raw = (secret("DEFAULT_LANGUAGES", "hi") or "hi").strip()
    langs = [x.strip() for x in raw.split(",") if x.strip()]
    return langs or ["hi"]


def _build_mangadex_task(skey, entry, ch, restarted=False):
    ch_label = ch["chapter_str"].replace(".", "_")
    tid = f"{skey}_ch{ch_label}"
    title = entry.get("title") or skey.replace("_", " ").title()
    ch_title = f" - {ch['title']}" if ch.get("title") else ""
    task = {
        "id": tid,
        "type": "manga",
        "series_id": skey,
        "series_title": title,
        "mangadex_id": entry["mangadex_id"],
        "mangadex_chapter_id": ch["chapter_id"],
        "chapter_num": ch["chapter_num"],
        "idea": f"{title} Chapter {ch['chapter_str']}{ch_title}",
        "languages": _default_languages(),
        "format": "long",
        "subtitles": False,
        "reading_order": entry.get("reading_order", "rtl"),
        "use_drive_media": False,
        "youtube_upload": True,
        "status": "pending",
    }
    if restarted:
        task["restarted_from_history"] = True
    return task


def _pick_next_mangadex_task(q, hist):
    """पहले चल रही/नई-रिलीज़ वाली सीरीज़ का अगला चैप्टर उठाता है, फिर नई ट्रेंडिंग सीरीज़।"""
    done_ch_ids = {t.get("mangadex_chapter_id") for t in q.get("tasks", []) if t.get("mangadex_chapter_id")}

    # 1. चल रही या नई रिलीज़ वाली पुरानी सीरीज़ को प्राथमिकता दें
    for skey, entry in hist.get("series", {}).items():
        mid = entry.get("mangadex_id")
        if not mid or entry.get("status") == "completed":
            continue
        try:
            chapters = get_mangadex_chapters(mid)
        except Exception:  # noqa
            continue
        last_done = float(entry.get("last_chapter_num", -1.0))
        pending_ch = [
            c for c in chapters
            if c["chapter_num"] > last_done and c["chapter_id"] not in done_ch_ids
        ]
        if pending_ch:
            restarted = entry.get("status") in ("waiting_next_release", "new_release_available")
            entry["status"] = "ongoing"
            return _build_mangadex_task(skey, entry, pending_ch[0], restarted=restarted), True
        # इस सीरीज़ के सारे उपलब्ध चैप्टर पूरे हो चुके हैं — नई रिलीज़ का इंतज़ार करें
        if entry.get("status") != "waiting_next_release":
            entry["status"] = "waiting_next_release"

    # 2. कोई नई ट्रेंडिंग सीरीज़ MangaDex से चुनें
    known_mids = {e.get("mangadex_id") for e in hist.get("series", {}).values() if e.get("mangadex_id")}
    for cand in discover_mangadex_trending(limit=15):
        mid = cand["mangadex_id"]
        if mid in known_mids:
            continue
        try:
            chapters = get_mangadex_chapters(mid)
        except Exception:  # noqa
            continue
        pending_ch = [c for c in chapters if c["chapter_id"] not in done_ch_ids]
        if not pending_ch:
            continue
        skey = _slugify(cand["title"])
        while skey in hist["series"]:
            skey = f"{skey}_{mid[:4]}"
        entry = {
            "title": cand["title"],
            "completed_files": [],
            "completed_chapters": [],
            "status": "ongoing",
            "mangadex_id": mid,
            "reading_order": cand["reading_order"],
            "last_chapter_num": -1.0,
        }
        hist["series"][skey] = entry
        print(f"[watcher] नई ट्रेंडिंग सीरीज़ चुनी गई: {cand['title']} ({cand['reading_order']})")
        return _build_mangadex_task(skey, entry, pending_ch[0], restarted=False), True

    return None, False


def sync_and_queue_next(q):
    """एक बार में एक ही सक्रिय मंगा टास्क रखता है; Drive या MangaDex से अपने-आप अगला चैप्टर जोड़ता है।"""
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
        # पहले Drive में मैनुअल रखी गई नई फ़ाइल देखें (अगर हो तो)
        known_files = {t.get("manga_file") for t in q.get("tasks", []) if t.get("manga_file")}
        for fname in list_drive_manga_files():
            if fname in known_files:
                continue
            skey = _series_key_from_filename(fname)
            was_waiting = skey in hist["series"]
            tid = _slugify(os.path.splitext(fname)[0])
            if any(t["id"] == tid for t in q["tasks"]):
                tid = f"{tid}_{len(q['tasks']) + 1}"
            new_task = {
                "id": tid,
                "type": "manga",
                "series_id": skey,
                "manga_file": fname,
                "idea": f"{skey.replace('_', ' ').title()} - {fname}",
                "languages": _default_languages(),
                "format": "long",
                "subtitles": False,
                "reading_order": "rtl",
                "use_drive_media": False,
                "youtube_upload": True,
                "status": "pending",
            }
            if was_waiting:
                new_task["restarted_from_history"] = True
                hist["series"][skey]["status"] = "ongoing"
                hist_changed = True
            q["tasks"].append(new_task)
            queue_changed = True
            break

    # अगर Drive से कोई नया टास्क नहीं मिला, तो सीधे MangaDex API से ऑटो-डाउनलोड टास्क बनाएँ
    if count(q, "pending", "script_done", "audio_done", "clips_done") == 0:
        md_task, md_hist_changed = _pick_next_mangadex_task(q, hist)
        if md_hist_changed:
            hist_changed = True
        if md_task is not None:
            q["tasks"].append(md_task)
            queue_changed = True
            print(f"[watcher] ऑटो-क्यू तैयार: {md_task['idea']}")

    if hist_changed:
        save_history(hist)
    return q, queue_changed
