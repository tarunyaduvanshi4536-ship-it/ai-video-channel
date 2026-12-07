"""YouTube अपलोड एजेंट: YouTube Data API v3 से हिंदी और इंग्लिश वीडियो
अपने-आप चैनल पर पब्लिश/शेड्यूल करता है।"""
import json
import os

from . import drive
from .common import secret

LANG_LABELS = {
    "hi": "Hindi",
    "en": "English",
}


def _youtube_service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    raw = (secret("YOUTUBE_TOKEN_JSON") or "").strip()
    if not raw and drive.download("youtube_token.json", "youtube_token.json"):
        raw = open("youtube_token.json", encoding="utf-8").read().strip()
    if not raw:
        return None

    info = json.loads(raw)
    for k in ("refresh_token", "client_id", "client_secret"):
        if k not in info:
            raise RuntimeError(f"YOUTUBE_TOKEN_JSON में '{k}' नहीं है")

    creds = Credentials(
        token=info.get("token") or info.get("access_token"),
        refresh_token=info["refresh_token"],
        token_uri=info.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=info["client_id"],
        client_secret=info["client_secret"],
        scopes=info.get("scopes"),
    )
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_video(svc, video_path, title, description, tags, lang="hi", privacy="private"):
    """YouTube पर Resumable Upload से एक वीडियो डालता है और Video ID लौटाता है।"""
    from googleapiclient.http import MediaFileUpload

    body = {
        "snippet": {
            "title": (title or "Manga Explainer")[:100],
            "description": (description or "")[:5000],
            "tags": [str(t) for t in (tags or [])[:25]],
            "categoryId": "24",  # Entertainment
            "defaultLanguage": lang,
            "defaultAudioLanguage": lang,
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=8 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = svc.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    vid = resp["id"]
    print(f"[youtube] अपलोड सफल ({lang}): https://youtu.be/{vid}")
    return vid


def upload_manga_videos(task, script_data, rendered_videos):
    """हिंदी और इंग्लिश दोनों वीडियो को एक ही चैनल पर अपलोड करता है।"""
    svc = _youtube_service()
    if svc is None:
        print("[youtube] YOUTUBE_TOKEN_JSON नहीं मिला — अपलोड छोड़कर वीडियो Drive पर रखा है")
        return {}

    privacy = (task.get("youtube_privacy") or secret("YOUTUBE_PRIVACY", "private") or "private").strip()
    meta_all = script_data.get("meta") or {}
    multi_lang = len(rendered_videos) > 1
    uploaded = {}

    for lang, video_path in rendered_videos.items():
        if not os.path.exists(video_path):
            continue
        meta = meta_all.get(lang) or {}
        base_title = meta.get("title") or task.get("idea") or task.get("manga_file") or task["id"]
        if multi_lang:
            label = LANG_LABELS.get(lang, lang.upper())
            title = f"{base_title} [{label}]"
        else:
            title = base_title
        desc = meta.get("description") or f"{base_title}\n\n#manga #{lang}"
        tags = meta.get("tags") or ["manga", "manhwa", "recap", lang]
        vid = upload_video(
            svc,
            video_path,
            title=title,
            description=desc,
            tags=tags,
            lang=lang,
            privacy=privacy,
        )
        uploaded[lang] = f"https://youtu.be/{vid}"

    return uploaded
