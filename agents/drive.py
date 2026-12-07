"""Google Drive में फ़ाइलें रखने-उठाने का काम।
आपके मौजूदा सीक्रेट्स DRIVE_TOKEN_JSON और DRIVE_ROOT_ID से चलता है।"""
import json
import os
import threading
import time

from .common import secret

_local = threading.local()


def _retry(fn, tries=3):
    """लंबे इंतज़ार के बाद पुराना कनेक्शन टूट जाता है (BrokenPipe)।
    ऐसे में हर थ्रेड के लिए सर्विस नई बनाकर काम दोबारा करते हैं।"""
    import httplib2

    for i in range(tries):
        try:
            return fn()
        except (OSError, httplib2.HttpLib2Error) as e:
            if i == tries - 1:
                raise
            print("Drive कनेक्शन टूटा, नया बना रहा हूँ:", repr(e))
            _local.svc = None
            time.sleep(3)


def _service():
    svc = getattr(_local, "svc", None)
    if svc is None:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        raw = secret("DRIVE_TOKEN_JSON")
        if not raw or not raw.strip():
            raise RuntimeError("DRIVE_TOKEN_JSON सीक्रेट खाली है या मिला नहीं")
        try:
            info = json.loads(raw.strip())
        except json.JSONDecodeError as e:
            raise RuntimeError("DRIVE_TOKEN_JSON सही JSON नहीं है (शुरू में { होना चाहिए): %s" % e)
        for k in ("refresh_token", "client_id", "client_secret"):
            if k not in info:
                raise RuntimeError("DRIVE_TOKEN_JSON में '%s' नहीं है" % k)
        creds = Credentials(
            token=info.get("token") or info.get("access_token"),
            refresh_token=info["refresh_token"],
            token_uri=info.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=info["client_id"],
            client_secret=info["client_secret"],
            scopes=info.get("scopes"),
        )
        svc = build("drive", "v3", credentials=creds, cache_discovery=False)
        _local.svc = svc
    return svc


def _find(name):
    folder = secret("DRIVE_ROOT_ID")
    q = f"name='{name}' and '{folder}' in parents and trashed=false"
    res = _retry(lambda: _service().files().list(q=q, fields="files(id)").execute())
    files = res.get("files", [])
    return files[0]["id"] if files else None


def download(name, dest):
    fid = _find(name)
    if not fid:
        return False
    def _get():
        from googleapiclient.http import MediaIoBaseDownload

        req = _service().files().get_media(fileId=fid)
        with open(dest, "wb") as f:
            dl = MediaIoBaseDownload(f, req)
            done = False
            while not done:
                _, done = dl.next_chunk()
    _retry(_get)
    return True


def upload(path, name=None):
    name = name or os.path.basename(path)
    fid = _find(name)
    def _put():
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(path, resumable=True)
        if fid:
            _service().files().update(fileId=fid, media_body=media).execute()
        else:
            body = {"name": name, "parents": [secret("DRIVE_ROOT_ID")]}
            _service().files().create(body=body, media_body=media, fields="id").execute()
    _retry(_put)


def delete(name):
    """Drive फ़ोल्डर से नाम के अनुसार फ़ाइल हटाता है (स्पेस बचाने के लिए)।"""
    fid = _find(name)
    if not fid:
        return False
    _retry(lambda: _service().files().delete(fileId=fid).execute())
    return True
