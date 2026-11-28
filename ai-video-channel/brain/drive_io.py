import io, json, os
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload, MediaIoBaseUpload


class Drive:
    FOLDER = "application/vnd.google-apps.folder"

    def __init__(self, token_json, root_id):
        creds = Credentials.from_authorized_user_info(json.loads(token_json))
        creds.refresh(Request())
        self.s = build("drive", "v3", credentials=creds, cache_discovery=False)
        self.root = root_id

    def children(self, parent):
        out, tok = [], None
        while True:
            r = self.s.files().list(
                q=f"'{parent}' in parents and trashed=false",
                fields="nextPageToken, files(id,name,mimeType)",
                pageSize=200, pageToken=tok).execute()
            out += r["files"]
            tok = r.get("nextPageToken")
            if not tok:
                return out

    def find(self, name, parent=None):
        for f in self.children(parent or self.root):
            if f["name"] == name:
                return f["id"]
        return None

    def ensure_folder(self, name, parent=None):
        parent = parent or self.root
        fid = self.find(name, parent)
        if fid:
            return fid
        meta = {"name": name, "mimeType": self.FOLDER, "parents": [parent]}
        return self.s.files().create(body=meta, fields="id").execute()["id"]

    def _send(self, media, name, parent):
        existing = self.find(name, parent)
        if existing:
            req = self.s.files().update(fileId=existing, media_body=media, fields="id")
        else:
            req = self.s.files().create(body={"name": name, "parents": [parent]},
                                        media_body=media, fields="id")
        resp = None
        while resp is None:
            _, resp = req.next_chunk()
        return resp["id"]

    def upload(self, path, parent, name=None):
        media = MediaFileUpload(path, resumable=True, chunksize=8 * 1024 * 1024)
        return self._send(media, name or os.path.basename(path), parent)

    def put_json(self, obj, parent, name):
        data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        media = MediaIoBaseUpload(io.BytesIO(data), mimetype="application/json", resumable=False)
        existing = self.find(name, parent)
        if existing:
            self.s.files().update(fileId=existing, media_body=media).execute()
        else:
            self.s.files().create(body={"name": name, "parents": [parent]}, media_body=media).execute()

    def download(self, file_id, dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with io.FileIO(dest, "wb") as fh:
            dl = MediaIoBaseDownload(fh, self.s.files().get_media(fileId=file_id),
                                     chunksize=8 * 1024 * 1024)
            done = False
            while not done:
                _, done = dl.next_chunk()

    def read_json(self, parent, name):
        fid = self.find(name, parent)
        if not fid:
            return None
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, self.s.files().get_media(fileId=fid))
        done = False
        while not done:
            _, done = dl.next_chunk()
        return json.loads(buf.getvalue().decode("utf-8"))

    def download_folder(self, parent, dest):
        paths = []
        for f in self.children(parent):
            if f["mimeType"] == self.FOLDER:
                continue
            p = os.path.join(dest, f["name"])
            self.download(f["id"], p)
            paths.append(p)
        return paths
