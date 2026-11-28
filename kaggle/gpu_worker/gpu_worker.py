# GPU WORKER: makes one image per scene, uploads each to Drive, then ends (GPU is released).
# The brain injects JOB_ID, DRIVE_ROOT_ID, DRIVE_TOKEN_JSON above this line before pushing.
import subprocess, sys, os, traceback
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers",
                "accelerate", "safetensors", "google-api-python-client", "google-auth"], check=False)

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


WORK = "/kaggle/working/job"
os.makedirs(WORK, exist_ok=True)
drive = Drive(DRIVE_TOKEN_JSON, DRIVE_ROOT_ID)
job_dir = drive.find(JOB_ID, drive.find("jobs"))


def set_stage(stage, msg=""):
    drive.put_json({"stage": stage, "msg": msg}, job_dir, "status.json")


def main():
    import torch
    from diffusers import StableDiffusionXLPipeline

    job = drive.read_json(job_dir, "job.json")
    cfg = job["config"]["images"]
    scenes = job["script"]["scenes"]
    img_dir = drive.ensure_folder("images", job_dir)
    have = {f["name"].rsplit(".", 1)[0] for f in drive.children(img_dir)}  # also keeps images you add yourself
    set_stage("making_images")

    pipe = StableDiffusionXLPipeline.from_pretrained(
        cfg["model"], torch_dtype=torch.float16, variant="fp16").to("cuda")
    try:
        pipe.vae.enable_tiling()      # new diffusers: tiling lives on the VAE
    except Exception as e:
        print("vae tiling not enabled:", e, flush=True)
    negative = "blurry, low quality, deformed, extra fingers, text, watermark, logo, real person, celebrity"

    for i, sc in enumerate(scenes):
        stem = f"img_{i:03d}"
        if stem in have:
            continue
        image = pipe(prompt=f"{sc['image_prompt']}, {cfg['style']}", negative_prompt=negative,
                     width=cfg["width"], height=cfg["height"],
                     num_inference_steps=cfg["steps"]).images[0]
        path = f"{WORK}/{stem}.png"
        image.save(path)
        drive.upload(path, img_dir)
        os.remove(path)
        print("done", stem, flush=True)

    del pipe
    torch.cuda.empty_cache()
    set_stage("images_done")
    print("GPU job finished. Session ends now.")


try:
    main()
except Exception as e:
    traceback.print_exc()
    set_stage("error", str(e)[:500])
    raise
