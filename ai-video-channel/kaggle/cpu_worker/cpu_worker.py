# CPU WORKER: voices (Edge-TTS), subtitles (from the script text), video assembly (ffmpeg).
# The brain injects JOB_ID, DRIVE_ROOT_ID, DRIVE_TOKEN_JSON above this line before pushing.
import subprocess, sys, os, glob, asyncio, traceback
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "edge-tts",
                "google-api-python-client", "google-auth"], check=False)
subprocess.run("which ffmpeg >/dev/null 2>&1 || apt-get install -y -qq ffmpeg >/dev/null 2>&1", shell=True)
subprocess.run("apt-get install -y -qq fonts-noto-core >/dev/null 2>&1; fc-cache -f >/dev/null 2>&1", shell=True)
import edge_tts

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
os.makedirs(f"{WORK}/voices", exist_ok=True)
os.makedirs(f"{WORK}/images", exist_ok=True)
drive = Drive(DRIVE_TOKEN_JSON, DRIVE_ROOT_ID)
job_dir = drive.find(JOB_ID, drive.find("jobs"))


def set_stage(stage, msg=""):
    drive.put_json({"stage": stage, "msg": msg}, job_dir, "status.json")


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def dur(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", path])
    return float(out.strip())


async def tts_all(scenes, voices):
    sem = asyncio.Semaphore(4)

    async def one(i, s):
        path = f"{WORK}/voices/voice_{i:03d}.mp3"
        if os.path.exists(path) and os.path.getsize(path) > 1000:   # your own recorded voice wins
            return
        v = voices.get(s["speaker"], voices["narrator"])
        async with sem:
            for attempt in range(4):
                try:
                    await edge_tts.Communicate(s["text"], v["voice"], rate=v.get("rate", "+0%"),
                                               pitch=v.get("pitch", "+0Hz")).save(path)
                    return
                except Exception:
                    await asyncio.sleep(3 * (attempt + 1))
            raise RuntimeError(f"TTS failed for scene {i}")

    await asyncio.gather(*[one(i, s) for i, s in enumerate(scenes)])


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_srt(indices, scenes, vdur, pad):
    """Subtitles straight from the script text, timed by each voice clip's length."""
    lines, n, t0 = [], 1, 0.0
    for i in indices:
        words = scenes[i]["text"].split()
        total = max(len(words), 1)
        chunks = [words[k:k + 6] for k in range(0, len(words), 6)] or [[]]
        t = t0
        for c in chunks:
            span = vdur[i] * len(c) / total
            lines.append(f"{n}\n{srt_time(t)} --> {srt_time(t + span)}\n{' '.join(c)}\n")
            n += 1
            t += span
        t0 += vdur[i] + pad
    return "\n".join(lines)


def find_image(i):
    hits = sorted(glob.glob(f"{WORK}/images/img_{i:03d}.*"))
    if not hits:
        raise FileNotFoundError(f"no image for scene {i}")
    return hits[0]


def make_clip(i, out, w, h, fps, pad, vdur):
    d = vdur[i] + pad
    W, H = int(w * 1.5), int(h * 1.5)
    vf = (f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"zoompan=z='min(zoom+0.0006,1.2)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={w}x{h}:fps={fps},"
          f"format=yuv420p")
    run(["ffmpeg", "-y", "-framerate", str(fps), "-loop", "1", "-i", find_image(i),
         "-i", f"{WORK}/voices/voice_{i:03d}.mp3", "-t", f"{d:.3f}", "-vf", vf,
         "-af", f"apad=pad_dur={pad}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-ar", "44100", "-ac", "2", "-r", str(fps), out])


def build_video(indices, name, size, fps, pad, scenes, vdur, big_font):
    w, h = size
    clips = []
    for i in indices:
        c = f"{WORK}/clip_{name}_{i:03d}.mp4"
        make_clip(i, c, w, h, fps, pad, vdur)
        clips.append(c)
    lst = f"{WORK}/{name}_list.txt"
    with open(lst, "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")
    srt = f"{WORK}/{name}.srt"
    with open(srt, "w", encoding="utf-8") as f:
        f.write(build_srt(indices, scenes, vdur, pad))
    style = f"FontName=Noto Sans Devanagari,FontSize={28 if big_font else 20},Outline=2,MarginV={90 if big_font else 40}"
    out = f"{WORK}/{name}.mp4"
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
         "-vf", f"subtitles={srt}:force_style='{style}'",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out])
    for c in clips:
        os.remove(c)
    return out


def main():
    job = drive.read_json(job_dir, "job.json")
    cfg, script = job["config"], job["script"]
    scenes = script["scenes"]
    set_stage("making_video")

    for sub in ("images", "voices"):                      # pulls images and any voices you added yourself
        fid = drive.find(sub, job_dir)
        if fid:
            drive.download_folder(fid, f"{WORK}/{sub}")

    asyncio.run(tts_all(scenes, cfg["voices"]))
    vdur = {i: dur(f"{WORK}/voices/voice_{i:03d}.mp3") for i in range(len(scenes))}

    v = cfg["video"]
    final_dir = drive.ensure_folder("final", job_dir)
    long_path = build_video(list(range(len(scenes))), "long", v["long_size"], v["fps"],
                            v["pad_seconds"], scenes, vdur, big_font=False)
    drive.upload(long_path, final_dir, "long.mp4")
    for n, grp in enumerate(script["shorts"], 1):
        p = build_video(grp, f"short_{n}", v["short_size"], v["fps"], v["pad_seconds"],
                        scenes, vdur, big_font=True)
        drive.upload(p, final_dir, f"short_{n}.mp4")
    set_stage("video_done")
    print("CPU job finished.")


try:
    main()
except Exception as e:
    traceback.print_exc()
    set_stage("error", str(e)[:500])
    raise
