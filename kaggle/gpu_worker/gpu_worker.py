# GPU WORKER: makes one image per scene, uploads each to Drive, then ends (GPU is released).
# The brain injects JOB_ID, DRIVE_ROOT_ID, DRIVE_TOKEN_JSON above this line before pushing.
import subprocess, sys, os, traceback
SHARD = os.environ.get("IMG_SHARD")        # set to "k/n" only inside a helper process (one per GPU)
if not SHARD:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers",
                    "accelerate", "safetensors", "sentencepiece", "protobuf", "ftfy", "google-api-python-client",
                    "google-auth"], check=False)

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


# ---------------- Indic Parler-TTS (better Hindi voices). Runs in its OWN Python 3.11 environment,
# because parler-tts needs old pinned libraries that would clash with the image libraries above.
TTS_SCRIPT = r"""
import json, re, sys
import numpy as np, soundfile as sf, torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

spec = json.load(open(sys.argv[1]))
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    raise SystemExit("no GPU in the TTS environment")
model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to(dev)
tok = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")
dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
sr = model.config.sampling_rate


def chunks(text, limit=200):
    parts = [s.strip() for s in re.split(r"(?<=[।.?!])\s+", text) if s.strip()]
    out, cur = [], ""
    for s in parts:
        if cur and len(cur) + 1 + len(s) > limit:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out or [text]


def speak(text, desc):
    d = dtok(desc, return_tensors="pt").to(dev)
    p = tok(text, return_tensors="pt").to(dev)
    torch.manual_seed(7)
    with torch.no_grad():
        g = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
    return g.cpu().numpy().squeeze()


gap = np.zeros(int(sr * 0.18), dtype="float32")
for sc in spec["scenes"]:
    i = sc["i"]
    try:
        parts = []
        for c in chunks(sc["text"]):
            parts += [speak(c, spec["desc"][sc["speaker"]]), gap]
        sf.write(f"{spec['out_dir']}/voice_{i:03d}.wav", np.concatenate(parts[:-1]), sr)
        print("tts done", i, flush=True)
    except Exception as e:
        print("tts failed for scene", i, e, flush=True)
"""



def make_depth(job, scenes):
    """Depth map per image (Depth Anything V2 Small) -> Drive depth/depth_NNN.png. Not fatal if it fails:
    the CPU worker then uses the plain zoom."""
    if (job["config"].get("motion") or {}).get("engine") not in ("depth", "video"):
        return "motion off"
    from transformers import pipeline
    from PIL import Image
    set_stage("making_depth", "depth maps")
    dp = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0)
    depth_dir = drive.ensure_folder("depth", job_dir)
    img_dir = drive.find("images", job_dir)
    have = {f["name"] for f in drive.children(depth_dir)}
    names = {f["name"].rsplit(".", 1)[0]: f["id"] for f in drive.children(img_dir)}
    done = 0
    for i in range(len(scenes)):
        out_name = f"depth_{i:03d}.png"
        stem = f"img_{i:03d}"
        if out_name in have or stem not in names:
            continue
        src = f"{WORK}/{stem}.src"
        drive.download(names[stem], src)
        res = dp(Image.open(src).convert("RGB"))["depth"]          # PIL image, brighter = closer
        out = f"{WORK}/{out_name}"
        res.convert("L").save(out)
        drive.upload(out, depth_dir)
        os.remove(out)
        os.remove(src)
        done += 1
    del dp
    return f"depth maps: {done}"


def make_voices(job, scenes):
    """Voices with Indic Parler-TTS, saved to Drive as voices/voice_NNN.mp3 (the CPU worker uses them
    instead of Edge-TTS). Any failure here is NOT fatal: the CPU worker falls back to Edge voices."""
    import shutil, time, glob
    tts = job["config"].get("tts") or {}
    if tts.get("engine") != "parler":
        return "parler off, Edge voices will be used"
    set_stage("making_voices", "installing Indic Parler-TTS")
    venv = "/kaggle/working/ttsenv"
    py = f"{venv}/bin/python"

    def sh(cmd, timeout):
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"{cmd[:70]} failed: {(r.stderr or r.stdout)[-500:]}")

    sh(f"{sys.executable} -m pip install -q uv", 600)
    sh(f"{sys.executable} -m uv venv {venv} --python 3.11", 900)
    sh(f"{sys.executable} -m uv pip install --python {py} "
       f"'torch==2.11.*' 'torchaudio==2.11.*' 'git+https://github.com/huggingface/parler-tts.git' soundfile", 1800)

    voices_dir = drive.ensure_folder("voices", job_dir)
    have = {f["name"] for f in drive.children(voices_dir)}          # voices you added yourself are kept
    out_dir = "/kaggle/working/tts"
    os.makedirs(out_dir, exist_ok=True)
    names, tones = tts["speakers"], tts["tones"]
    desc = {k: (f"{names[k]}'s voice is {tones.get(k, 'natural and clear')}. The recording is of very high "
                "quality, with the voice sounding clear and very close up, with no background noise.")
            for k in names}
    todo = [{"i": i, "text": s["text"], "speaker": s["speaker"] if s["speaker"] in desc else "narrator"}
            for i, s in enumerate(scenes) if f"voice_{i:03d}.mp3" not in have]
    open("/kaggle/working/tts_run.py", "w").write(TTS_SCRIPT)
    n_proc = max(1, min(2, gpu_count()))                         # one voice process per GPU
    procs = []
    for k in range(n_proc):
        part = todo[k::n_proc]
        spec = f"/kaggle/working/tts_spec_{k}.json"
        json.dump({"out_dir": out_dir, "scenes": part, "desc": desc}, open(spec, "w"))
        penv = dict(os.environ)
        if n_proc > 1:
            penv["CUDA_VISIBLE_DEVICES"] = str(k)
        logf = open(f"/kaggle/working/tts_{k}.log", "w")
        procs.append((subprocess.Popen([py, "/kaggle/working/tts_run.py", spec], env=penv,
                                       stdout=logf, stderr=subprocess.STDOUT), logf))

    set_stage("making_voices", f"0/{len(todo)}")
    cap = float(tts.get("max_minutes", 150)) * 60
    start = time.time()
    last = -1
    while any(p.poll() is None for p, _ in procs):
        time.sleep(30)
        made = len(glob.glob(f"{out_dir}/voice_*.wav"))
        if made != last:
            last = made
            set_stage("making_voices", f"{made}/{len(todo)}")
            print(f"voices made so far: {made}/{len(todo)}", flush=True)
        if time.time() - start > cap:
            for p, _ in procs:
                p.kill()
            print("voice step stopped at the time limit; Edge voices fill the rest", flush=True)
            break
    for k, (p, logf) in enumerate(procs):
        p.wait()
        logf.close()
        print(f"--- voice process {k} exit {p.returncode}, last lines:", flush=True)
        print("".join(open(f"/kaggle/working/tts_{k}.log").readlines()[-8:]), flush=True)

    done = 0
    for sc in todo:
        wav = f"{out_dir}/voice_{sc['i']:03d}.wav"
        if not os.path.exists(wav):
            continue
        mp3 = wav.replace(".wav", ".mp3")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-b:a", "128k", mp3], check=True)
        drive.upload(mp3, voices_dir)
        os.remove(wav)
        os.remove(mp3)
        done += 1
    shutil.rmtree(venv, ignore_errors=True)
    return f"parler voices: {done}/{len(todo)}"


def gpu_count():
    try:
        out = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout
        return sum(1 for ln in out.splitlines() if ln.startswith("GPU"))
    except Exception:
        return 1


def generate_images(job, scenes, shard=None):
    """One image per scene. With shard=(k, n) only scenes i % n == k are made (one helper per GPU)."""
    import torch
    from diffusers import StableDiffusionXLPipeline
    cfg = job["config"]["images"]
    portrait = (job["config"].get("channel") or {}).get("mode") == "shorts_only"
    img_w = cfg["portrait_width"] if portrait else cfg["width"]
    img_h = cfg["portrait_height"] if portrait else cfg["height"]
    img_dir = drive.ensure_folder("images", job_dir)
    have = {f["name"].rsplit(".", 1)[0] for f in drive.children(img_dir)}  # also keeps images you add yourself
    todo = [i for i in range(len(scenes)) if f"img_{i:03d}" not in have
            and (shard is None or i % shard[1] == shard[0])]
    if not todo:
        return 0
    pipe = StableDiffusionXLPipeline.from_pretrained(
        cfg["model"], torch_dtype=torch.float16, variant="fp16").to("cuda")
    try:
        pipe.vae.enable_tiling()      # new diffusers: tiling lives on the VAE
    except Exception as e:
        print("vae tiling not enabled:", e, flush=True)
    negative = ("blurry, low quality, deformed, extra fingers, fused fingers, extra limbs, "
                "different face, inconsistent character, asymmetrical eyes, bad anatomy, "
                "flat 2D illustration, text, subtitles, watermark, logo, real person, celebrity")
    bible = " ".join((job["script"].get("visual_bible") or "").split())
    character_bible = " ".join((job["script"].get("character_bible") or "").split())
    identity_lock = (f"Recurring character identity reference: {character_bible}. Preserve exactly the same face, eye shape and color, hairstyle, skin tone, age and facial proportions in every scene." if character_bible else "")
    for i in todo:
        sc = scenes[i]
        stem = f"img_{i:03d}"
        prompt = (f"{sc['image_prompt']}. {identity_lock} {bible}. "
                  f"{cfg['style']}. cinematic composition, dynamic pose, expressive face, "
                  "natural anatomy, detailed environment, consistent character design")
        image = pipe(prompt=prompt, negative_prompt=negative,
                     width=img_w, height=img_h,
                     num_inference_steps=cfg["steps"]).images[0]
        path = f"{WORK}/{stem}.png"
        image.save(path)
        drive.upload(path, img_dir)
        os.remove(path)
        print("done", stem, flush=True)
    del pipe
    torch.cuda.empty_cache()
    return len(todo)


def run_shards(task, n, extra_env=None):
    """Two GPUs: run this same file twice, one helper per GPU. task = images or clips."""
    import time
    script = os.path.abspath(__file__)
    drive.ensure_folder("images" if task == "images" else "clips", job_dir)   # before the helpers start
    procs = []
    for k in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k), IMG_SHARD=f"{k}/{n}", SHARD_TASK=task, **(extra_env or {}))
        logf = open(f"{WORK}/{task}_shard_{k}.log", "w")
        procs.append((subprocess.Popen([sys.executable, script], env=env, stdout=logf,
                                       stderr=subprocess.STDOUT), logf))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(30)
        folder = drive.find("images" if task == "images" else "clips", job_dir)
        print(f"{task} helpers running, made so far:", len(drive.children(folder)) if folder else 0, flush=True)
    for k, (p, logf) in enumerate(procs):
        logf.close()
        print(f"--- {task} helper {k} exit {p.returncode}, last lines:", flush=True)
        print("".join(open(f"{WORK}/{task}_shard_{k}.log").readlines()[-8:]), flush=True)


def write_frames(frames, path, fps=24):
    """PIL frames -> mp4 (h264) through ffmpeg."""
    import numpy as np
    w, h = frames[0].size
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(np.asarray(fr.convert("RGB")).tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg could not write the clip")


def make_clips(job, scenes, shard=None):
    """REAL motion: each scene's picture becomes a ~4 s moving clip (LTX-Video image-to-video).
    Time-boxed. A scene whose clip fails or runs out of time just uses depth motion later."""
    import time
    import numpy as np
    import torch
    from PIL import Image
    mo = job["config"].get("motion") or {}
    if mo.get("engine") != "video":
        return 0
    deadline = float(os.environ.get("CLIP_DEADLINE") or (time.time() + float(mo.get("video_minutes", 100)) * 60))
    clip_dir = drive.ensure_folder("clips", job_dir)
    img_dir = drive.find("images", job_dir)
    have = {f["name"] for f in drive.children(clip_dir)}
    imgs = {f["name"].rsplit(".", 1)[0]: f["id"] for f in drive.children(img_dir)}
    todo = [i for i in range(len(scenes)) if f"clip_{i:03d}.mp4" not in have and f"img_{i:03d}" in imgs
            and (shard is None or i % shard[1] == shard[0])]
    if not todo:
        return 0
    from diffusers import LTXImageToVideoPipeline
    pipe = LTXImageToVideoPipeline.from_pretrained(mo.get("video_model", "Lightricks/LTX-Video"),
                                                   torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()                       # fits a 16 GB GPU
    try:
        pipe.vae.enable_tiling()
    except Exception:
        pass
    w, h = mo.get("video_size", [480, 832])
    neg = "worst quality, inconsistent motion, blurry, jittery, distorted, text, watermark"
    made = fails = 0
    for i in todo:
        if time.time() > deadline:
            print("clip time limit reached; the rest use depth motion", flush=True)
            break
        src = f"{WORK}/clipsrc_{i:03d}.png"
        out = f"{WORK}/clip_{i:03d}.mp4"
        try:
            drive.download(imgs[f"img_{i:03d}"], src)
            image = Image.open(src).convert("RGB").resize((w, h))
            prompt = f"{scenes[i]['image_prompt']}. Smooth natural motion, slow camera movement."
            t0 = time.time()
            frames = pipe(image=image, prompt=prompt, negative_prompt=neg, width=w, height=h,
                          num_frames=int(mo.get("video_frames", 97)), num_inference_steps=int(mo.get("video_steps", 30)),
                          guidance_scale=3.0, generator=torch.Generator("cpu").manual_seed(1000 + i)).frames[0]
            arr = np.asarray(frames[len(frames) // 2].convert("L"), dtype="float32")
            if not np.isfinite(arr).all() or arr.std() < 4:            # black / broken frames
                raise RuntimeError("clip came out blank")
            write_frames(frames, out, 24)
            drive.upload(out, clip_dir)
            made += 1
            fails = 0
            print(f"clip {i} done in {time.time() - t0:.0f}s", flush=True)
        except Exception as e:
            fails += 1
            print(f"clip {i} failed: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()
            if fails >= 2:
                print("two clips failed in a row; stopping the clip step", flush=True)
                break
        finally:
            for f in (src, out):
                if os.path.exists(f):
                    os.remove(f)
    del pipe
    torch.cuda.empty_cache()
    return made


def main():
    import torch
    job = drive.read_json(job_dir, "job.json")
    scenes = job["script"]["scenes"]
    set_stage("making_images")
    n_gpu = gpu_count()
    print("GPUs found:", n_gpu, flush=True)
    if n_gpu >= 2:
        try:
            run_shards("images", min(n_gpu, 2))
        except Exception:
            traceback.print_exc()                # never fatal: the single-GPU pass below fills any gap
    generate_images(job, scenes)                 # makes whatever is still missing (all of it on one GPU)

    try:
        print(make_depth(job, scenes), flush=True)
    except Exception as e:                       # never fatal
        traceback.print_exc()
        print("depth maps failed, plain zoom will be used:", str(e)[:300], flush=True)
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        if (job["config"].get("motion") or {}).get("engine") == "video":
            import time
            set_stage("making_clips", "moving clips")
            mins = float(job["config"]["motion"].get("video_minutes", 100))
            if n_gpu >= 2:
                run_shards("clips", 2, {"CLIP_DEADLINE": str(time.time() + mins * 60)})
            else:
                print("clips made:", make_clips(job, scenes), flush=True)
    except Exception:                            # never fatal: depth motion covers every scene
        traceback.print_exc()
        print("moving clips failed, depth motion will be used", flush=True)
    note = ""
    try:
        note = make_voices(job, scenes)
    except Exception as e:                       # never fatal: Edge voices will fill in
        traceback.print_exc()
        note = f"parler failed, Edge voices will be used: {str(e)[:300]}"
    print(note, flush=True)
    set_stage("images_done", note)
    print("GPU job finished. Session ends now.")


if SHARD:
    k, n = (int(x) for x in SHARD.split("/"))
    job = drive.read_json(job_dir, "job.json")
    if os.environ.get("SHARD_TASK", "images") == "clips":
        make_clips(job, job["script"]["scenes"], (k, n))
    else:
        generate_images(job, job["script"]["scenes"], (k, n))
    sys.exit(0)

try:
    main()
except Exception as e:
    traceback.print_exc()
    set_stage("error", str(e)[:500])
    raise
