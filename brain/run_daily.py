"""The brain. Runs on GitHub Actions once a day.
plan -> Drive job folder -> Kaggle GPU worker (images) -> Kaggle CPU worker (voice, subtitles, video)
-> download from Drive -> upload to YouTube (private) -> save state.
"""
import datetime, json, os, pathlib, shutil, subprocess, sys, time

import yaml

import content, youtube
from content import LLM
from drive_io import Drive

ROOT = pathlib.Path(__file__).resolve().parent.parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def push_worker(name, header, username):
    """Copy the worker, inject this job's id and keys (only into the private copy), push to Kaggle."""
    src, dst = ROOT / "kaggle" / name, ROOT / "_push" / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    meta_p = dst / "kernel-metadata.json"
    meta = json.loads(meta_p.read_text().replace("USERNAME", username))
    meta_p.write_text(json.dumps(meta, indent=2))
    code_p = dst / meta["code_file"]
    code_p.write_text(header + "\n" + code_p.read_text(encoding="utf-8"), encoding="utf-8")
    r = subprocess.run(["kaggle", "kernels", "push", "-p", str(dst)], capture_output=True, text=True)
    print("[kaggle push] stdout:", r.stdout, flush=True)
    print("[kaggle push] stderr:", r.stderr, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"kaggle push failed (code {r.returncode}): {(r.stderr or r.stdout).strip()}")
    return meta["id"]


def wait_kernel(slug, timeout_min, progress=None):
    """Poll Kaggle until the kernel ends. `progress()` returns (text, stage) read from Drive, so the log shows real progress."""
    end = time.time() + timeout_min * 60
    time.sleep(40)
    while time.time() < end:
        r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True)
        out = (r.stdout + " " + r.stderr).lower()
        log("kaggle:", (r.stdout + " " + r.stderr).strip())
        if progress:
            try:
                text, stage = progress()
                log("progress:", text)
                if stage == "error":
                    return False
            except Exception as e:
                log("progress check failed:", e)
        if "complete" in out:
            return True
        if "error" in out or "cancel" in out:
            return False
        time.sleep(60)
    raise TimeoutError(f"{slug} did not finish in {timeout_min} minutes")


def main():
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    state = json.load(open(ROOT / "state.json", encoding="utf-8"))
    username = os.environ["KAGGLE_USERNAME"]
    root_id = os.environ["DRIVE_ROOT_ID"]
    drive_token = os.environ["DRIVE_TOKEN_JSON"]

    model = LLM(os.environ["GEMINI_API_KEY"],
                [cfg["llm"]["model"], *cfg["llm"].get("fallbacks", [])],
                os.environ.get("OPENROUTER_API_KEY") or None,
                cfg["llm"].get("openrouter_models", []),
                cfg["llm"].get("openrouter_first_for", []))
    drive = Drive(drive_token, root_id)

    # 1. Plan
    topic = content.pick_topic(cfg, state, model)
    log("topic:", topic["title"], f"({topic['kind']})")
    script = content.write_script(cfg, topic, model)

    job_id = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M")
    jobs = drive.ensure_folder("jobs")
    job_dir = drive.ensure_folder(job_id, jobs)
    drive.put_json({
        "job_id": job_id, "topic": topic, "script": script,
        "config": {k: cfg[k] for k in ("voices", "video", "images", "tts", "motion", "channel")},
    }, job_dir, "job.json")
    drive.put_json({"stage": "planned"}, job_dir, "status.json")
    log("job", job_id, "scenes:", len(script["scenes"]))

    header = (f"JOB_ID = {job_id!r}\nDRIVE_ROOT_ID = {root_id!r}\n"
              f"DRIVE_TOKEN_JSON = {drive_token!r}\n")

    # 2. GPU worker: images only. It stops itself when done.
    gpu = push_worker("gpu_worker", header, username)
    def gpu_progress():
        st = drive.read_json(job_dir, "status.json") or {}
        img = drive.find("images", job_dir)
        n = len(drive.children(img)) if img else 0
        clp = drive.find("clips", job_dir)
        c = len(drive.children(clp)) if clp else 0
        return (f"stage={st.get('stage')} images={n}/{len(script['scenes'])} clips={c} {st.get('msg', '')}",
                st.get("stage"))

    ok = wait_kernel(gpu, cfg["timeouts"]["gpu_minutes"], gpu_progress)
    stage = (drive.read_json(job_dir, "status.json") or {}).get("stage")
    if not ok or stage != "images_done":
        raise RuntimeError(f"GPU worker failed (stage={stage}). Open the notebook on Kaggle for its log.")

    # 3. CPU worker: voices, subtitles, assembly
    cpu = push_worker("cpu_worker", header, username)
    def cpu_progress():
        st = drive.read_json(job_dir, "status.json") or {}
        return f"stage={st.get('stage')} {st.get('msg', '')}", st.get("stage")

    ok = wait_kernel(cpu, cfg["timeouts"]["cpu_minutes"], cpu_progress)
    stage = (drive.read_json(job_dir, "status.json") or {}).get("stage")
    if not ok or stage != "video_done":
        raise RuntimeError(f"CPU worker failed (stage={stage}). Open the notebook on Kaggle for its log.")

    # 4. Download finished videos and upload privately
    out_dir = ROOT / "_out"
    out_dir.mkdir(exist_ok=True)
    final_id = drive.find("final", job_dir)
    files = drive.download_folder(final_id, str(out_dir))
    note = "\n\nAI-generated visuals and voice."
    privacy = cfg["upload"]["privacy"]
    uploaded = []
    for p in sorted(files):
        name = os.path.basename(p)
        if name == "long.mp4":
            vid = youtube.upload(p, script["title"], script["description"] + note, script["tags"], privacy)
        elif name.startswith("short_") and name.endswith(".mp4"):
            try:
                n = int(name[len("short_"):-len(".mp4")])
                title = (script.get("short_titles") or [])[n - 1]
            except (ValueError, IndexError):
                title = script["title"]
            vid = youtube.upload(p, title, script["description"] + note, script["tags"], privacy, short=True)
        else:
            continue
        uploaded.append({"file": name, "youtube_id": vid})
        log("uploaded", name, vid)

    # 5. Save state and a log for you to read on GitHub
    state["used_topics"].append(topic["title"])
    state["videos"].append({"job": job_id, "title": script["title"], "kind": topic["kind"], "uploads": uploaded})
    json.dump(state, open(ROOT / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"job": job_id, "topic": topic, "uploads": uploaded},
              open(ROOT / "logs" / f"{job_id}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log("done")


if __name__ == "__main__":
    main()
