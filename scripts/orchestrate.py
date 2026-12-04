"""मुख्य एजेंट (मैनेजर): GitHub Actions पर चलता है, Kaggle नोटबुक चलाता है,
और जब तक सारे टास्क finished/failed न हों, दोबारा चलाता रहता है।"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())
from agents import common, drive, manga_watcher  # noqa: E402

USER = os.environ["KAGGLE_USERNAME"]
MAX_ROUNDS = 4
KERNEL_TIMEOUT = 5 * 3600
QUEUE_LIMIT = 45 * 60      # इतनी देर GPU नहीं मिली तो रुक जाओ
OLD_RUN_WAIT = 30 * 60     # पिछला रन चल रहा हो तो इतना इंतज़ार
RUN_ID = (
    f"{os.environ['GITHUB_RUN_ID']}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
    if os.environ.get("GITHUB_RUN_ID")
    else f"local-{int(time.time())}"
)
_ACTIVE_SLUG = None
_STOPPED = False


def read_json(path, what):
    text = open(path, encoding="utf-8").read().strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{what} ({path}) सही JSON नहीं है: {e}")


def sync_queue():
    """Drive की कतार असली है। रिपॉज़िटरी की queue.json से नए टास्क उसमें जुड़ जाते हैं।"""
    repo = read_json("queue.json", "रिपॉज़िटरी की queue.json")
    if repo is None:
        raise RuntimeError("रिपॉज़िटरी की queue.json खाली है")
    q = None
    if drive.download("queue.json", "drive_queue.json"):
        q = read_json("drive_queue.json", "Drive की queue.json")
        if q is None:
            print("Drive की queue.json खाली थी, रिपॉज़िटरी वाली से बदल रहा हूँ")
    if q is not None:
        have = {t["id"] for t in q["tasks"]}
        q["tasks"] += [t for t in repo["tasks"] if t["id"] not in have]
    else:
        q = repo
    q, _ = manga_watcher.sync_and_queue_next(q)
    common.save_queue(q)
    return q


def prepare(folder):
    """Kaggle का push सिर्फ़ main.py भेजता है, इसलिए agents फ़ोल्डर को main.py के अंदर
    ही बंडल कर देते हैं (zip -> base64), और नोटबुक शुरू में उसे खोल लेती है।"""
    import base64
    import io
    import zipfile

    build = os.path.join("build", os.path.basename(folder))
    shutil.rmtree(build, ignore_errors=True)
    os.makedirs(build)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _dirs, files in os.walk("agents"):
            if "__pycache__" in root:
                continue
            for f in files:
                path = os.path.join(root, f)
                z.write(path, path)
        for f in os.listdir(folder):  # main.py और metadata के अलावा बाकी फ़ाइलें (जैसे .sh)
            fp = os.path.join(folder, f)
            if os.path.isfile(fp) and f not in ("main.py", "kernel-metadata.json"):
                z.write(fp, f)
    blob = base64.b64encode(buf.getvalue()).decode()

    prefix = (
        "import base64, io, os, sys, zipfile\n"
        "zipfile.ZipFile(io.BytesIO(base64.b64decode(\"%s\"))).extractall('/kaggle/working/bundle')\n"
        "sys.path.insert(0, '/kaggle/working/bundle')\n"
        "os.chdir('/kaggle/working')\n\n" % blob
    )
    # Kaggle Secrets नोटबुक में ConnectionError दे रहे थे, इसलिए चाबियाँ push के समय ही
    # environment में दे देते हैं (नोटबुक प्राइवेट है)। common.secret() पहले environment ही देखता है।
    required_names = ("DRIVE_TOKEN_JSON", "DRIVE_ROOT_ID")
    llm_keys = ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY")
    optional_names = (
        "LLM_BASE_URL",
        "LLM_MODEL",
        "GEMINI_MODEL",
        "OPENROUTER_MODEL",
        "SCRIPT_PROVIDER",
        "YOUTUBE_TOKEN_JSON",
        "YOUTUBE_PRIVACY",
        "WHISPER_MODEL",
        "OMNIVOICE_MODEL",
        "OMNIVOICE_INSTRUCT",
        "OMNIVOICE_REF_AUDIO",
    )
    env = {k: os.environ[k] for k in required_names + llm_keys + optional_names if os.environ.get(k)}
    env["RUN_ID"] = RUN_ID
    for k in required_names:
        if k not in env:
            print(f"चेतावनी: GitHub सीक्रेट {k} खाली है, नोटबुक को नहीं मिलेगा")
    if not any(k in env for k in llm_keys):
        print("चेतावनी: GEMINI_API_KEY, LLM_API_KEY और OPENROUTER_API_KEY तीनों खाली हैं, स्क्रिप्ट नहीं बनेगी")
    sblob = base64.b64encode(json.dumps(env).encode()).decode()
    prefix += ("import json as _j\n"
               "os.environ.update(_j.loads(base64.b64decode('%s')))\n\n" % sblob)
    code = open(os.path.join(folder, "main.py"), encoding="utf-8").read()
    open(os.path.join(build, "main.py"), "w", encoding="utf-8").write(prefix + code)

    meta = open(os.path.join(folder, "kernel-metadata.json"), encoding="utf-8").read()
    meta = meta.replace("YOUR_KAGGLE_USERNAME", USER)
    open(os.path.join(build, "kernel-metadata.json"), "w", encoding="utf-8").write(meta)
    return json.loads(meta)["id"], build


def show_log(slug):
    """एरर पर Kaggle नोटबुक का असली लॉग निकालकर यहीं (GitHub लॉग में) छापता है।"""
    d = "kaggle_logs"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    r = subprocess.run(["kaggle", "kernels", "output", slug, "-p", d],
                       capture_output=True, text=True)
    print(r.stdout, r.stderr)
    shown = False
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".log"):
            continue
        raw = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
        try:
            items = json.loads(raw)
            text = "".join(i.get("data", "") for i in items)
        except Exception:
            text = raw
        print("----- Kaggle लॉग (आख़िरी हिस्सा) -----")
        print(text[-5000:])
        print("----- लॉग खत्म -----")
        shown = True
    if not shown:
        print("लॉग फ़ाइल नहीं मिली। Kaggle में नोटबुक खोलकर Logs देखिए:",
              "https://www.kaggle.com/code/" + slug)


def kernel_status(slug):
    out = subprocess.run(["kaggle", "kernels", "status", slug],
                         capture_output=True, text=True).stdout.lower()
    return out


def _refresh_heartbeat():
    try:
        common.write_control(RUN_ID, stop=False)
    except Exception as e:  # noqa
        print("चेतावनी: Drive पर heartbeat अपडेट नहीं हुआ:", e)


def _cancel_kaggle_session(slug):
    """अगर kagglesdk में kernel_session_id उपलब्ध हो तो सीधे Kaggle API से सेशन रद्द करता है।"""
    try:
        from kagglesdk import KaggleClient
        from kagglesdk.kernels.types.kernels_api_service import (
            ApiCancelKernelSessionRequest,
            ApiGetKernelRequest,
        )
        owner, kslug = slug.split("/", 1)
        with KaggleClient() as client:
            info = client.kernels.kernels_api_client.get_kernel(
                ApiGetKernelRequest(user_name=owner, kernel_slug=kslug)
            )
            sid = getattr(info, "kernel_session_id", None) or getattr(
                getattr(info, "metadata", None), "kernel_session_id", None
            )
            if sid:
                client.kernels.kernels_api_client.cancel_kernel_session(
                    ApiCancelKernelSessionRequest(kernel_session_id=int(sid))
                )
                print(f"[stop] Kaggle API से {slug} (session {sid}) रद्द किया गया")
    except Exception as e:  # noqa
        print(f"[stop] {slug} पर सीधा Kaggle cancel उपलब्ध नहीं/छोड़ा गया: {e}")


def stop_active(reason):
    """GitHub रुकने/फेल होने पर Drive पर stop सिग्नल और Kaggle cancel दोनों भेजता है।"""
    global _STOPPED
    if _STOPPED:
        return
    _STOPPED = True
    print(f"[stop] Kaggle को बंद करने का सिग्नल भेज रहा हूँ: {reason}")
    try:
        common.write_control(RUN_ID, stop=True, reason=reason)
    except Exception as e:  # noqa
        print("चेतावनी: Drive पर stop सिग्नल लिखने में समस्या:", e)
    slugs = [_ACTIVE_SLUG] if _ACTIVE_SLUG else [f"{USER}/video-agents-audio", f"{USER}/video-agents-clips"]
    for s in slugs:
        _cancel_kaggle_session(s)


def run_kernel(folder):
    global _ACTIVE_SLUG
    slug, build = prepare(folder)
    _ACTIVE_SLUG = slug

    # पहले देखो कि पिछला वर्ज़न अब भी कतार/रन में तो नहीं। नया पुश करने से कतार में ढेर लग जाता है
    # और Kaggle "Maximum batch GPU session count" देकर नया रन रोक देता है।
    t0 = time.time()
    while time.time() - t0 < OLD_RUN_WAIT:
        st = kernel_status(slug)
        if "queued" in st or "running" in st:
            print("पिछला रन अभी चल रहा/कतार में है, इंतज़ार:", st.strip())
            time.sleep(120)
        else:
            break

    _refresh_heartbeat()
    r = subprocess.run(["kaggle", "kernels", "push", "-p", build],
                       capture_output=True, text=True)
    print(r.stdout)
    print(r.stderr)
    if r.returncode != 0:
        raise RuntimeError("Kaggle push फेल हुआ। Kaggle का असली संदेश:\n"
                           + (r.stderr or r.stdout))
    time.sleep(90)
    _refresh_heartbeat()
    t0 = time.time()
    queued_since = None
    last = None
    while time.time() - t0 < KERNEL_TIMEOUT:
        _refresh_heartbeat()
        out = kernel_status(slug)
        if out != last:
            print(out.strip())
            last = out
        if "complete" in out:
            _ACTIVE_SLUG = None
            return True
        if "error" in out:
            show_log(slug)
            raise RuntimeError("Kaggle नोटबुक एरर पर रुकी। ऊपर का Kaggle लॉग देखिए। "
                               "वही एरर ठीक करके दोबारा चलाइए।")
        if "cancel" in out:
            _ACTIVE_SLUG = None
            return False
        if "queued" in out:
            queued_since = queued_since or time.time()
            if time.time() - queued_since > QUEUE_LIMIT:
                raise RuntimeError(
                    "Kaggle ने 45 मिनट तक GPU नहीं दिया। Kaggle में Your Work -> Active Events खोलकर "
                    "पुराने queued/running रन Cancel कीजिए और GPU की साप्ताहिक सीमा जाँचिए।")
        else:
            queued_since = None
        time.sleep(60)
    raise RuntimeError(f"Kaggle नोटबुक ({slug}) तय समय में पूरी नहीं हुई")


def remaining(q):
    return len([t for t in q["tasks"] if t["status"] not in ("finished", "failed")])


def _handle_signal(signum, _frame):
    stop_active(f"GitHub/प्रोसेस सिग्नल ({signum}) से रुका")
    sys.exit(1)


def main():
    if "--stop" in sys.argv:
        stop_active("GitHub Actions workflow रद्द या फेल हुआ")
        return

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_signal)
        except Exception:  # noqa
            pass

    try:
        q = sync_queue()
        for n in range(1, MAX_ROUNDS + 1):
            print(f"--- Round {n}: {remaining(q)} टास्क बाकी ---")
            if remaining(q) == 0:
                break
            if common.count(q, "pending", "script_done"):
                run_kernel("kaggle/audio")
                q = common.load_queue()
            if common.count(q, "audio_done", "clips_done"):
                run_kernel("kaggle/clips")
                q = common.load_queue()
            q, q_changed = manga_watcher.sync_and_queue_next(q)
            if q_changed:
                common.save_queue(q)
        left = remaining(q)
        failed = common.count(q, "failed")
        print(f"बाकी: {left}, फेल: {failed}")
        if left:
            sys.exit(1)
    except BaseException as e:  # noqa
        if not isinstance(e, SystemExit) or e.code not in (0, None):
            stop_active(f"GitHub ऑर्केस्ट्रेटर रुका: {e}")
        raise


main()
