import json
import os
import sys
import threading
import time

MAX_ATTEMPTS = 3
CONTROL_FILE = "run_control.json"
HEARTBEAT_STALE_SEC = 420  # 7 मिनट तक GitHub से heartbeat न मिले तो Kaggle खुद रुक जाएगा

_warned = set()


def secret(name, default=None):
    """पहले environment, फिर Kaggle Secrets से चाबी पढ़ता है।
    न मिले तो असली वजह (चाबी का मान नहीं) लॉग में छापता है।"""
    v = os.environ.get(name)
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient
        val = UserSecretsClient().get_secret(name)
        if val and str(val).strip():
            return val
        if name not in _warned:
            _warned.add(name)
            print(f"[secret] {name}: Kaggle से मान खाली लौटा")
        return default
    except Exception as e:  # noqa
        if name not in _warned:
            _warned.add(name)
            print(f"[secret] {name}: Kaggle Secrets से नहीं मिला -> {type(e).__name__}: {e}")
        return default


def load_queue():
    from . import drive
    if not drive.download("queue.json", "queue.json"):
        raise RuntimeError("Drive में queue.json नहीं मिली")
    text = open("queue.json", encoding="utf-8").read().strip()
    if not text:
        raise RuntimeError("Drive की queue.json खाली है")
    return json.loads(text)


def save_queue(q):
    from . import drive
    with open("queue.json", "w", encoding="utf-8") as f:
        json.dump(q, f, ensure_ascii=False, indent=2)
    drive.upload("queue.json")


def count(q, *statuses):
    return len([t for t in q["tasks"] if t["status"] in statuses])


def write_control(run_id, stop=False, reason=""):
    """GitHub और Kaggle के बीच stop/heartbeat सिग्नल Drive पर लिखता है।"""
    from . import drive
    payload = {
        "run_id": run_id,
        "stop": bool(stop),
        "heartbeat": time.time(),
        "reason": reason,
    }
    tmp = "_run_control_local.json"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    drive.upload(tmp, CONTROL_FILE)


def read_control(dest="_watchdog_control.json"):
    from . import drive
    if not drive.download(CONTROL_FILE, dest):
        return None
    try:
        text = open(dest, encoding="utf-8").read().strip()
        return json.loads(text) if text else None
    except Exception:  # noqa
        return None


def should_stop(my_run_id):
    """बताता है कि GitHub ने रन रोका है या heartbeat बंद हो गया है।"""
    try:
        ctrl = read_control()
    except Exception:  # noqa
        return False, ""
    if not ctrl:
        return False, ""
    ctrl_id = (ctrl.get("run_id") or "").strip()
    if ctrl_id and ctrl_id != my_run_id:
        return True, f"नया रन ({ctrl_id}) शुरू हो गया है"
    if ctrl.get("stop"):
        return True, ctrl.get("reason") or "GitHub Actions ने stop सिग्नल भेजा"
    hb = float(ctrl.get("heartbeat") or 0)
    if hb and (time.time() - hb > HEARTBEAT_STALE_SEC):
        return True, "GitHub Actions से heartbeat रुक गया (timeout/stopped)"
    return False, ""


def start_watchdog(interval=30):
    """Kaggle नोटबुक में बैकग्राउंड वॉचडॉग चलाता है; GitHub रुकते ही नोटबुक बंद कर देता है।"""
    my_run_id = (os.environ.get("RUN_ID") or "").strip()
    if not my_run_id:
        print("[watchdog] RUN_ID नहीं मिला — मैनुअल रन मानकर watchdog बंद रखा")
        return

    stop_now, reason = should_stop(my_run_id)
    if stop_now:
        print(f"[watchdog] शुरू होने से पहले ही stop मिला: {reason}")
        sys.exit(1)

    def _watch():
        while True:
            time.sleep(interval)
            stop_now, reason = should_stop(my_run_id)
            if stop_now:
                print(f"[watchdog] GitHub रुकने पर Kaggle बंद कर रहा हूँ: {reason}", flush=True)
                os._exit(1)

    threading.Thread(target=_watch, daemon=True).start()


def run_stage(q, from_status, to_status, fn, predicate=None):
    """from_status वाले हर टास्क पर fn चलाता है। हर टास्क के बाद कतार सेव होती है,
    इसलिए बीच में कट जाए तो अगली बार वहीं से शुरू होता है।"""
    my_run_id = (os.environ.get("RUN_ID") or "").strip()
    for t in q["tasks"]:
        if t["status"] != from_status:
            continue
        if predicate is not None and not predicate(t):
            continue
        if my_run_id:
            stop_now, reason = should_stop(my_run_id)
            if stop_now:
                raise RuntimeError(f"GitHub रुकने के कारण स्टेज रोकी गई: {reason}")
        try:
            fn(t)
            t["status"] = to_status
            t.pop("error", None)
            print("OK", t["id"], "->", to_status)
        except Exception as e:  # noqa
            t["attempts"] = t.get("attempts", 0) + 1
            t["error"] = str(e)[:300]
            if t["attempts"] >= MAX_ATTEMPTS:
                t["status"] = "failed"
            print("FAIL", t["id"], e)
        save_queue(q)
