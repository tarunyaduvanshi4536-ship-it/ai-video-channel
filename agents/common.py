"""कॉमन हेल्पर्स: Kaggle Secrets / environment से चाबियाँ पढ़ना, Drive कतार संभालना और स्टेज चलाना।"""
import json
import os

MAX_ATTEMPTS = 3


def secret(name, default=None):
    """पहले environment, फिर Kaggle Secrets (Add-ons -> Secrets) से चाबी पढ़ता है।"""
    v = os.environ.get(name)
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient

        val = UserSecretsClient().get_secret(name)
        if val and str(val).strip():
            return str(val).strip()
    except Exception:  # noqa
        pass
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


def cleanup_memory():
    """RAM और CUDA GPU मेमोरी साफ़ करता है ताकि Kaggle/Colab में OOM क्रैश न हो।"""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa
            pass


def run_stage(q, from_status, to_status, fn, predicate=None):
    """from_status वाले हर टास्क पर fn चलाता है और हर टास्क के बाद कतार Drive पर सेव करता है।"""
    import traceback

    for t in q["tasks"]:
        if t["status"] != from_status:
            continue
        if predicate is not None and not predicate(t):
            continue
        try:
            fn(t)
            t["status"] = to_status
            t.pop("error", None)
            print("OK", t["id"], "->", to_status, flush=True)
        except Exception as e:  # noqa
            traceback.print_exc()
            t["attempts"] = t.get("attempts", 0) + 1
            t["error"] = str(e)[:300]
            if t["attempts"] >= MAX_ATTEMPTS:
                t["status"] = "failed"
            print("FAIL", t["id"], e, flush=True)
        cleanup_memory()
        save_queue(q)
