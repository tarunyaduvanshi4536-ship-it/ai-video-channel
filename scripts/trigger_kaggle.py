"""GitHub Actions से `KAGGLE_API_TOKEN` द्वारा Kaggle GPU नोटबुक पुश और ट्रिगर करने की स्क्रिप्ट।"""
import json
import os
import re
import shutil
import tempfile


DEFAULT_SLUG = "ai-video-channel-manga"


def sanitize_slug(slug):
    """Kaggle URL नियमों के अनुसार स्लग (underscores -> hyphens) साफ़ करता है।"""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (slug or "").lower().replace("_", "-")).strip("-")
    return cleaned or DEFAULT_SLUG


def configure_kaggle_auth():
    """`KAGGLE_API_TOKEN` (KGAT_ टोकन या kaggle.json) से Kaggle क्लाइंट प्रमाणित करता है।"""
    token = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    if not token:
        raise RuntimeError(
            "KAGGLE_API_TOKEN खाली है — GitHub Settings -> Secrets में KAGGLE_API_TOKEN जोड़ें।"
        )

    kaggle_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)

    if token.startswith("{"):
        info = json.loads(token)
        for req in ("username", "key"):
            if not info.get(req):
                raise RuntimeError(f"KAGGLE_API_TOKEN JSON में '{req}' नहीं मिला")
        os.environ["KAGGLE_USERNAME"] = str(info["username"]).strip()
        os.environ["KAGGLE_KEY"] = str(info["key"]).strip()
        cfg = os.path.join(kaggle_dir, "kaggle.json")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump(info, f)
        try:
            os.chmod(cfg, 0o600)
        except OSError:
            pass
    else:
        os.environ["KAGGLE_API_TOKEN"] = token
        tok_file = os.path.join(kaggle_dir, "access_token")
        with open(tok_file, "w", encoding="utf-8") as f:
            f.write(token)
        try:
            os.chmod(tok_file, 0o600)
        except OSError:
            pass


def resolve_kernel_id(api, slug=None):
    """KAGGLE_KERNEL_ID या Kaggle API के ज़रिए <username>/<slug> तय करता है।"""
    explicit = (os.environ.get("KAGGLE_KERNEL_ID") or "").strip()
    if explicit and "/" in explicit:
        user, kslug = explicit.split("/", 1)
        return f"{user.strip()}/{sanitize_slug(kslug)}"

    target_slug = sanitize_slug(slug or os.environ.get("KAGGLE_KERNEL_SLUG") or DEFAULT_SLUG)
    username = (os.environ.get("KAGGLE_USERNAME") or "").strip()

    if not username and hasattr(api, "get_config_value"):
        try:
            username = (api.get_config_value("username") or "").strip()
        except Exception:  # noqa
            username = ""

    if not username:
        try:
            mine = api.kernels_list(mine=True) or []
            for k in mine:
                ref = getattr(k, "ref", "") or ""
                if "/" in ref:
                    username = ref.split("/", 1)[0].strip()
                    break
        except Exception:  # noqa
            pass

    if not username:
        raise RuntimeError(
            "Kaggle username पता नहीं चल सका — GitHub Variables में KAGGLE_KERNEL_ID "
            "(जैसे your-username/ai-video-channel-manga) या KAGGLE_USERNAME जोड़ें।"
        )
    return f"{username}/{target_slug}"


def push_and_trigger(notebook_path="kaggle_manga_runner.ipynb"):
    """Kaggle GPU नोटबुक को पुश करके बैकग्राउंड (headless) रन शुरू करता है।"""
    configure_kaggle_auth()

    import kaggle  # noqa: E402

    api = kaggle.api
    api.authenticate()
    kernel_id = resolve_kernel_id(api)
    _, slug = kernel_id.split("/", 1)
    abs_nb = os.path.abspath(notebook_path)
    if not os.path.exists(abs_nb):
        raise FileNotFoundError(f"नोटबुक नहीं मिली: {abs_nb}")

    with tempfile.TemporaryDirectory() as stage:
        meta_path = os.path.join(stage, "kernel-metadata.json")
        # अगर नोटबुक पहले से Kaggle पर मौजूद है, तो उसका मौजूदा metadata लाएँ ताकि title मैच रहे
        try:
            api.kernels_pull(kernel_id, path=stage, metadata=True)
        except Exception:  # noqa
            pass

        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        else:
            meta = {"title": slug}

        code_name = os.path.basename(meta.get("code_file") or "notebook.ipynb")
        shutil.copy2(abs_nb, os.path.join(stage, code_name))

        meta.update({
            "id": kernel_id,
            "code_file": code_name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": meta.get("is_private", True),
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
        })
        meta.setdefault("dataset_sources", [])
        meta.setdefault("competition_sources", [])
        meta.setdefault("kernel_sources", [])
        meta.setdefault("model_sources", [])

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(f"[github->kaggle] पुश व ट्रिगर हो रहा है: {kernel_id}", flush=True)
        res = api.kernels_push(stage)
        print("[github->kaggle] Kaggle जवाब:", res, flush=True)

        try:
            st = api.kernels_status(kernel_id)
            print("[github->kaggle] लाइव स्थिति:", st, flush=True)
        except Exception as e:  # noqa
            print(f"[github->kaggle] स्थिति जाँच छोड़ी गई: {e}", flush=True)


if __name__ == "__main__":
    push_and_trigger()
