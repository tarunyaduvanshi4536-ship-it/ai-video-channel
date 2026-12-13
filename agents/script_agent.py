"""स्क्रिप्ट एजेंट: सामान्य आइडिया और मंगा पेजेज़ (Vision LLM) दोनों के लिए
सीन-वार, मल्टी-कैरेक्टर + नैरेटर स्क्रिप्ट (हिंदी/इंग्लिश) बनाता है।"""
import base64
import io
import json
import os
import re
import time
import zipfile

import requests

from . import drive, manga_panels
from .common import cleanup_memory, secret

# पहले GEMINI_MODEL (अगर सेट हो), फिर लाइव API से मिले सक्रिय मॉडल + यह फ़ॉलबैक सूची।
GEMINI_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
]
_DISCOVERED_GEMINI = None
_GEMINI_COOLDOWN = {}  # model -> timestamp (429/503 पर 90 सेकंड के लिए स्किप)
_DISCOVERED_OR_FREE = None
_OPENROUTER_COOLDOWN = {}
_LAST_OR_OK = None
# पहले OPENROUTER_MODEL (अगर सेट हो), फिर ये 100% फ्री Vision बैकअप मॉडल (NVIDIA/Gemma/Particle) आज़माए जाते हैं।
OPENROUTER_CANDIDATES = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "particle-ai/particle-1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
]
RETRYABLE = (429, 500, 502, 503, 504)
GEMINI_FATAL = (400, 401, 403)
OPENROUTER_FATAL = (401, 402, 403)

PROMPT = """तुम एक शॉर्ट वीडियो के स्क्रिप्ट राइटर हो।
आइडिया: {idea}

सिर्फ़ JSON लौटाओ, इस रूप में:
{{"title": "...", "scenes": [{{"narration": "...", "visual_prompt": "..."}}]}}

नियम: 6 से 10 सीन, कुल बोलने का समय लगभग 60 सेकंड।
narration उसी भाषा में हो जिसमें आइडिया लिखा है।
visual_prompt अंग्रेज़ी में हो, 8 सेकंड के एक वीडियो क्लिप का साफ़ विवरण।"""

MANGA_PROMPT = """You are an expert manga storyteller and multi-voice scriptwriter.
Look carefully at the provided manga panels in reading order (Panel indexes: {panel_indexes}).
Series/Chapter context: {idea}
Previously established character glossary (keep names & voice styles consistent):
{glossary_json}
Previous scene summary for continuity:
{prev_summary}

Target languages to generate: {languages_json}

Return ONLY valid JSON with this exact schema:
{{
  "summary": "1-2 sentence summary of what happened in this batch for continuity",
  "characters": [
    {{
      "name": "CHARACTER_UPPER_NAME",
      "gender": "male|female|unknown",
      "voice_instruct": "short realistic English voice description, e.g. 'male, young adult, intense, natural' or 'female, calm, soft'",
      "role": "protagonist|supporting|antagonist"
    }}
  ],
  "meta": {{
    "hi": {{"title": "catchy Hindi YouTube title", "description": "2-3 line Hindi YouTube description", "tags": ["manga", "hindi"]}},
    "en": {{"title": "catchy English YouTube title", "description": "2-3 line English YouTube description", "tags": ["manga", "recap"]}}
  }},
  "scripts": {{
    "hi": [
      {{
        "panel_index": 0,
        "bgm_mood": "tense|action|emotional|calm|mystery",
        "lines": [
          {{"speaker": "NARRATOR", "emotion": "calm|tense|dramatic", "text": "Devanagari Hindi narration explaining the scene/action", "sfx": "optional sfx name or null"}},
          {{"speaker": "CHARACTER_UPPER_NAME", "emotion": "angry|sad|excited|whisper|calm", "text": "Natural spoken Hindi dialogue matching the speech bubble", "sfx": null}}
        ]
      }}
    ],
    "en": [
      {{
        "panel_index": 0,
        "bgm_mood": "tense|action|emotional|calm|mystery",
        "lines": [
          {{"speaker": "NARRATOR", "emotion": "calm|tense|dramatic", "text": "Natural spoken English narration explaining the scene/action", "sfx": "optional sfx name or null"}},
          {{"speaker": "CHARACTER_UPPER_NAME", "emotion": "angry|sad|excited|whisper|calm", "text": "Natural spoken English dialogue matching the speech bubble", "sfx": null}}
        ]
      }}
    ]
  }}
}}

Rules:
1. Include ONLY the language keys listed in {languages_json} inside "meta" and "scripts".
2. Cover every panel_index in {panel_indexes} in order.
3. If prev_summary is "Beginning of the chapter." and the first panel is in this batch, start the first NARRATOR line with a simple, clear opening intro introducing the manga title/chapter we are starting and setting up how the story begins.
4. Always include vivid, engaging storytelling NARRATOR lines where needed to explain visual action, mood, or silent panels like a great YouTube story recap (avoid dry robotic descriptions).
5. Give every speaking character a consistent UPPERCASE name (e.g. HERO, RICARDT, NARRATOR) and natural conversational dialogue matching the speech bubbles.
6. In "hi", write natural conversational Hindi in Devanagari script.
7. Keep each line clear and well-paced (around 10-25 words) for clean audio delivery."""


def is_manga_task(task):
    return bool(task.get("manga_file") or task.get("mangadex_chapter_id") or task.get("type") == "manga")


def _parse_json(text):
    """मॉडल के जवाब से (भले ही ```json ब्लॉक में हो) वैध स्क्रिप्ट JSON निकालता है।"""
    cleaned = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1)
    data = json.loads(cleaned)
    if not data.get("scenes") and not data.get("scripts"):
        raise ValueError("मॉडल ने कोई सीन या स्क्रिप्ट नहीं दी")
    return data


def _post_with_retry(url, headers, body, label):
    """429/5xx या अस्थायी नेटवर्क एरर पर तेज़ बैकऑफ़ के साथ POST करता है ताकि अगले मॉडल पर जल्दी स्विच हो सके।"""
    last_err = None
    for wait in (0, 6):
        if wait:
            time.sleep(wait)
        try:
            r = requests.post(url, headers=headers, json=body, timeout=90)
        except requests.RequestException as e:
            last_err = str(e)
            print(f"[{label}] नेटवर्क एरर: {e}, दोबारा कोशिश...")
            continue
        if r.status_code in RETRYABLE:
            last_err = f"HTTP {r.status_code}"
            print(f"[{label}] {r.status_code}, दोबारा कोशिश...")
            continue
        return r, None
    return None, last_err


def _b64_image(path, max_dim=640, quality=65):
    """API टोकन और 429/422 एरर कम करने के लिए पैनल की एक हल्की (640px JPEG) कॉपी भेजता है;
    वीडियो रेंडरिंग के लिए असली HD PNG फाइल सुरक्षित रहती है।"""
    try:
        from PIL import Image

        with Image.open(path) as img:
            img = img.convert("RGB")
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"
    except Exception:  # noqa
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii"), "image/png"


def _discover_gemini_models(api_key):
    """Gemini API से वर्तमान सक्रिय generateContent मॉडलों की सूची खुद निकालता है (404 से बचाव)।"""
    global _DISCOVERED_GEMINI
    if _DISCOVERED_GEMINI is not None:
        return _DISCOVERED_GEMINI
    bad = ("tts", "embedding", "imagen", "veo", "aqa", "robotics", "native-audio", "live", "thinking", "omni", "-image")
    found = []
    try:
        r = requests.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            params={"pageSize": 100},
            timeout=20,
        )
        if r.status_code == 200:
            for m in r.json().get("models", []):
                methods = m.get("supportedGenerationMethods") or []
                name = (m.get("name") or "").replace("models/", "").strip()
                low = name.lower()
                if "generateContent" in methods and "gemini" in low and not any(b in low for b in bad):
                    found.append(name)

            def _rank(s):
                low = s.lower()
                return (
                    "preview" in low or "exp" in low,
                    "flash" not in low,
                    "lite" in low,
                    low != "gemini-flash-latest",
                )

            found.sort(key=_rank)
            if found:
                print(f"[gemini] API से मिले सक्रिय मॉडल: {found[:6]}")
    except Exception as e:  # noqa
        print(f"[gemini] मॉडल सूची नहीं मिली ({e}), फ़ॉलबैक सूची उपयोग होगी")
    _DISCOVERED_GEMINI = found
    return found


def _try_gemini(prompt, api_key, image_paths=None):
    """Gemini API पर उपलब्ध मॉडल आज़माता है (टेक्स्ट या विज़न); सफल होने पर JSON dict लौटाता है।"""
    parts = []
    for p in image_paths or []:
        b64, mime = _b64_image(p)
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
    parts.append({"text": prompt})
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    custom = (secret("GEMINI_MODEL") or "").strip()
    discovered = _discover_gemini_models(api_key)
    now = time.time()
    names = []
    for n in ([custom] if custom else []) + discovered + GEMINI_CANDIDATES:
        if n and n not in names and _GEMINI_COOLDOWN.get(n, 0) <= now:
            names.append(n)
    last_err = "कोई Gemini मॉडल नहीं चला"
    for name in names:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
        r, net_err = _post_with_retry(url, {"x-goog-api-key": api_key}, body, f"gemini:{name}")
        if r is None:
            last_err = net_err
            _GEMINI_COOLDOWN[name] = time.time() + 90
            continue
        if r.status_code in GEMINI_FATAL:
            return None, f"Gemini {r.status_code}: {r.text[:200]}"
        if r.status_code == 404 or r.status_code in RETRYABLE:
            last_err = f"{name} -> HTTP {r.status_code}"
            _GEMINI_COOLDOWN[name] = time.time() + (3600 if r.status_code == 404 else 90)
            print(f"[gemini] मॉडल {name} अभी नहीं चला ({r.status_code}), अगला आज़मा रहा हूँ")
            continue
        try:
            r.raise_for_status()
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            data = _parse_json(text)
            print(f"[gemini] मॉडल {name} इस्तेमाल हुआ")
            return data, None
        except Exception as e:  # noqa
            last_err = f"{name} -> {e}"
            print(f"[gemini] मॉडल {name} का जवाब सही नहीं था: {e}")
    return None, last_err


def _discover_openrouter_free_vision_models(api_key):
    """OpenRouter से वर्तमान सक्रिय 100% फ्री (:free) Vision मॉडल्स (NVIDIA/Qwen/Gemma) खुद खोजता है।"""
    global _DISCOVERED_OR_FREE
    if _DISCOVERED_OR_FREE is not None:
        return _DISCOVERED_OR_FREE
    found = []
    try:
        r = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        )
        if r.status_code == 200:
            for m in r.json().get("data", []):
                mid = (m.get("id") or "").strip()
                if not mid.endswith(":free"):
                    continue
                arch = m.get("architecture") or {}
                in_mods = [str(x).lower() for x in (arch.get("input_modalities") or [])]
                if "image" in in_mods or "vl" in mid.lower() or "vision" in mid.lower():
                    found.append(mid)

            def _rank(s):
                low = s.lower()
                return (
                    "nvidia" not in low,
                    "qwen" not in low,
                    "gemma" not in low,
                    low,
                )

            found.sort(key=_rank)
            if found:
                print(f"[openrouter] मिले लाइव :free Vision मॉडल: {found[:6]}")
    except Exception as e:  # noqa
        print(f"[openrouter] फ्री मॉडल सूची नहीं मिली ({e}), डिफ़ॉल्ट सूची उपयोग होगी")
    _DISCOVERED_OR_FREE = found
    return found


def _try_openrouter(prompt, api_key, image_paths=None):
    """OpenRouter API पर फ्री Vision मॉडल्स (Gemma/Particle/NVIDIA) आज़माता है; सफल होने पर JSON dict लौटाता है।"""
    global _LAST_OR_OK
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "agent-automation",
    }
    if image_paths:
        content = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64, mime = _b64_image(p)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            })
    else:
        content = prompt

    custom = (secret("OPENROUTER_MODEL") or "").strip()
    discovered = _discover_openrouter_free_vision_models(api_key)
    now = time.time()
    names = []
    for n in ([custom] if custom else []) + ([_LAST_OR_OK] if _LAST_OR_OK else []) + discovered + OPENROUTER_CANDIDATES:
        if n and n not in names and _OPENROUTER_COOLDOWN.get(n, 0) <= now:
            names.append(n)

    last_err = "कोई OpenRouter मॉडल नहीं चला"
    for name in names:
        for use_json_format in (True, False):
            body = {"model": name, "messages": [{"role": "user", "content": content}]}
            if use_json_format:
                body["response_format"] = {"type": "json_object"}
            r, net_err = _post_with_retry(url, headers, body, f"openrouter:{name}")
            if r is None:
                last_err = net_err
                _OPENROUTER_COOLDOWN[name] = time.time() + 60
                break
            if r.status_code in (400, 422) and use_json_format:
                continue  # कुछ मॉडल response_format सपोर्ट नहीं करते और 400 या 422 देते हैं
            if r.status_code in OPENROUTER_FATAL:
                return None, f"OpenRouter {r.status_code}: {r.text[:200]}"
            if r.status_code in (404, 422) or r.status_code in RETRYABLE:
                last_err = f"{name} -> HTTP {r.status_code}"
                _OPENROUTER_COOLDOWN[name] = time.time() + (3600 if r.status_code in (404, 422) else 60)
                print(f"[openrouter] मॉडल {name} अभी नहीं चला ({r.status_code}), अगला आज़मा रहा हूँ")
                break
            try:
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
                data = _parse_json(text)
                _LAST_OR_OK = name
                print(f"[openrouter] मॉडल {name} इस्तेमाल हुआ")
                return data, None
            except Exception as e:  # noqa
                last_err = f"{name} -> {e}"
                _OPENROUTER_COOLDOWN[name] = time.time() + 60
                print(f"[openrouter] मॉडल {name} का जवाब सही नहीं था: {e}")
                break
    return None, last_err


def _provider_order():
    pref = (secret("SCRIPT_PROVIDER", "openrouter") or "openrouter").strip().lower()
    if pref == "gemini":
        return ("gemini", "openrouter")
    return ("openrouter", "gemini")


def _call_llm(prompt, image_paths=None):
    keys = {
        "gemini": (secret("GEMINI_API_KEY") or "").strip(),
        "openrouter": (secret("OPENROUTER_API_KEY") or "").strip(),
    }
    if not any(keys.values()):
        raise RuntimeError(
            "GEMINI_API_KEY और OPENROUTER_API_KEY दोनों खाली हैं — "
            "Colab Secrets में कम से कम एक जोड़िए।"
        )

    runners = {"gemini": _try_gemini, "openrouter": _try_openrouter}
    errors = []
    for provider in _provider_order():
        if not keys[provider]:
            print(f"[script] {provider} की Key Colab/Env में सेट नहीं है, स्किप कर रहा हूँ")
            continue
        data, err = runners[provider](prompt, keys[provider], image_paths=image_paths)
        if data is not None:
            return data
        errors.append(f"{provider}: {err}")
        print(f"[script] {provider} फ़ेल हुआ, अगले प्रोवाइडर पर जा रहा हूँ: {err}")

    raise RuntimeError("स्क्रिप्ट नहीं बन सकी: " + " | ".join(errors))


def _download_mangadex_chapter(chapter_id, out_dir):
    """MangaDex@Home API से बिना किसी मैनुअल ड्राइव फ़ाइल के सीधे चैप्टर के पेज डाउनलोड करता है।"""
    os.makedirs(out_dir, exist_ok=True)
    headers = {"User-Agent": "ai-video-channel/1.0"}
    srv_url = f"https://api.mangadex.org/at-home/server/{chapter_id}"
    r = requests.get(srv_url, headers=headers, timeout=30)
    r.raise_for_status()
    payload = r.json()
    base_url = (payload.get("baseUrl") or "").rstrip("/")
    ch = payload.get("chapter") or {}
    ch_hash = ch.get("hash") or ""

    quality = "data"
    files = ch.get("data") or []
    if not files:
        quality = "data-saver"
        files = ch.get("dataSaver") or []
    if not base_url or not ch_hash or not files:
        raise RuntimeError(f"MangaDex चैप्टर {chapter_id} के पेज नहीं मिले")

    for idx, fname in enumerate(files):
        ext = os.path.splitext(fname)[1].lower() or ".png"
        dst = os.path.join(out_dir, f"page_{idx:04d}{ext}")
        if os.path.exists(dst):
            continue
        img_url = f"{base_url}/{quality}/{ch_hash}/{fname}"
        ir = requests.get(img_url, headers=headers, timeout=45)
        if ir.status_code != 200 and quality == "data" and ch.get("dataSaver"):
            ds_name = ch["dataSaver"][idx]
            ir = requests.get(f"{base_url}/data-saver/{ch_hash}/{ds_name}", headers=headers, timeout=45)
        ir.raise_for_status()
        with open(dst, "wb") as f:
            f.write(ir.content)
        time.sleep(0.2)
    print(f"[script] MangaDex से {len(files)} पेज डाउनलोड हुए ({chapter_id})")
    return out_dir


def _prepare_manga_panels(task):
    """मंगा फ़ाइल (Drive या MangaDex API) से पैनल्स क्रॉप करके {tid}_panels.zip अपलोड करता है।"""
    tid = task["id"]
    if task.get("mangadex_chapter_id"):
        local_src = _download_mangadex_chapter(task["mangadex_chapter_id"], f"{tid}_raw_pages")
    else:
        manga_name = task["manga_file"]
        local_src = manga_name if os.path.exists(manga_name) else os.path.basename(manga_name)
        if not os.path.exists(local_src):
            if not drive.download(manga_name, local_src):
                raise RuntimeError(f"Drive में मंगा फ़ाइल नहीं मिली: {manga_name}")

    panels_dir = f"{tid}_panels"
    reading_order = task.get("reading_order", "rtl")
    panels = manga_panels.extract_manga_panels(local_src, panels_dir, reading_order=reading_order)

    manifest_path = f"{tid}_panels.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(panels, f, ensure_ascii=False, indent=2)

    if task.get("use_drive_media", False):
        zip_path = f"{tid}_panels.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in panels:
                zf.write(p["path"], os.path.basename(p["path"]))
        drive.upload(zip_path)
        drive.upload(manifest_path)
    return panels


def _merge_characters(existing, incoming):
    by_name = {c["name"].upper(): c for c in existing}
    for char in incoming or []:
        name = (char.get("name") or "").strip().upper()
        if not name:
            continue
        if name not in by_name:
            char["name"] = name
            by_name[name] = char
    return list(by_name.values())


def _run_manga(task):
    tid = task["id"]
    script_out = f"{tid}_script.json"
    panels_dir = f"{tid}_panels"
    if (
        not task.get("force_rescript")
        and os.path.exists(script_out)
        and os.path.isdir(panels_dir)
        and any(f.endswith(".png") for f in os.listdir(panels_dir))
    ):
        print(f"[script] पहले से बनी {script_out} और पैनल्स मिले, स्क्रिप्ट दोबारा नहीं बनाऊँगा")
        return

    manifest_path = f"{tid}_panels.json"
    if (
        not task.get("force_recrop")
        and os.path.exists(manifest_path)
        and os.path.isdir(panels_dir)
        and any(f.endswith(".png") for f in os.listdir(panels_dir))
    ):
        with open(manifest_path, encoding="utf-8") as mf:
            panels = json.load(mf)
        print(f"[script] पहले से कटे {len(panels)} पैनल मिले, दोबारा क्रॉप नहीं करूँगा", flush=True)
    else:
        panels = _prepare_manga_panels(task)
    cleanup_memory()
    languages = task.get("languages") or ["hi"]
    batch_size = int(task.get("panel_batch_size", 5))

    partial_path = f"{tid}_script_partial.json"
    if os.path.exists(partial_path):
        state = json.load(open(partial_path, encoding="utf-8"))
        glossary = state["glossary"]
        prev_summary = state["prev_summary"]
        merged_scripts = state["merged_scripts"]
        merged_meta = state["merged_meta"]
        done_until = int(state.get("done_until", 0))
        print(f"[script] पिछली अधूरी स्क्रिप्ट मिली — पैनल {done_until} से आगे जारी रख रहा हूँ")
    else:
        glossary = [
            {
                "name": "NARRATOR",
                "gender": "male",
                "voice_instruct": "male, middle-aged, low pitch",
                "role": "narrator",
            }
        ]
        prev_summary = "Beginning of the chapter."
        merged_scripts = {lang: [] for lang in languages}
        merged_meta = {}
        done_until = 0

    for start in range(done_until, len(panels), batch_size):
        if start > done_until:
            time.sleep(8)
        chunk = panels[start:start + batch_size]
        panel_indexes = [p["index"] for p in chunk]
        image_paths = [p["path"] for p in chunk]
        print(f"[script] बैच {start + 1}-{start + len(chunk)}/{len(panels)} लिख रहा हूँ...", flush=True)
        prompt = MANGA_PROMPT.format(
            panel_indexes=json.dumps(panel_indexes),
            idea=task.get("idea") or task.get("manga_file") or "Manga Chapter",
            glossary_json=json.dumps(glossary, ensure_ascii=False),
            prev_summary=prev_summary,
            languages_json=json.dumps(languages),
        )
        res = _call_llm(prompt, image_paths=image_paths)
        glossary = _merge_characters(glossary, res.get("characters"))
        if res.get("summary"):
            prev_summary = res["summary"]
        for lang in languages:
            if lang not in merged_meta and res.get("meta", {}).get(lang):
                merged_meta[lang] = res["meta"][lang]
            scenes = res.get("scripts", {}).get(lang) or []
            merged_scripts[lang].extend(scenes)

        with open(partial_path, "w", encoding="utf-8") as pf:
            json.dump(
                {
                    "glossary": glossary,
                    "prev_summary": prev_summary,
                    "merged_scripts": merged_scripts,
                    "merged_meta": merged_meta,
                    "done_until": start + len(chunk),
                },
                pf,
                ensure_ascii=False,
            )

    payload = {
        "type": "manga",
        "languages": languages,
        "format": task.get("format", "long"),
        "characters": glossary,
        "meta": merged_meta,
        "scripts": merged_scripts,
    }
    path = f"{tid}_script.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    if task.get("use_drive_media", False):
        drive.upload(path)
    cleanup_memory()


def run(task):
    if is_manga_task(task):
        _run_manga(task)
        return

    prompt = PROMPT.format(idea=task["idea"])
    data = _call_llm(prompt)
    path = f"{task['id']}_script.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    drive.upload(path)
