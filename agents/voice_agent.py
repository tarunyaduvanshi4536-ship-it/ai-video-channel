"""वॉइस एजेंट: k2-fsa/OmniVoice (Apache 2.0 फ्री ओपन-सोर्स) से
नैरेटर + हर कैरेक्टर की अलग रियल-लाइफ़ आवाज़ बनाता है,
SFX + BGM (Auto-Ducking) के साथ मल्टी-लेयर ऑडियो मिक्स करता है,
और Word-by-Word टाइमस्टैम्प ({tid}_{lang}_words.json) निकालता है।"""
import json
import os
import re

import numpy as np

from . import drive
from .common import cleanup_memory, secret

MODEL_ID = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
SAMPLE_RATE = 24000
INSTRUCT = os.environ.get("OMNIVOICE_INSTRUCT", "").strip()
REF_AUDIO_NAME = os.environ.get("OMNIVOICE_REF_AUDIO", "ref.wav")

# OmniVoice के आधिकारिक मान्य English instruct टैग्स
VALID_OMNIVOICE_TAGS = {
    "male", "female",
    "child", "teenager", "young adult", "middle-aged", "elderly",
    "very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch",
    "whisper",
    "american accent", "australian accent", "british accent", "canadian accent",
    "chinese accent", "indian accent", "japanese accent", "korean accent",
    "portuguese accent", "russian accent",
}
EMOTION_TO_TAG = {
    "whisper": "whisper",
    "angry": "high pitch",
    "excited": "high pitch",
    "dramatic": "high pitch",
    "sad": "low pitch",
    "calm": "low pitch",
    "tense": "low pitch",
}

# नए कैरेक्टर्स के लिए अलग-अलग रियलिस्टिक वॉइस प्रीसेट्स (सिर्फ़ मान्य टैग्स)
VOICE_PRESETS_MALE = [
    "male, young adult, moderate pitch",
    "male, middle-aged, low pitch",
    "male, teenager, high pitch",
    "male, young adult, very low pitch",
]
VOICE_PRESETS_FEMALE = [
    "female, young adult, moderate pitch",
    "female, middle-aged, low pitch",
    "female, teenager, high pitch",
    "female, young adult, high pitch",
]


def _sanitize_instruct(raw, gender="male", emotion=None):
    """OmniVoice के केवल मान्य टैग्स ही रखता है ताकि अमान्य शब्द पर एरर न आए।"""
    items = []
    for part in str(raw or "").split(","):
        p = part.strip().lower()
        if p == "mature adult":
            p = "middle-aged"
        if p in VALID_OMNIVOICE_TAGS and p not in items:
            items.append(p)
    if not any(g in items for g in ("male", "female")):
        items.insert(0, "female" if (gender or "").lower() == "female" else "male")
    if not any(a in items for a in ("child", "teenager", "young adult", "middle-aged", "elderly")):
        items.append("young adult")

    emo_tag = EMOTION_TO_TAG.get((emotion or "").strip().lower())
    if emo_tag:
        items = [x for x in items if "pitch" not in x and x != "whisper"]
        items.append(emo_tag)
    elif not any("pitch" in x or x == "whisper" for x in items):
        items.append("moderate pitch")
    return ", ".join(items)

_model = None
_whisper = None
_ref_cache = {}


def unload():
    """OmniVoice व Whisper मॉडल्स को RAM/GPU से अनलोड करता है ताकि अगले स्टेप में OOM न हो।"""
    global _model, _whisper
    _model = None
    _whisper = None
    _ref_cache.clear()
    cleanup_memory()


def _load():
    global _model
    if _model is None:
        import torch
        from omnivoice import OmniVoice

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        print(f"[voice] OmniVoice लोड हो रहा है: {MODEL_ID} ({device})")
        _model = OmniVoice.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    return _model


def _has_cublas12():
    try:
        import ctypes

        ctypes.CDLL("libcublas.so.12")
        return True
    except OSError:
        return False


def _load_whisper(force_cpu=False):
    """शब्द-दर-शब्द (word-by-word) सटीक टाइमस्टैम्प के लिए faster-whisper लोड करता है।"""
    global _whisper
    if _whisper is False:
        return None
    if _whisper is None or force_cpu:
        try:
            import torch
            from faster_whisper import WhisperModel

            use_cuda = (not force_cpu) and torch.cuda.is_available() and _has_cublas12()
            device = "cuda" if use_cuda else "cpu"
            compute = "float16" if device == "cuda" else "int8"
            size = secret("WHISPER_MODEL", "small" if device == "cuda" else "base")
            print(f"[voice] Whisper ({size}, {device}) लोड हो रहा है...")
            _whisper = WhisperModel(size, device=device, compute_type=compute)
        except Exception as e:  # noqa
            print(f"[voice] faster-whisper उपलब्ध नहीं ({e}), ऊर्जा-आधारित टाइमिंग उपयोग होगी")
            _whisper = False
            return None
    return _whisper


def _load_characters_registry():
    if drive.download("characters.json", "characters.json"):
        try:
            reg = json.load(open("characters.json", encoding="utf-8"))
            for prof in reg.values():
                prof["instruct"] = _sanitize_instruct(prof.get("instruct"), prof.get("gender", "male"))
            return reg
        except Exception:  # noqa
            pass
    return {
        "NARRATOR": {
            "gender": "male",
            "instruct": "male, middle-aged, low pitch",
            "ref_audio": "narrator_ref.wav",
            "ref_text": "narrator_ref.txt",
        }
    }


def _save_characters_registry(reg):
    with open("characters.json", "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)
    drive.upload("characters.json")


def _ensure_character_profiles(reg, script_chars):
    """स्क्रिप्ट के नए कैरेक्टर्स को characters.json में स्थायी अलग आवाज़ देता है।"""
    male_idx = sum(1 for c in reg.values() if c.get("gender") == "male")
    female_idx = sum(1 for c in reg.values() if c.get("gender") == "female")
    changed = False

    for ch in script_chars or []:
        name = (ch.get("name") or "").strip().upper()
        if not name:
            continue
        if name not in reg:
            gender = (ch.get("gender") or "male").lower()
            if gender == "female":
                fallback = VOICE_PRESETS_FEMALE[female_idx % len(VOICE_PRESETS_FEMALE)]
                female_idx += 1
            else:
                fallback = VOICE_PRESETS_MALE[male_idx % len(VOICE_PRESETS_MALE)]
                male_idx += 1
            slug = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "char"
            reg[name] = {
                "gender": gender,
                "instruct": _sanitize_instruct(ch.get("voice_instruct") or fallback, gender),
                "ref_audio": f"voice_{slug}.wav",
                "ref_text": f"voice_{slug}.txt",
            }
            changed = True
    return changed


def _download_speaker_ref(profile):
    """अगर Drive में कैरेक्टर की रेफ़रेंस आवाज़ (ref.wav) हो तो Zero-Shot Cloning के लिए लाता है।"""
    ref_name = profile.get("ref_audio")
    if not ref_name:
        return None, None
    if ref_name in _ref_cache:
        return _ref_cache[ref_name]
    if os.path.exists(ref_name) or drive.download(ref_name, ref_name):
        txt = None
        txt_name = profile.get("ref_text")
        if txt_name and (os.path.exists(txt_name) or drive.download(txt_name, txt_name)):
            txt = open(txt_name, encoding="utf-8").read().strip() or None
        _ref_cache[ref_name] = (ref_name, txt)
        return _ref_cache[ref_name]
    _ref_cache[ref_name] = (None, None)
    return None, None


def _to_mono_float(audio):
    a = audio[0] if isinstance(audio, (list, tuple)) or getattr(audio, "ndim", 1) > 1 else audio
    if hasattr(a, "detach"):
        a = a.detach().cpu().float().numpy()
    a = np.asarray(a, dtype=np.float32).squeeze()
    return a


def _trim_silence(arr, threshold=0.008, pad_sec=0.06):
    if arr.size == 0:
        return arr
    idx = np.where(np.abs(arr) > threshold)[0]
    if idx.size == 0:
        return arr
    pad = int(pad_sec * SAMPLE_RATE)
    start = max(0, int(idx[0]) - pad)
    end = min(arr.size, int(idx[-1]) + pad)
    return arr[start:end]


def _synthesize_line(model, text, profile, emotion=None):
    ref_audio, ref_text = _download_speaker_ref(profile)
    raw_instruct = profile.get("instruct") or INSTRUCT
    instruct = _sanitize_instruct(raw_instruct, profile.get("gender", "male"), emotion=emotion)

    kwargs = {"text": text}
    if ref_audio:
        kwargs["ref_audio"] = ref_audio
        if ref_text:
            kwargs["ref_text"] = ref_text
    elif instruct:
        kwargs["instruct"] = instruct

    try:
        audio = model.generate(**kwargs)
    except (TypeError, ValueError) as e:
        if "instruct" in kwargs:
            print(f"[voice] instruct नहीं चला ({e}), बिना उसके बना रहा हूँ")
            kwargs.pop("instruct")
            audio = model.generate(**kwargs)
        else:
            raise
    return _trim_silence(_to_mono_float(audio))


def _speech_active_window(arr, threshold=0.012):
    """ऑडियो में असली बोलने की शुरुआत और अंत (सेकंड में) खोजता है।"""
    dur = len(arr) / SAMPLE_RATE
    if len(arr) == 0:
        return 0.0, 0.0
    win = max(1, int(0.02 * SAMPLE_RATE))
    rms = np.sqrt(np.convolve(arr ** 2, np.ones(win) / win, mode="same"))
    active = np.where(rms > threshold)[0]
    if active.size == 0:
        return 0.0, dur
    return float(active[0] / SAMPLE_RATE), float(active[-1] / SAMPLE_RATE)


def align_words_proportional(text, arr, offset_sec):
    """स्क्रिप्ट के शब्दों को बोलने की सक्रिय विंडो में लंबाई के अनुपात से बाँटता है।"""
    words = [w for w in re.split(r"\s+", (text or "").strip()) if w]
    if not words:
        return []
    start_s, end_s = _speech_active_window(arr)
    active_dur = max(0.20, end_s - start_s)
    weights = [max(1, len(re.sub(r"[^\w\u0900-\u097F]", "", w))) for w in words]
    total_w = sum(weights)

    items = []
    cur = offset_sec + start_s
    for w, wt in zip(words, weights):
        wdur = active_dur * (wt / total_w)
        items.append({
            "word": w,
            "start": round(cur, 3),
            "end": round(cur + wdur, 3),
        })
        cur += wdur
    return items


def extract_line_words(wav_path, text, arr, offset_sec, lang):
    """Whisper के सटीक word timestamps निकालता है, और न मिलने पर proportional alignment देता है।"""
    whisper = _load_whisper()
    if whisper is not None and len(arr) > 0:
        try:
            # PyAV के metadata_errors से बचने के लिए सीधे 16kHz float32 एरे पास करें
            n16 = max(1, int(round(len(arr) * 16000 / SAMPLE_RATE)))
            arr_16k = np.interp(
                np.linspace(0.0, 1.0, n16, endpoint=False),
                np.linspace(0.0, 1.0, len(arr), endpoint=False),
                arr,
            ).astype(np.float32)
            segs, _ = whisper.transcribe(
                arr_16k,
                language=lang if lang in ("hi", "en") else None,
                initial_prompt=text,
                word_timestamps=True,
                vad_filter=False,
            )
            found = []
            for seg in segs:
                for w in getattr(seg, "words", None) or []:
                    word = (w.word or "").strip()
                    if word:
                        found.append({
                            "word": word,
                            "start": round(offset_sec + float(w.start), 3),
                            "end": round(offset_sec + float(w.end), 3),
                        })
            if found:
                return found
        except Exception as e:  # noqa
            if "libcublas" in str(e).lower() or "cuda" in str(e).lower():
                print("[voice] Whisper CUDA लाइब्रेरी नहीं मिली, CPU मोड पर स्विच कर रहा हूँ...")
                w_cpu = _load_whisper(force_cpu=True)
                if w_cpu is not None:
                    try:
                        segs, _ = w_cpu.transcribe(
                            arr_16k,
                            language=lang if lang in ("hi", "en") else None,
                            initial_prompt=text,
                            word_timestamps=True,
                            vad_filter=False,
                        )
                        found = []
                        for seg in segs:
                            for w in getattr(seg, "words", None) or []:
                                word = (w.word or "").strip()
                                if word:
                                    found.append({
                                        "word": word,
                                        "start": round(offset_sec + float(w.start), 3),
                                        "end": round(offset_sec + float(w.end), 3),
                                    })
                        if found:
                            return found
                    except Exception:  # noqa
                        pass
            print(f"[voice] Whisper word alignment फेल हुआ, fallback उपयोग हो रहा है: {e}")
    return align_words_proportional(text, arr, offset_sec)


def _read_audio_mono(path):
    """WAV/MP3 को 24kHz mono float32 में लोड करता है (FFmpeg फ़ॉलबैक सहित)।"""
    import soundfile as sf

    try:
        data, sr = sf.read(path, dtype="float32")
    except Exception:
        import subprocess

        tmp = path + ".24k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(SAMPLE_RATE), tmp],
            check=True,
            capture_output=True,
        )
        data, sr = sf.read(tmp, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if sr != SAMPLE_RATE and len(data) > 0:
        old_x = np.linspace(0, 1, len(data))
        new_len = int(len(data) * SAMPLE_RATE / sr)
        data = np.interp(np.linspace(0, 1, new_len), old_x, data).astype(np.float32)
    return data


def mix_multilayer_audio(voice_arr, sfx_events=None, bgm_path=None):
    """Layer 1 (Voice) + Layer 2 (SFX) + Layer 3 (BGM with Auto-Ducking) मिक्स करता है।"""
    out = voice_arr.astype(np.float32).copy()
    n = len(out)
    if n == 0:
        return out

    # Layer 2: SFX घटनाएँ सही टाइमस्टैम्प पर जोड़ें
    for ev in sfx_events or []:
        sfx_path = ev.get("path")
        if not sfx_path or not os.path.exists(sfx_path):
            continue
        sfx = _read_audio_mono(sfx_path) * 0.45
        pos = int(ev["start"] * SAMPLE_RATE)
        if 0 <= pos < n:
            end = min(n, pos + len(sfx))
            out[pos:end] += sfx[: end - pos]

    # Layer 3: बैकग्राउंड म्यूज़िक (Auto-Ducking के साथ)
    if bgm_path and os.path.exists(bgm_path):
        bgm = _read_audio_mono(bgm_path)
        if len(bgm) > 0:
            reps = (n // len(bgm)) + 1
            bgm_loop = np.tile(bgm, reps)[:n]
            win = max(1, int(0.15 * SAMPLE_RATE))
            voice_env = np.sqrt(np.convolve(voice_arr ** 2, np.ones(win) / win, mode="same"))
            speaking = (voice_env > 0.012).astype(np.float32)
            # स्मूथ ट्रांज़िशन ताकि म्यूज़िक झटके से न दबे
            smooth = np.convolve(speaking, np.ones(win * 2) / (win * 2), mode="same")
            duck_gain = 0.28 - 0.19 * np.clip(smooth, 0.0, 1.0)
            out += bgm_loop * duck_gain

    # क्लिपिंग रोकने के लिए सुरक्षित नॉर्मलाइज़ेशन
    peak = float(np.max(np.abs(out))) if n > 0 else 0.0
    if peak > 0.92:
        out = out * (0.92 / peak)
    return out


def build_voice_previews(task, data=None, lang=None, out_dir=None):
    """फ़ाइनल रेंडर से पहले NARRATOR और हर कैरेक्टर की 1 सैंपल ऑडियो + पैनल फ़ोटो बनाता है।"""
    import soundfile as sf

    tid = task["id"]
    if data is None:
        script_path = f"{tid}_script.json"
        if not os.path.exists(script_path):
            drive.download(script_path, script_path)
        with open(script_path, encoding="utf-8") as f:
            data = json.load(f)

    lang = lang or (data.get("languages") or ["hi"])[0]
    scenes = data.get("scripts", {}).get(lang) or []
    reg = _load_characters_registry()
    if _ensure_character_profiles(reg, data.get("characters")):
        _save_characters_registry(reg)

    first_line_by_speaker = {}
    first_panel_by_speaker = {}
    for s_idx, scene in enumerate(scenes):
        p_idx = int(scene.get("panel_index", s_idx))
        for line in scene.get("lines") or []:
            spk = (line.get("speaker") or "NARRATOR").strip().upper()
            txt = (line.get("text") or "").strip()
            if txt and spk not in first_line_by_speaker:
                first_line_by_speaker[spk] = (txt, line.get("emotion"))
                first_panel_by_speaker[spk] = p_idx

    ordered_speakers = ["NARRATOR"] + [
        (c.get("name") or "").strip().upper()
        for c in (data.get("characters") or [])
        if (c.get("name") or "").strip().upper() not in ("", "NARRATOR")
    ]
    for spk in first_line_by_speaker:
        if spk not in ordered_speakers:
            ordered_speakers.append(spk)

    preview_dir = out_dir or f"{tid}_voice_previews"
    os.makedirs(preview_dir, exist_ok=True)
    panels_dir = f"{tid}_panels"
    model = _load()

    previews = []
    try:
        for spk in ordered_speakers:
            profile = reg.get(spk) or reg["NARRATOR"]
            if lang == "hi":
                fallback_line = (
                    f"नमस्ते! आज हम {task.get('idea') or 'इस मंगा'} की कहानी शुरू कर रहे हैं।"
                    if spk == "NARRATOR"
                    else f"मेरा नाम {spk.title()} है, और आज से हमारी कहानी शुरू होती है।"
                )
            else:
                fallback_line = f"Welcome! Let's begin {task.get('idea') or 'this story'} as {spk.title()}."
            sample_text, emotion = first_line_by_speaker.get(spk, (fallback_line, "calm"))
            slug = re.sub(r"[^a-z0-9_]+", "_", spk.lower()).strip("_") or "char"
            wav_path = os.path.join(preview_dir, f"preview_{slug}.wav")
            arr = _synthesize_line(model, sample_text, profile, emotion=emotion)
            sf.write(wav_path, arr, SAMPLE_RATE)

            p_idx = first_panel_by_speaker.get(spk, 0)
            photo_path = os.path.join(panels_dir, f"panel_{p_idx:04d}.png")
            if not os.path.exists(photo_path):
                photo_path = None

            previews.append({
                "speaker": spk,
                "gender": profile.get("gender", "male"),
                "instruct": profile.get("instruct", ""),
                "sample_text": sample_text,
                "wav": wav_path,
                "photo": photo_path,
                "ref_audio": profile.get("ref_audio"),
                "ref_text": profile.get("ref_text"),
            })
            print(f"[preview] {spk} तैयार -> {wav_path}", flush=True)
    finally:
        unload()

    manifest_path = f"{tid}_voice_previews.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(previews, f, ensure_ascii=False, indent=2)
    return previews


def lock_approved_voice(speaker_name, wav_path, ref_text=None):
    """यूज़र द्वारा चुनी गई आवाज़ को उसके कैरेक्टर नाम से Google Drive पर स्थायी लॉक करता है।"""
    import shutil

    spk = (speaker_name or "NARRATOR").strip().upper()
    slug = re.sub(r"[^a-z0-9_]+", "_", spk.lower()).strip("_") or "char"
    reg = _load_characters_registry()
    profile = reg.setdefault(
        spk,
        {
            "gender": "male",
            "instruct": "male, young adult, moderate pitch",
            "ref_audio": "narrator_ref.wav" if spk == "NARRATOR" else f"voice_{slug}.wav",
            "ref_text": "narrator_ref.txt" if spk == "NARRATOR" else f"voice_{slug}.txt",
        },
    )
    ref_audio_name = profile["ref_audio"]
    shutil.copy2(wav_path, ref_audio_name)
    drive.upload(ref_audio_name)

    if ref_text is not None and str(ref_text).strip():
        ref_txt_name = profile.get("ref_text") or (
            "narrator_ref.txt" if spk == "NARRATOR" else f"voice_{slug}.txt"
        )
        profile["ref_text"] = ref_txt_name
        with open(ref_txt_name, "w", encoding="utf-8") as f:
            f.write(str(ref_text).strip())
        drive.upload(ref_txt_name)

    _save_characters_registry(reg)
    _ref_cache.clear()
    print(f"[voice] {spk} की आवाज़ Drive पर स्थायी सेव हुई -> {ref_audio_name}", flush=True)
    return ref_audio_name


def _resolve_optional_drive_audio(candidates):
    for name in candidates:
        if drive.download(name, name):
            return name
    return None


def _run_manga_voice(task, data):
    import soundfile as sf

    tid = task["id"]
    model = _load()
    reg = _load_characters_registry()
    if _ensure_character_profiles(reg, data.get("characters")):
        _save_characters_registry(reg)

    languages = data.get("languages") or ["hi"]
    line_pause = np.zeros(int(0.32 * SAMPLE_RATE), dtype=np.float32)
    panel_pause = np.zeros(int(0.45 * SAMPLE_RATE), dtype=np.float32)

    for lang in languages:
        scenes = data.get("scripts", {}).get(lang) or []
        if not scenes:
            continue

        all_words = []
        panel_meta = []
        full_voice_parts = []
        sfx_events = []
        bgm_mood_counts = {}
        global_offset = 0.0

        for s_idx, scene in enumerate(scenes):
            p_idx = int(scene.get("panel_index", s_idx))
            mood = (scene.get("bgm_mood") or "calm").lower()
            bgm_mood_counts[mood] = bgm_mood_counts.get(mood, 0) + 1
            panel_audio_parts = []
            panel_start = global_offset

            for l_idx, line in enumerate(scene.get("lines") or []):
                speaker = (line.get("speaker") or "NARRATOR").strip().upper()
                text = (line.get("text") or "").strip()
                if not text:
                    continue
                profile = reg.get(speaker) or reg["NARRATOR"]
                line_wav = f"{tid}_{lang}_p{p_idx:04d}_l{l_idx:02d}.wav"
                print(f"[voice] {lang} पैनल {s_idx + 1}/{len(scenes)} | {speaker}: बोल रहा है...", flush=True)
                arr = _synthesize_line(model, text, profile, emotion=line.get("emotion"))
                sf.write(line_wav, arr, SAMPLE_RATE)

                sfx_name = line.get("sfx")
                if sfx_name and str(sfx_name).lower() != "null":
                    sfx_path = _resolve_optional_drive_audio(
                        [f"sfx_{sfx_name}.wav", f"sfx_{sfx_name}.mp3", f"{sfx_name}.wav"]
                    )
                    if sfx_path:
                        sfx_events.append({"start": global_offset, "path": sfx_path})

                words = extract_line_words(line_wav, text, arr, global_offset, lang)
                all_words.extend(words)
                try:
                    os.remove(line_wav)
                except OSError:
                    pass

                panel_audio_parts.append(arr)
                panel_audio_parts.append(line_pause)
                global_offset += (len(arr) + len(line_pause)) / SAMPLE_RATE
                del arr, words

            if not panel_audio_parts:
                panel_audio_parts.append(np.zeros(int(1.5 * SAMPLE_RATE), dtype=np.float32))
                global_offset += 1.5
            else:
                panel_audio_parts.append(panel_pause)
                global_offset += len(panel_pause) / SAMPLE_RATE

            panel_arr = np.concatenate(panel_audio_parts)
            panel_wav = f"{tid}_{lang}_panel{p_idx:04d}.wav"
            sf.write(panel_wav, panel_arr, SAMPLE_RATE)
            if task.get("use_drive_media", False):
                drive.upload(panel_wav)

            panel_meta.append({
                "panel_index": p_idx,
                "start": round(panel_start, 3),
                "end": round(global_offset, 3),
                "duration": round(len(panel_arr) / SAMPLE_RATE, 3),
                "audio": panel_wav,
            })
            full_voice_parts.append(panel_arr)
            del panel_audio_parts, panel_arr
            print(f"[voice] {lang}: पैनल {s_idx + 1}/{len(scenes)} पूरा", flush=True)

        full_voice = np.concatenate(full_voice_parts) if full_voice_parts else np.zeros(SAMPLE_RATE, dtype=np.float32)
        del full_voice_parts
        top_mood = max(bgm_mood_counts, key=bgm_mood_counts.get) if bgm_mood_counts else "calm"
        bgm_path = _resolve_optional_drive_audio(
            [f"bgm_{top_mood}.mp3", f"bgm_{top_mood}.wav", "bgm_default.mp3", "bgm_default.wav", "bgm.mp3"]
        )
        mixed = mix_multilayer_audio(full_voice, sfx_events=sfx_events, bgm_path=bgm_path)
        del full_voice
        full_wav = f"{tid}_{lang}_full.wav"
        sf.write(full_wav, mixed, SAMPLE_RATE)
        del mixed

        timeline_path = f"{tid}_{lang}_timeline.json"
        with open(timeline_path, "w", encoding="utf-8") as f:
            json.dump({"panels": panel_meta, "words": all_words}, f, ensure_ascii=False, indent=2)
        if task.get("use_drive_media", False):
            drive.upload(full_wav)
            drive.upload(timeline_path)
        print(f"[voice] भाषा '{lang}' तैयार -> {full_wav} ({len(all_words)} words)", flush=True)
        cleanup_memory()


def _ref():
    """सामान्य आइडिया टास्क के लिए रेफ़रेंस आवाज़ (अगर Drive में ref.wav हो)।"""
    if drive.download(REF_AUDIO_NAME, "ref.wav"):
        text = None
        if drive.download("ref_text.txt", "ref_text.txt"):
            text = open("ref_text.txt", encoding="utf-8").read().strip() or None
        print("[voice] रेफ़रेंस आवाज़ मिली, उसी से क्लोन करूँगा")
        return "ref.wav", text
    return None, None


def run(task):
    import soundfile as sf

    tid = task["id"]
    script_path = f"{tid}_script.json"
    if not os.path.exists(script_path):
        drive.download(script_path, script_path)
    data = json.load(open(script_path, encoding="utf-8"))

    try:
        if data.get("type") == "manga" or "scripts" in data:
            _run_manga_voice(task, data)
            return

        scenes = data["scenes"]
        model = _load()
        ref_audio, ref_text = _ref()
        profile = {"instruct": INSTRUCT, "ref_audio": ref_audio, "ref_text": ref_text}
        for i, sc in enumerate(scenes):
            out = f"{tid}_scene{i:02d}.wav"
            if os.path.exists(out) or drive.download(out, out):
                continue
            arr = _synthesize_line(model, sc["narration"], profile)
            sf.write(out, arr, SAMPLE_RATE)
            print(f"[voice] सीन {i} बना -> {out}")
            drive.upload(out)
    finally:
        unload()
