"""एडिटिंग एजेंट: FFmpeg से हर मंगा पैनल को बिना सिर/सीन काटे सुरक्षित फ्रेम करता है,
Word-by-Word सिंक्ड सबटाइटल्स (.ass) जोड़ता है, और फ़ाइनल MP4 बनाता है।"""
import json
import os
import shutil
import subprocess
import zipfile

from . import drive
from .common import cleanup_memory

FPS = 24


def _ass_time(sec):
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        s += 1
        cs -= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text):
    return (text or "").replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _chunk_words(words, max_words=5, max_chars=34):
    """शब्दों को पढ़ने में आसान 1-लाइन समूहों में बाँटता है।"""
    chunks = []
    cur = []
    cur_len = 0
    for w in words or []:
        word = (w.get("word") or "").strip()
        if not word:
            continue
        add_len = len(word) + (1 if cur else 0)
        if cur and (len(cur) >= max_words or cur_len + add_len > max_chars):
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append(w)
        cur_len += add_len
    if cur:
        chunks.append(cur)
    return chunks


def build_word_ass(words, ass_path, width=1920, height=1080, lang="hi"):
    """Word-by-Word हाइलाइट सबटाइटल्स (.ass) बनाता है जो बोलते वक्त ठीक उसी शब्द को चमकाता है।"""
    font = "Noto Sans Devanagari" if lang == "hi" else "Noto Sans"
    font_size = 54 if height >= width else 64
    margin_v = 56 if height >= width else 140

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{font_size},&H00FFFFFF,&H0000FFFF,&H00101010,&H96000000,-1,0,0,0,100,100,0,0,3,10,0,2,40,40,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for chunk in _chunk_words(words):
        for active_idx, active_w in enumerate(chunk):
            start_t = float(active_w["start"])
            # अगले शब्द के शुरू होने तक या शब्द खत्म होने तक दिखाएँ ताकि कोई झिलमिलाहट न हो
            if active_idx + 1 < len(chunk):
                end_t = max(float(active_w["end"]), float(chunk[active_idx + 1]["start"]))
            else:
                end_t = float(active_w["end"])
            if end_t <= start_t:
                end_t = start_t + 0.15

            parts = []
            for idx, item in enumerate(chunk):
                txt = _escape_ass(item["word"])
                if idx == active_idx:
                    parts.append(r"{\c&H0000FFFF&\b1}" + txt + r"{\c&H00FFFFFF&\b0}")
                else:
                    parts.append(txt)
            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_ass_time(start_t)},{_ass_time(end_t)},Default,,0,0,0,,{line_text}"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")
    return ass_path


def _video_dimensions(fmt):
    if (fmt or "").lower() == "shorts":
        return 1080, 1920
    return 1920, 1080


def _render_panel_clip(panel_img, duration, out_mp4, width, height, reserve_subtitle_space=False):
    """पैनल को बिना सिर या किनारा काटे (blur background + safe box) शांत वीडियो क्लिप बनाता है।"""
    dur = max(0.4, float(duration))
    if reserve_subtitle_space:
        sub_pad = 160 if height >= width else 220
        y_shift = -45 if height >= width else -60
    else:
        sub_pad = 48
        y_shift = 0
    fg_w = width - 48
    fg_h = height - sub_pad

    vf = (
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},boxblur=24:2,eq=brightness=-0.15[bg];"
        f"[0:v]scale={fg_w}:{fg_h}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2{y_shift:+d}"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-t", f"{dur:.3f}", "-i", panel_img,
            "-filter_complex", vf,
            "-r", str(FPS),
            "-threads", "2",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            out_mp4,
        ],
        check=True,
    )


def _unpack_panels(tid):
    panels_dir = f"{tid}_panels"
    if os.path.isdir(panels_dir) and any(f.endswith(".png") for f in os.listdir(panels_dir)):
        return panels_dir
    os.makedirs(panels_dir, exist_ok=True)
    zip_name = f"{tid}_panels.zip"
    if not os.path.exists(zip_name):
        if not drive.download(zip_name, zip_name):
            raise RuntimeError(f"लोकल या Drive में {zip_name} नहीं मिली")
    with zipfile.ZipFile(zip_name, "r") as zf:
        zf.extractall(panels_dir)
    return panels_dir


def _run_manga_edit(task, data):
    from . import youtube_agent

    tid = task["id"]
    panels_dir = _unpack_panels(tid)
    width, height = _video_dimensions(task.get("format") or data.get("format", "long"))
    languages = data.get("languages") or ["hi"]
    use_subtitles = bool(task.get("subtitles", data.get("subtitles", False)))
    rendered_videos = {}

    for lang in languages:
        timeline_name = f"{tid}_{lang}_timeline.json"
        full_wav = f"{tid}_{lang}_full.wav"
        if not os.path.exists(timeline_name) and not drive.download(timeline_name, timeline_name):
            raise RuntimeError(f"टाइमलाइन नहीं मिली: {timeline_name}")
        if not os.path.exists(full_wav) and not drive.download(full_wav, full_wav):
            raise RuntimeError(f"ऑडियो नहीं मिला: {full_wav}")

        timeline = json.load(open(timeline_name, encoding="utf-8"))
        panel_entries = timeline.get("panels") or []
        words = timeline.get("words") or []

        clip_parts = []
        for idx, entry in enumerate(panel_entries, 1):
            p_idx = int(entry["panel_index"])
            panel_img = os.path.join(panels_dir, f"panel_{p_idx:04d}.png")
            if not os.path.exists(panel_img):
                continue
            print(f"[edit] {lang}: पैनल {idx}/{len(panel_entries)} वीडियो क्लिप रेंडर हो रहा है...", flush=True)
            part_mp4 = f"{tid}_{lang}_part{p_idx:04d}.mp4"
            _render_panel_clip(
                panel_img,
                entry["duration"],
                part_mp4,
                width,
                height,
                reserve_subtitle_space=use_subtitles,
            )
            clip_parts.append(part_mp4)

        if not clip_parts:
            raise RuntimeError(f"भाषा '{lang}' के लिए कोई पैनल क्लिप नहीं बना")

        lst = f"{tid}_{lang}_list.txt"
        with open(lst, "w", encoding="utf-8") as f:
            for p in clip_parts:
                f.write(f"file '{p}'\n")

        silent_mp4 = f"{tid}_{lang}_silent.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", silent_mp4],
            check=True,
        )
        for p in clip_parts:
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.remove(lst)
        except OSError:
            pass

        out_mp4 = f"{tid}_{lang}_final.mp4"
        if use_subtitles:
            ass_path = f"{tid}_{lang}_subs.ass"
            build_word_ass(words, ass_path, width=width, height=height, lang=lang)
            ass_escaped = ass_path.replace("\\", "/").replace(":", "\\:")
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", silent_mp4,
                    "-i", full_wav,
                    "-vf", f"ass={ass_escaped}",
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-shortest",
                    "-threads", "2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k",
                    out_mp4,
                ],
                check=True,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", silent_mp4,
                    "-i", full_wav,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-shortest",
                    "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k",
                    out_mp4,
                ],
                check=True,
            )
        try:
            os.remove(silent_mp4)
        except OSError:
            pass
        if task.get("use_drive_media", False):
            drive.upload(out_mp4)
        rendered_videos[lang] = out_mp4
        print(f"[edit] भाषा '{lang}' का फ़ाइनल वीडियो तैयार -> {out_mp4}", flush=True)
        cleanup_memory()

    if task.get("youtube_upload", True):
        uploaded = youtube_agent.upload_manga_videos(task, data, rendered_videos)
        if uploaded:
            task["youtube_videos"] = uploaded
            if task.get("use_drive_media", False) and task.get("cleanup_drive_after_youtube", True) and len(uploaded) == len(rendered_videos):
                try:
                    for nm in [f"{tid}_panels.zip", f"{tid}_panels.json", f"{tid}_script.json"]:
                        drive.delete(nm)
                    for lang, out_mp4 in rendered_videos.items():
                        for nm in [out_mp4, f"{tid}_{lang}_full.wav", f"{tid}_{lang}_timeline.json"]:
                            drive.delete(nm)
                        timeline = json.load(open(f"{tid}_{lang}_timeline.json", encoding="utf-8"))
                        for entry in timeline.get("panels") or []:
                            if entry.get("audio"):
                                drive.delete(entry["audio"])
                    print(f"[edit] YouTube अपलोड के बाद {tid} की टेम्प ड्राइव फ़ाइलें साफ़ की गईं")
                except Exception as e:  # noqa
                    print(f"[edit] चेतावनी: Drive टेम्प फ़ाइल सफ़ाई में त्रुटि ({e})")

    # लोकल टेम्प इमेज/ऑडियो/वीडियो फ़ाइलें पूरी तरह साफ़ करें (सिर्फ़ series_history.json सुरक्षित रहेगा)
    if task.get("cleanup_local", True):
        shutil.rmtree(f"{tid}_raw_pages", ignore_errors=True)
        shutil.rmtree(f"{tid}_panels", ignore_errors=True)
        for fname in list(os.listdir(".")):
            if fname.startswith(f"{tid}_") and fname.endswith((".wav", ".ass", ".txt", ".json")):
                os.remove(fname)
        for lang, out_mp4 in rendered_videos.items():
            for p in [f"{tid}_{lang}_silent.mp4"]:
                if os.path.exists(p):
                    os.remove(p)
            for fname in list(os.listdir(".")):
                if fname.startswith(f"{tid}_{lang}_part") and fname.endswith(".mp4"):
                    os.remove(fname)
            if task.get("youtube_videos") and os.path.exists(out_mp4):
                os.remove(out_mp4)


def run(task):
    tid = task["id"]
    script_path = f"{tid}_script.json"
    if not os.path.exists(script_path):
        drive.download(script_path, script_path)
    data = json.load(open(script_path, encoding="utf-8"))

    if data.get("type") == "manga" or "scripts" in data:
        _run_manga_edit(task, data)
        return

    n = len(data["scenes"])
    parts = []
    for i in range(n):
        a, c, o = f"{tid}_scene{i:02d}.wav", f"{tid}_scene{i:02d}.mp4", f"{tid}_part{i:02d}.mp4"
        for nm in (a, c):
            if not os.path.exists(nm) and not drive.download(nm, nm):
                raise RuntimeError("फ़ाइल नहीं मिली: " + nm)
        # क्लिप छोटा हो तो दोहराता है, आवाज़ खत्म होते ही कट जाता है
        subprocess.run(
            ["ffmpeg", "-y", "-stream_loop", "-1", "-i", c, "-i", a,
             "-map", "0:v:0", "-map", "1:a:0", "-shortest",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", o],
            check=True,
        )
        parts.append(o)
    lst = f"{tid}_list.txt"
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    out = f"{tid}_final.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    drive.upload(out)
