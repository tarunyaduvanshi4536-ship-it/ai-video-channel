# नोटबुक A (GPU): मंगा के लिए पूरा पाइपलाइन एक ही सेशन में लोकल टेम्प स्टोरेज पर चलता है
# (डाउनलोड -> पैनल क्रॉपिंग -> विज़न स्क्रिप्ट -> OmniVoice -> FFmpeg वीडियो + सबटाइटल्स -> YouTube अपलोड -> टेम्प सफ़ाई)।
# आपकी Google Drive में कोई इमेज/ऑडियो/वीडियो स्टोर नहीं होता—सिर्फ़ queue.json, series_history.json और characters.json रहते हैं।
import subprocess
import sys

subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "google-api-python-client", "google-auth", "requests",
        "omnivoice", "soundfile", "numpy", "pillow",
        "opencv-python-headless", "pymupdf", "faster-whisper",
    ],
    check=True,
)
subprocess.run(
    ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq ffmpeg fonts-noto-core || true"],
    check=False,
)

from agents import common, edit_agent, script_agent, voice_agent  # noqa: E402

common.start_watchdog()
q = common.load_queue()


def _run_manga_all_in_one(task):
    if not script_agent.is_manga_task(task):
        return
    script_agent.run(task)
    voice_agent.run(task)
    edit_agent.run(task)


# मंगा टास्क एक ही सेशन में pending -> finished पूरे होते हैं (Drive मीडिया स्टोरेज के बिना)
common.run_stage(q, "pending", "finished", _run_manga_all_in_one, predicate=script_agent.is_manga_task)

# सामान्य (नॉन-मंगा Flow) टास्क पुराने 2-स्टेज तरीके से चलते हैं
is_normal = lambda t: not script_agent.is_manga_task(t)
common.run_stage(q, "pending", "script_done", script_agent.run, predicate=is_normal)
common.run_stage(q, "script_done", "audio_done", voice_agent.run, predicate=is_normal)

print("नोटबुक A पूरी।")
