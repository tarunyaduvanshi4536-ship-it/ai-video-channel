# नोटबुक A (GPU): मंगा पैनल क्रॉपिंग, स्क्रिप्ट (Gemini/OpenRouter Vision),
# OmniVoice से मल्टी-कैरेक्टर + नैरेटर आवाज़, SFX/BGM मिक्सिंग और Word Timestamps।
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

from agents import common, script_agent, voice_agent  # noqa: E402

common.start_watchdog()
q = common.load_queue()
common.run_stage(q, "pending", "script_done", script_agent.run)
common.run_stage(q, "script_done", "audio_done", voice_agent.run)
print("नोटबुक A पूरी।")
