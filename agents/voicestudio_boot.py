import subprocess
import time

import requests

URL = "http://localhost:3900"


def healthy():
    try:
        return requests.get(URL + "/health", timeout=3).ok
    except Exception:
        return False


def ensure_running(start_cmd, wait=1800):
    """VoiceStudio का बैकएंड चालू न हो तो start_cmd से चालू करता है, फिर /health का इंतज़ार।"""
    if healthy():
        return
    subprocess.Popen(start_cmd, shell=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        if healthy():
            return
        time.sleep(10)
    raise RuntimeError("VoiceStudio चालू नहीं हुआ। main.py में START_CMD जाँचिए।")
