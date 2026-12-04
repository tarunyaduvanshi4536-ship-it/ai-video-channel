# नोटबुक B (CPU): मंगा वीडियो रेंडरिंग (सेफ़ पैनल फ्रेमिंग + Word-by-Word हिंदी/इंग्लिश सबटाइटल्स)
# और YouTube ऑटो-अपलोड। सामान्य टास्क होने पर ही Playwright/Flow चलता है।
import subprocess
import sys

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "google-api-python-client", "google-auth", "requests"],
    check=True,
)
# हिंदी देवनागरी सबटाइटल्स के लिए Noto Sans Devanagari फ़ॉन्ट सुनिश्चित करें
subprocess.run(
    ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq ffmpeg fonts-noto-core || true"],
    check=False,
)

from agents import common, edit_agent, script_agent  # noqa: E402

common.start_watchdog()
q = common.load_queue()

needs_flow = any(
    t.get("status") == "audio_done" and not script_agent.is_manga_task(t)
    for t in q.get("tasks", [])
)
if needs_flow:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], check=True)
    subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
    from agents import flow_agent  # noqa: E402

    def _clip_or_skip(task):
        if script_agent.is_manga_task(task):
            return
        flow_agent.run(task)

    common.run_stage(q, "audio_done", "clips_done", _clip_or_skip)
else:
    # मंगा टास्क में पैनल पहले से क्रॉप हैं, इसलिए सीधे एडिटिंग स्टेज पर जाएँ
    common.run_stage(q, "audio_done", "clips_done", lambda _t: None)

common.run_stage(q, "clips_done", "finished", edit_agent.run)
print("नोटबुक B पूरी।")
