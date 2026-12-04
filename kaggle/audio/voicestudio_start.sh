#!/bin/bash
# VoiceStudio को Kaggle पर इंस्टॉल करके पोर्ट 3900 पर चालू करता है।
set -e
export PATH="/root/.bun/bin:$PATH"
export UV_HTTP_TIMEOUT=300
cd /kaggle/working
if [ ! -d VoiceStudio ]; then
  git clone --depth 1 https://github.com/debpalash/VoiceStudio.git VoiceStudio
fi
cd VoiceStudio
apt-get -qq update && apt-get -qq install -y ffmpeg libsndfile1 lsof
if ! command -v bun >/dev/null 2>&1; then
  curl -fsSL https://bun.sh/install | bash
fi
pip install -q uv
bun install --frozen-lockfile
bun run --cwd electron build:web
uv pip install --system --no-cache --constraint deploy/torch-constraints.txt .
mkdir -p .venv
python3 scripts/setup.py
python3 "$(dirname "$0")/voicestudio_patch.py"
python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("k2-fsa/OmniVoice")
snapshot_download("Systran/faster-whisper-base")
PY
kill -9 $(lsof -t -i:3900) 2>/dev/null || true
export OMNIVOICE_SERVER_MODE=1
export OMNIVOICE_ALLOWED_HOSTS="*"
export OMNIVOICE_DATA_DIR=/kaggle/working/omnivoice_data
export PYTHONUNBUFFERED=1
exec python3 -m uvicorn main:app --app-dir backend --host 0.0.0.0 --port 3900
