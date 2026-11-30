# AI Video Channel

GitHub = brain. Kaggle = two workers (GPU for images, CPU for voice + video). Google Drive = shared folder.
Everything is original content: science "what if" videos, knowledge explainers, AI-written stories.
Setup steps are in SETUP_GUIDE.md (separate file).

    ai-video-channel/
      config.yaml                  settings: language, voices, image style, content mix, captions on/off
      requirements.txt             needed only by the brain
      state.json                   topics already made (the brain updates this)
      .github/workflows/daily.yml  the daily timer
      brain/                       run_daily.py, content.py, drive_io.py, youtube.py
      kaggle/gpu_worker/           gpu_worker.py + kernel-metadata.json
      kaggle/cpu_worker/           cpu_worker.py + kernel-metadata.json
      tools/get_tokens.py          run once on your PC to get Google tokens
      logs/                        one log file per daily run
