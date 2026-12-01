# YouTube Shorts & Longs Automation

**Daily 3-video pipeline running on Kaggle (free CPU)**  
Topics: Science, AI, History (mixed)  
Style: 2D stickman characters in 3D amusement-park world (vertical 9:16)

---

## What runs daily

| Video | Type | Length | Topics |
|-------|------|--------|--------|
| 1 | Short | ~60s | Science / AI / History (rotating) |
| 2 | Short | ~60s | Different topic from #1 |
| 3 | Long | ≤15 min | Deep-dive on one topic |

All generated automatically at **07:00 IST** via GitHub Actions → Kaggle.

---

## Architecture

```
GitHub Actions (cron 07:00 IST)
    │
    ▼
Kaggle CPU Notebook (free, 30h/mo)
    │
    ├──► FreeLLMAPI (GitHub repo, runs inside Kaggle)
    │       ├──► Script generation (Gemini / OpenRouter)
    │       └──► Topic selection
    │
    ├──► Image generation (SDXL via FreeLLMAPI providers)
    │       └──► Stickman + 3D park style prompts
    │
    ├──► TTS (Edge TTS / Kokoro via FreeLLMAPI)
    │       └──► English, 20% faster
    │
    ├──► Video assembly (MoviePy / FFmpeg)
    │       └──► Captions ON (word-by-word, yellow highlights)
    │
    └──► Upload to YouTube (OAuth token)
```

---

## Required GitHub Secrets

| Secret | Source |
|--------|--------|
| `GEMINI_API_KEY` | Google AI Studio |
| `OPENROUTER_API_KEY` | OpenRouter |
| `FREE_LLM_API_KEY` | Your FreeLLMAPI instance |
| `YOUTUBE_CLIENT_ID` | Google Cloud Console |
| `YOUTUBE_CLIENT_SECRET` | Google Cloud Console |
| `YOUTUBE_REFRESH_TOKEN` | OAuth playground |
| `KAGGLE_USERNAME` | Kaggle account |
| `KAGGLE_KEY` | Kaggle API token |

---

## Local development

```bash
# Install FreeLLMAPI (for local testing)
git clone https://github.com/your-org/FreeLLMAPI
cd FreeLLMAPI
pip install -r requirements.txt
python -m freel_lm_api --host 0.0.0.0 --port 8000
```

---

## Project structure

```
.
├── .github/
│   └── workflows/
│       └── daily-video.yml          # GitHub Actions cron
├── kaggle/
│   ├── main.ipynb                   # Entry point (runs on Kaggle)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── topic_selector.py        # Picks 3 topics daily
│   │   ├── script_writer.py         # Calls FreeLLMAPI for scripts
│   │   ├── prompt_builder.py        # Builds image prompts from scripts
│   │   ├── image_gen.py             # Calls FreeLLMAPI for images
│   │   ├── tts_gen.py               # Calls FreeLLMAPI for audio
│   │   ├── video_assemble.py        # MoviePy + captions
│   │   └── youtube_upload.py        # YouTube Data API v3
│   ├── config/
│   │   ├── style_prompt.yaml        # Visual style (from Gemini analysis)
│   │   ├── topics.yaml              # Topic pools & weights
│   │   └── voice.yaml               # TTS settings
│   └── requirements.txt
├── freel_lm_api/                    # Submodule (FreeLLMAPI)
└── SETUP.md                         # Step-by-step setup guide
```

---

## Visual style (from reference video)

**Style prompt** (appended to every image prompt):
```
stylized 3D amusement park environment, bright vivid colors, clean game-engine textures, 2D flat white oval-head stick-limb cartoon character with bold black outlines, expressive face, dynamic camera angle, crisp shadows, vertical 9:16 framing, playful cartoon physics aesthetic
```

**Negative prompt:**
```
photorealistic, 3D realistic human skin, gritty textures, dark horror, blurry bokeh, anime, complex text, watermarks, low resolution, messy anatomy
```

**Key traits:**
- Vertical 9:16 (Shorts format)
- 2D white oval-head stickman characters, bold black outlines
- 3D low-poly amusement park backgrounds
- High-saturation primary colors (day) / neon glows (night)
- Fast cuts: 1.5–4s per shot
- Word-by-word captions, bottom-center, yellow highlights
- Dynamic camera: pans, orbits, dramatic angles

---

## Quick start

1. Fork this repo
2. Add all **GitHub Secrets** above
2. Enable GitHub Actions
3. Run workflow manually once to test
4. Check Kaggle for notebook execution logs
5. Videos appear on your YouTube channel daily at ~07:15 IST

---

## Customization

- **Topics**: Edit `kaggle/config/topics.yaml`
- **Visual style**: Edit `kaggle/config/style_prompt.yaml`
- **Voice/speed**: Edit `kaggle/config/voice.yaml`
- **Schedule**: Edit `.github/workflows/daily-video.yml` cron
- **Video lengths**: Edit `topic_selector.py` constants