# Setup Guide — YouTube Automation on Kaggle

Follow these steps exactly. Total time: ~20 minutes.

---

## 1. Create GitHub Repository

```bash
# On GitHub web: New repository → "youtube-automation" → Public
# Clone locally:
git clone https://github.com/YOUR_USERNAME/youtube-automation
cd youtube-automation
```

---

## 2. Add GitHub Secrets

Go to **Settings → Secrets and variables → Actions → New repository secret**. Add all 8:

| Secret Name | Value |
|-------------|-------|
| `GEMINI_API_KEY` | From https://aistudio.google.com/apikey |
| `OPENROUTER_API_KEY` | From https://openrouter.ai/keys |
| `FREE_LLM_API_KEY` | Your FreeLLMAPI key (or generate one) |
| `YOUTUBE_CLIENT_ID` | Google Cloud Console → APIs & Services → Credentials |
| `YOUTUBE_CLIENT_SECRET` | Same place as above |
| `YOUTUBE_REFRESH_TOKEN` | See step 3 |
| `KAGGLE_USERNAME` | Your Kaggle username |
| `KAGGLE_KEY` | Kaggle → Settings → API → "Create New Token" (kaggle.json) |

---

## 3. Get YouTube Refresh Token

One-time manual step:

```bash
# Install Google auth library
pip install google-auth-oauthlib google-auth-httplib2

# Run this script (replace with your client ID/secret)
python3 << 'EOF'
from google_auth_oauthlib.flow import InstalledAppFlow
flow = InstalledAppFlow.from_client_config(
    {
        "installed": {
            "client_id": "YOUR_CLIENT_ID",
            "client_secret": "YOUR_CLIENT_SECRET",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"]
        }
    },
    scopes=["https://www.googleapis.com/auth/youtube.upload"]
)
creds = flow.run_local_server(port=0)
print("REFRESH_TOKEN:", creds.refresh_token)
EOF
```

Copy the printed `REFRESH_TOKEN` → paste as `YOUTUBE_REFRESH_TOKEN` secret.

---

## 4. Push Project Files

```bash
# Copy all files from this zip into your repo
git add .
git commit -m "Initial commit: YouTube automation pipeline"
git push origin main
```

---

## 5. Test Run

1. Go to **Actions** tab in GitHub
2. Click **"Daily Video Generation"** workflow
3. Click **"Run workflow"** → **Run workflow**
4. Watch the run log — it will:
   - Trigger Kaggle notebook
   - Kaggle runs FreeLLMAPI internally
   - Generates 3 videos
   - Uploads to YouTube

Check Kaggle → **Code** → your notebook for detailed logs.

---

## 6. Verify First Videos

- Go to your YouTube channel → **Content**
- Should see 3 new videos (2 Shorts, 1 Long)
- Shorts: vertical, ~60s, captions on
- Long: horizontal or vertical, ≤15 min

---

## 7. Automatic Daily Runs

Workflow runs automatically at **07:00 IST** (cron: `30 1 * * *` UTC).

No further action needed. Check channel daily.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Kaggle "No internet" | Notebook metadata: `"kernel_spec": {"name": "python3", "argv": ["python", "-m", "ipykernel_launcher", "-f", "{connection_file}"]}` + enable internet in Kaggle settings |
| FreeLLMAPI fails | Check `FREE_LLM_API_KEY` secret; verify providers configured in FreeLLMAPI |
| YouTube upload 401 | Refresh token expired → re-run step 3 |
| Videos not appearing | Check Kaggle notebook output for errors; verify API quotas |
| Style looks wrong | Edit `kaggle/config/style_prompt.yaml` |

---

## Customizing

| To change... | Edit file |
|--------------|-----------|
| Topics & weights | `kaggle/config/topics.yaml` |
| Visual style | `kaggle/config/style_prompt.yaml` |
| Voice / speed | `kaggle/config/voice.yaml` |
| Schedule | `.github/workflows/daily-video.yml` |
| Video counts/lengths | `kaggle/pipeline/topic_selector.py` |

---

## File Overview

```
.github/workflows/daily-video.yml   # Cron trigger → Kaggle API
kaggle/main.ipynb                   # Kaggle entry point
kaggle/pipeline/topic_selector.py   # Picks 3 topics/day
kaggle/pipeline/script_writer.py    # FreeLLMAPI → scripts
kaggle/pipeline/prompt_builder.py   # Scripts → image prompts
kaggle/pipeline/image_gen.py        # FreeLLMAPI → images
kaggle/pipeline/tts_gen.py          # FreeLLMAPI → audio
kaggle/pipeline/video_assemble.py   # MoviePy → final MP4
kaggle/pipeline/youtube_upload.py   # YouTube API → upload
kaggle/config/style_prompt.yaml     # Visual style prompts
kaggle/config/topics.yaml           # Topic pools
kaggle/config/voice.yaml            # TTS settings
kaggle/requirements.txt             # Python deps
```

---

## Costs

- **GitHub Actions**: Free (public repo)
- **Kaggle CPU**: Free (30 hours/month)
- **FreeLLMAPI providers**: Free tiers (Gemini, OpenRouter, etc.)
- **YouTube API**: Free quota (10k units/day)

Total: **$0/month**