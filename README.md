# AI Video Channel — GitHub Actions + Kaggle GPU मंगा ऑटोमेशन (100% फ्री)

यह प्रोजेक्ट **GitHub Actions + Kaggle GPU + MangaDex API + OmniVoice + YouTube Data API** से चलता है। आपकी Google Drive में कोई इमेज, ऑडियो या वीडियो स्टोर नहीं होता—केवल `queue.json`, `series_history.json` और `characters.json` सेव रहते हैं ताकि कभी डुप्लीकेट चैप्टर न बने।

## मुख्य फ़ाइलें
- **`.github/workflows/run_kaggle_pipeline.yml` व `scripts/trigger_kaggle.py`:** GitHub Secrets की `KAGGLE_API_TOKEN` से रोज़ अपने-आप (या *Run workflow* बटन से) Kaggle GPU रनर को पुश व ट्रिगर करती है।
- **`kaggle_manga_runner.ipynb`:** Kaggle में चलने वाली Anti-Crash / Low-RAM नोटबुक (`/tmp` वर्किंग डायरेक्टरी, NumPy पैनल क्रॉप, स्टेज-वार मेमोरी सफ़ाई)।
- **`agents/manga_watcher.py`:** MangaDex से ट्रेंडिंग मंगा चुनती है, `series_history.json` में हिस्ट्री रखती है और एक बार में 1 चैप्टर क्यू में डालती है।
- **`agents/manga_panels.py`:** पैनल्स को सही मंगा क्रम (`rtl` / `webtoon` / `ltr`) में बिना सिर/सीन काटे क्रॉप करती है (Kaggle पर सुरक्षित NumPy मोड)।
- **`agents/script_agent.py`:** OpenRouter (`:free` NVIDIA/Gemma/Particle Vision, मुख्य) और Gemini (बैकअप) से **Narrator + हर कैरेक्टर** की अलग स्क्रिप्ट **हिंदी व इंग्लिश** में बनाती है।
- **`agents/voice_agent.py`:** फ्री ओपन-सोर्स **`k2-fsa/OmniVoice`** से अलग-अलग आवाज़ें, मल्टी-लेयर ऑडियो (SFX/BGM) और word-by-word टाइमस्टैम्प बनाती है, फिर VRAM/RAM खाली कर देती है।
- **`agents/edit_agent.py`:** ब्लर-बैकग्राउंड में पैनल फ़िट करके बोलते हुए शब्दों को चमकाने वाले सबटाइटल्स के साथ फ़ाइनल MP4 बनाती है और अपलोड के बाद सारी टेम्प फ़ाइलें डिलीट कर देती है।
- **`agents/youtube_agent.py`:** YouTube पर `[Hindi]` और `[English]` वीडियो अपलोड करती है (डिफ़ॉल्ट `private`)।

## GitHub + Kaggle ऑटो-सेटअप कैसे करें
1. **GitHub Secrets & Variables (रिपॉज़िटरी Settings -> Secrets and variables -> Actions):**
   - **Secrets** में `KAGGLE_API_TOKEN` जोड़ें।
   - **Variables** में `KAGGLE_KERNEL_ID` जोड़ें (जैसे `<आपका_kaggle_username>/ai-video-channel-manga`)।
2. **Kaggle नोटबुक Secrets (सिर्फ़ 1 बार):**
   - पहली बार GitHub Actions से नोटबुक पुश होने पर (या पहले से बनी नोटबुक में) Kaggle पर **Add-ons -> Secrets** खोलकर ये चाबियाँ नोटबुक से अटैच (टिक) करें: `DRIVE_TOKEN_JSON`, `DRIVE_ROOT_ID`, `YOUTUBE_TOKEN_JSON`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` *(वैकल्पिक: `HF_TOKEN`, `YOUTUBE_PRIVACY`)*।
   - Settings में **Accelerator: GPU T4 x2 / P100**, **Internet: ON**, **Persistence: No persistence** रखें।
3. **चलाना:** GitHub के **Actions** टैब से **Auto Run Manga Pipeline on Kaggle -> Run workflow** दबाएँ (या यह रोज़ तय समय पर खुद चलेगा)।
