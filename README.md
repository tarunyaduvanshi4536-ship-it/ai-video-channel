# AI Video Channel — मंगा से YouTube ऑटोमेशन पाइपलाइन (100% फ्री)

यह प्रोजेक्ट **GitHub Actions + Kaggle (फ्री GPU/CPU) + Google Drive + YouTube Data API** से पूरी तरह हैंड्स-फ़्री चलता है—आपको किसी लोकल GPU या पेड Cloud VPS की ज़रूरत नहीं है।

## मुख्य फ़ीचर्स
- **स्मार्ट मंगा पैनल क्रॉपिंग (`agents/manga_panels.py`):** CBZ, ZIP, PDF या इमेज से पैनल्स को सही क्रम (`rtl` / `ltr` / `webtoon`) में बिना सिर या सीन बीच से काटे निकालता है।
- **विज़न स्क्रिप्टिंग (`agents/script_agent.py`):** Gemini / OpenRouter Vision से **Narrator + हर कैरेक्टर** की अलग स्क्रिप्ट एक साथ **हिंदी और इंग्लिश** (`["hi", "en"]`) में बनाता है।
- **रियल मल्टी-वॉइस + मल्टी-लेयर ऑडियो (`agents/voice_agent.py`):** **`k2-fsa/OmniVoice`** (Apache 2.0 फ्री ओपन-सोर्स) से हर कैरेक्टर को अलग आवाज़ देता है (`characters.json` में सेव), Optional SFX + BGM (Auto-Ducking) जोड़ता है, और `faster-whisper` से word-by-word टाइमिंग निकालता है।
- **सेफ़ पैनल वीडियो + Word-by-Word सबटाइटल्स (`agents/edit_agent.py`):** पैनल को ब्लर-बैकग्राउंड में बिना काटे फ़िट करता है और ठीक बोलते वक़्त हर शब्द को हाइलाइट करने वाले `.ass` सबटाइटल्स जोड़ता है।
- **YouTube ऑटो-अपलोड (`agents/youtube_agent.py`):** एक ही चैनल पर हिंदी और इंग्लिश दोनों वीडियो अपलोड करता है और लोकल टेम्प फ़ाइलें साफ़ कर देता है।
- **डेली ट्रेंडिंग व न्यू-रिलीज़ वॉचर (`agents/manga_watcher.py`):** एक बार में एक ही मंगा पूरा करता है, `series_history.json` में हिस्ट्री रखता है, AniList से ट्रेंडिंग लिस्ट अपडेट करता है, और नई बुक/चैप्टर आते ही अपने-आप फिर से शुरू करता है।

## सेटअप कैसे करें (कदम-दर-कदम)

1. **GitHub पर प्राइवेट रिपॉज़िटरी बनाएँ:** इस फ़ोल्डर की सारी फ़ाइलें सीधे GitHub Desktop से अपनी प्राइवेट रिपॉज़िटरी में Push करें।
2. **GitHub Secrets जाँचें (`Settings -> Secrets and variables -> Actions`):**
   - `KAGGLE_USERNAME` और `KAGGLE_API_TOKEN` (या `KAGGLE_KEY`)
   - `DRIVE_TOKEN_JSON` और `DRIVE_ROOT_ID`
   - `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, और/या `LLM_API_KEY` + `LLM_BASE_URL`
   - `YOUTUBE_TOKEN_JSON` (YouTube अपलोड के लिए) और वैकल्पिक `YOUTUBE_PRIVACY` (`private`, `unlisted`, या `public`)
3. **Google Drive में फ़ाइलें डालें (`DRIVE_ROOT_ID` फ़ोल्डर में):**
   - अपनी मंगा फ़ाइलें (जैसे `chapter1.cbz`, `chapter2.cbz`, या `.pdf`) अपलोड करें।
   - (वैकल्पिक) असली जैसी वॉइस क्लोनिंग के लिए `narrator_ref.wav` / `voice_hero.wav` और बैकग्राउंड म्यूज़िक के लिए `bgm_tense.mp3` / `bgm_default.mp3` डाल सकते हैं।
4. **चलाएँ:** GitHub Actions टैब में **Run workflow** दबाएँ—इसके बाद यह रोज़ सुबह 07:00 IST और शाम 19:00 IST अपने-आप चलता रहेगा।
