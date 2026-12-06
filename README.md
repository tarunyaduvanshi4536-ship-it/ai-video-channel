# AI Video Channel — GitHub + Kaggle GPU मंगा ऑटोमेशन (100% फ्री)

यह प्रोजेक्ट **GitHub + Kaggle GPU + MangaDex API + OmniVoice + YouTube Data API** से चलता है। आपकी Google Drive में कोई इमेज, ऑडियो या वीडियो स्टोर नहीं होता—केवल `queue.json`, `series_history.json` और `characters.json` सेव रहते हैं ताकि कभी डुप्लीकेट चैप्टर न बने।

## मुख्य फ़ाइलें
- **`kaggle_manga_runner.ipynb`:** Kaggle में चलाने वाली मुख्य नोटबुक (GitHub से ताज़ा कोड खींचती है और पूरा पाइपलाइन चलाती है)।
- **`agents/manga_watcher.py`:** MangaDex से ट्रेंडिंग मंगा चुनती है, `series_history.json` में हिस्ट्री रखती है और एक बार में 1 चैप्टर क्यू में डालती है।
- **`agents/manga_panels.py`:** पैनल्स को सही मंगा क्रम (`rtl` / `webtoon` / `ltr`) में बिना सिर/सीन काटे क्रॉप करती है।
- **`agents/script_agent.py`:** OpenRouter (`:free` NVIDIA/Gemma/Particle Vision, मुख्य) और Gemini (बैकअप) से **Narrator + हर कैरेक्टर** की अलग स्क्रिप्ट **हिंदी व इंग्लिश** में बनाती है।
- **`agents/voice_agent.py`:** फ्री ओपन-सोर्स **`k2-fsa/OmniVoice`** से अलग-अलग आवाज़ें, मल्टी-लेयर ऑडियो (SFX/BGM) और word-by-word टाइमस्टैम्प बनाती है।
- **`agents/edit_agent.py`:** ब्लर-बैकग्राउंड में पैनल फ़िट करके बोलते हुए शब्दों को चमकाने वाले सबटाइटल्स के साथ फ़ाइनल MP4 बनाती है और अपलोड के बाद सारी टेम्प फ़ाइलें डिलीट कर देती है।
- **`agents/youtube_agent.py`:** YouTube पर `[Hindi]` और `[English]` वीडियो अपलोड करती है (डिफ़ॉल्ट `private`)।

## Kaggle में सेटअप कैसे करें
1. Kaggle पर **Create -> New Notebook** खोलें -> **File -> Import Notebook** से `kaggle_manga_runner.ipynb` अपलोड करें।
2. दाएँ पैनल में **Accelerator: GPU T4 x2 (या P100)** और **Internet: ON** करें।
3. ऊपर **Add-ons -> Secrets** में ये चाबियाँ जोड़कर नोटबुक से अटैच (टिक) करें:
   - `GITHUB_TOKEN` *(अगर रिपॉज़िटरी Private है)*
   - `DRIVE_TOKEN_JSON` और `DRIVE_ROOT_ID`
   - `YOUTUBE_TOKEN_JSON`
   - `OPENROUTER_API_KEY` और `GEMINI_API_KEY`
   - *(वैकल्पिक)* `HF_TOKEN`, `YOUTUBE_PRIVACY`
4. चलाने के लिए **Run All** दबाएँ, या ब्राउज़र/PC बंद करके बैकग्राउंड में चलाने के लिए **Save Version -> Save & Run All (Commit)** दबाएँ।
