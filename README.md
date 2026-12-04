# AI Video Channel — GitHub + Google Colab मंगा ऑटोमेशन (100% फ्री)

यह प्रोजेक्ट **GitHub + Google Colab (T4 GPU) + MangaDex API + OmniVoice + YouTube Data API** से चलता है। आपकी Google Drive में कोई इमेज, ऑडियो या वीडियो स्टोर नहीं होता—केवल `queue.json`, `series_history.json` और `characters.json` सेव रहते हैं ताकि कभी डुप्लीकेट चैप्टर न बने।

## मुख्य फ़ाइलें
- **`colab_manga_runner.ipynb`:** Google Colab में चलाने वाली मुख्य नोटबुक (GitHub से ताज़ा कोड खींचती है और पूरा पाइपलाइन चलाती है)।
- **`agents/manga_watcher.py`:** MangaDex से ट्रेंडिंग मंगा चुनती है, `series_history.json` में हिस्ट्री रखती है और एक बार में 1 चैप्टर क्यू में डालती है।
- **`agents/manga_panels.py`:** पैनल्स को सही मंगा क्रम (`rtl` / `webtoon` / `ltr`) में बिना सिर/सीन काटे क्रॉप करती है।
- **`agents/script_agent.py`:** Gemini (मुख्य) और OpenRouter (बैकअप) से **Narrator + हर कैरेक्टर** की अलग स्क्रिप्ट **हिंदी व इंग्लिश** में बनाती है।
- **`agents/voice_agent.py`:** फ्री ओपन-सोर्स **`k2-fsa/OmniVoice`** से अलग-अलग आवाज़ें, मल्टी-लेयर ऑडियो (SFX/BGM) और word-by-word टाइमस्टैम्प बनाती है।
- **`agents/edit_agent.py`:** ब्लर-बैकग्राउंड में पैनल फ़िट करके बोलते हुए शब्दों को चमकाने वाले सबटाइटल्स के साथ फ़ाइनल MP4 बनाती है और अपलोड के बाद सारी टेम्प फ़ाइलें डिलीट कर देती है।
- **`agents/youtube_agent.py`:** YouTube पर `[Hindi]` और `[English]` दोनों वीडियो अपलोड करती है (डिफ़ॉल्ट `private`)।

## Colab Secrets (🔑) में सेट की जाने वाली चाबियाँ
1. `GITHUB_TOKEN` *(अगर रिपॉज़िटरी Private है)*
2. `DRIVE_TOKEN_JSON`
3. `DRIVE_ROOT_ID`
4. `YOUTUBE_TOKEN_JSON`
5. `GEMINI_API_KEY`
6. `OPENROUTER_API_KEY` *(बैकअप के लिए)*
