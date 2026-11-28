import json, random, time


KINDS = {
    "whatif": "Suggest one fascinating physics or science what-if question "
              "(for example: what happens when a bullet moving at a given speed hits a wall).",
    "explainer": "Suggest one deep, interesting knowledge topic about a famous place, "
                 "invention or historical event (for example: the Taj Mahal).",
    "story": "Invent one ORIGINAL short story premise with a strong hook, "
             "two or three named characters and a twist ending.",
}


def _extract_json(text):
    """Models without a JSON mode may wrap the answer in ```json fences or add chatter."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b == -1:
        raise ValueError("no JSON object in model reply")
    return json.loads(text[a:b + 1])


class LLM:
    """Gemini first (google-genai), then OpenRouter models, so one busy or out-of-quota provider cannot stop the run."""

    def __init__(self, api_key, models, openrouter_key=None, openrouter_models=None):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.models = models
        self.or_key = openrouter_key
        self.or_models = openrouter_models or []

    def _gemini(self, name, prompt):
        out = self.client.models.generate_content(
            model=name, contents=prompt,
            config={"response_mime_type": "application/json"})
        return json.loads(out.text)

    def _openrouter(self, name, prompt):
        import requests
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.or_key}"},
            json={"model": name, "max_tokens": 16000,
                  "messages": [{"role": "user",
                                "content": prompt + "\n\nReply with ONE valid JSON object only. No markdown, no commentary."}]},
            timeout=300)
        r.raise_for_status()
        return _extract_json(r.json()["choices"][0]["message"]["content"])

    def ask_json(self, prompt):
        last = None
        tries = [("gemini", m) for m in self.models]
        if self.or_key:
            tries += [("openrouter", m) for m in self.or_models]
        for kind, name in tries:
            fn = self._gemini if kind == "gemini" else self._openrouter
            for attempt in range(5 if kind == "gemini" else 3):
                try:
                    return fn(name, prompt)
                except Exception as e:  # 404 gone, 429 quota, 503 busy, bad JSON, etc.
                    last = e
                    print(f"[llm] {name} try {attempt + 1} failed: {e}", flush=True)
                    msg = str(e)
                    if "404" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        break  # model gone or quota used up: retrying is pointless, try the next one
                    time.sleep(15 * (attempt + 1))
        raise last


def _ask_json(model, prompt):
    return model.ask_json(prompt)


def pick_topic(cfg, state, model):
    mix = cfg["content_mix"]
    kind = random.choices(list(mix), weights=list(mix.values()))[0]
    used = "; ".join(state["used_topics"][-100:]) or "none yet"
    data = _ask_json(model, KINDS[kind] + f" Never repeat any of these: {used}. "
                     'Reply as JSON: {"title": str, "idea": str}')
    data["kind"] = kind
    return data


def write_script(cfg, topic, model):
    ch = cfg["channel"]
    prompt = (
        f"Write a {ch['long_minutes']}-minute YouTube video script in language code '{ch['language']}' "
        f"about: {topic['title']} - {topic['idea']}. Type: {topic['kind']}.\n"
        "Rules: the first 10 seconds must be a strong hook. Use 35-45 short scenes of 1-3 sentences each. "
        "Facts must be accurate. For stories, use narrator plus character lines, tagging each scene with "
        "speaker = narrator, male or female. For other types, speaker is always narrator.\n"
        "Each scene needs an image_prompt in ENGLISH: a cinematic still, no text in the image, "
        "no real or famous people, no logos. Also write visual_bible: ONE English sentence describing the "
        "consistent look of the whole video (colour palette, and the exact look of recurring characters).\n"
        f"Also give shorts: {ch['shorts_per_topic']} lists of consecutive scene numbers (starting at 0), "
        "each list about 5-8 scenes that make a standalone 30-45 second Short with its own hook.\n"
        'Reply as JSON: {"title": str, "description": str, "tags": [str], "visual_bible": str, '
        '"scenes": [{"speaker": str, "text": str, "image_prompt": str}], "shorts": [[int]]}'
    )
    s = _ask_json(model, prompt)
    n = len(s["scenes"])
    if n < 5:
        raise ValueError("script too short")
    for sc in s["scenes"]:
        if sc.get("speaker") not in cfg["voices"]:
            sc["speaker"] = "narrator"
    shorts = []
    for grp in s.get("shorts", []):
        g = [i for i in grp if isinstance(i, int) and 0 <= i < n]
        if len(g) >= 3:
            shorts.append(g)
    if not shorts:
        per = ch["shorts_per_topic"]
        step = max(1, n // per)
        shorts = [list(range(k * step, min(k * step + 6, n))) for k in range(per)]
    s["shorts"] = shorts[: ch["shorts_per_topic"]]
    return s

