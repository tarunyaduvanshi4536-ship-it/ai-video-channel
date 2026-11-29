import json, random, time


KINDS = {
    "whatif": "Suggest one fascinating physics or science what-if question "
              "(for example: what happens when a bullet moving at a given speed hits a wall).",
    "explainer": "Suggest one deep, interesting knowledge topic about a famous place, "
                 "invention or historical event (for example: the Taj Mahal).",
    "story": "Invent one ORIGINAL anime episode premise with a strong hook, "
             "two or three named recurring characters, emotional stakes and a satisfying ending.",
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

    def __init__(self, api_key, models, openrouter_key=None, openrouter_models=None, or_first=None):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.models = models
        self.or_key = openrouter_key
        self.or_models = openrouter_models or []
        self.or_first = set(or_first or [])          # tasks that try OpenRouter before Gemini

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

    def ask_json(self, prompt, task=None):
        last = None
        g = [("gemini", m) for m in self.models]
        o = [("openrouter", m) for m in self.or_models] if self.or_key else []
        tries = (o + g) if task in self.or_first else (g + o)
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


def _ask_json(model, prompt, task=None):
    return model.ask_json(prompt, task)


def pick_topic(cfg, state, model):
    mix = cfg["content_mix"]
    kind = random.choices(list(mix), weights=list(mix.values()))[0]
    used = "; ".join(state["used_topics"][-100:]) or "none yet"
    data = _ask_json(model, KINDS[kind] + f" Never repeat any of these: {used}. "
                     'Reply as JSON: {"title": str, "idea": str}', "topic")
    data["kind"] = kind
    return data


def _long_minutes(ch):
    lo, hi = int(ch.get("min_long_minutes", 10)), int(ch.get("max_long_minutes", 60))
    return max(lo, min(hi, int(ch.get("long_minutes", lo))))


def _spread_shorts(n, k, size):
    """Evenly spread parts of the video (first one starts at the hook)."""
    if n < size:
        return []
    step = max(size, (n - size) // max(1, k - 1))
    out, used = [], set()
    for j in range(k):
        s = min(j * step, n - size)
        g = list(range(s, s + size))
        if not used & set(g):
            out.append(g)
            used |= set(g)
    return out


def _pick_shorts(model, scenes, ch):
    n, k, size = len(scenes), int(ch["shorts_per_topic"]), int(ch.get("short_scenes", 3))
    fallback = _spread_shorts(n, k, size)
    picked, used = [], set()
    try:
        listing = "\\n".join(f"{i}: {' '.join(sc['text'].split()[:12])}" for i, sc in enumerate(scenes))
        data = _ask_json(model, (
            f"Pick {k} different parts of this video that work as standalone YouTube Shorts. Each part is "
            f"{size} consecutive scene numbers, parts must not overlap, and the first scene of each part must work "
            f"as a hook. Scenes:\\n{listing}\\nReply as JSON: " + '{"shorts": [[int]]}', "shorts"))
        for grp in data.get("shorts", []):
            g = sorted({i for i in grp if isinstance(i, int) and 0 <= i < n})
            if len(g) == size and g == list(range(g[0], g[0] + size)) and not used & set(g):
                picked.append(g)
                used |= set(g)
    except Exception as e:                      # never fatal: spread the Shorts evenly instead
        print("[shorts] using even spread:", str(e)[:200], flush=True)
    for g in fallback:
        if len(picked) >= k:
            break
        if not used & set(g):
            picked.append(g)
            used |= set(g)
    return picked[:k]


def write_shorts_only(cfg, topic, model):
    """Only Shorts: k separate Shorts, each with its own hook and payoff, written one call per Short."""
    ch = cfg["channel"]
    lang = ch["language"]
    k, size = int(ch["shorts_per_topic"]), int(ch.get("short_scenes", 7))
    secs = int(ch.get("short_scene_seconds", 7))
    words = max(10, round(secs * 2.2))
    story = topic["kind"] == "story"
    speaker_rule = ("Tag each scene with speaker = narrator, male or female." if story
                    else "speaker is always narrator.")
    about = f"{topic['title']} - {topic['idea']}. Type: {topic['kind']}."
    plan = _ask_json(model, (
        f"Plan {k} different YouTube Shorts in language code '{lang}' about: {about}\n"
        "Each Short is about 50 seconds, works on its own, covers a different angle, and has a hook and a payoff. "
        "Facts must be accurate. Also write visual_bible: a concise English description of the fixed 3D anime art direction. Write character_bible: fixed identity descriptions for every recurring character, especially face shape, eye shape/color, hair, age range and signature features. Keep identities unchanged across scenes.\n"
        'Reply as JSON: {"title": str, "description": str, "tags": [str], "visual_bible": str, '
        '"character_bible": str, "shorts": [{"title": str, "summary": str}]}'), "script")
    items = (plan.get("shorts") or [])[:k]
    if not items:
        raise ValueError("no shorts in the plan")
    scenes, groups, titles = [], [], []
    for j, it in enumerate(items):
        part = _ask_json(model, (
            f"Write Short {j + 1} of {len(items)} in language code '{lang}' about: {about}\n"
            f"This Short: '{it['title']}': {it['summary']}\n"
            f"Write exactly {size} scenes, each about {words} words (one or two short sentences). "
            "Scene 1 must be a hook that grabs attention in 3 seconds. The last scene is the payoff plus a very short "
            f"line asking viewers to follow. Facts must be accurate. {speaker_rule}\n"
            "Each scene needs an image_prompt in ENGLISH that shows EXACTLY what that scene's text is about, "
            "as a STANDING (vertical) picture. Rules: 15-30 words, start with the main subject, concrete place/object/action, "
            "no abstract words, no text in the image, no real or famous people, no logos. "
            "Keep recurring characters visually identical in every scene: same face, eye shape/color, hairstyle, skin tone and age. Change only pose, expression, clothing when story requires it, and environment. Use cinematic 3D anime film framing, clear physical action and natural body movement. Keep recurring characters visually identical in every scene: same face, eye shape/color, hairstyle, skin tone and age. Change only pose, expression, clothing when the story requires it, and environment. Show clear physical actions and dynamic poses. Every image_prompt must make sense on its own.\n"
            'Reply as JSON: {"scenes": [{"speaker": str, "text": str, "image_prompt": str}]}'), "script")
        got = (part.get("scenes") or [])[:size]
        if len(got) < 3:
            raise ValueError(f"Short {j + 1} came back with {len(got)} scenes")
        groups.append(list(range(len(scenes), len(scenes) + len(got))))
        scenes += got
        titles.append(it["title"])
        print(f"[script] Short {j + 1}/{len(items)}: {len(got)} scenes", flush=True)
        time.sleep(4)
    for sc in scenes:
        if sc.get("speaker") not in cfg["voices"]:
            sc["speaker"] = "narrator"
    return {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
            "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""), "character_bible": plan.get("character_bible", ""),
            "scenes": scenes, "shorts": groups, "short_titles": titles}


def write_script(cfg, topic, model):
    """Long scripts are written section by section (one model call can not write 60 minutes)."""
    ch = cfg["channel"]
    if ch.get("mode") == "shorts_only":
        return write_shorts_only(cfg, topic, model)
    lang, minutes = ch["language"], _long_minutes(ch)
    secs = int(ch.get("scene_seconds", 16))
    total = max(8, round(minutes * 60 / secs))
    per_call = 12
    n_sec = max(1, round(total / per_call))
    words = max(25, round(secs * 2.2))                       # about 130 spoken words per minute
    story = topic["kind"] == "story"
    speaker_rule = ("For stories use narrator plus character lines, tagging each scene with speaker = narrator, "
                    "male or female." if story else "speaker is always narrator.")
    about = f"{topic['title']} - {topic['idea']}. Type: {topic['kind']}."

    plan = _ask_json(model, (
        f"Plan a {minutes}-minute YouTube video in language code '{lang}' about: {about}\\n"
        f"Split it into exactly {n_sec} sections that build on each other: a strong hook first, a steady build, "
        "and a clear ending. Facts must be accurate. "
        "Also write visual_bible: ONE short English phrase (max 15 words) for the shared look "
        "(colour palette, recurring characters).\\n"
        'Reply as JSON: {"title": str, "description": str, "tags": [str], "visual_bible": str, '
        '"character_bible": str, "sections": [{"title": str, "summary": str}]}', "script"))
    sections = plan.get("sections") or []
    if not sections:
        raise ValueError("no sections in the plan")
    sections = sections[:n_sec]
    k = len(sections)
    counts = [total // k + (1 if j < total % k else 0) for j in range(k)]
    outline = "\\n".join(f"{j + 1}. {s['title']}: {s['summary']}" for j, s in enumerate(sections))

    scenes = []
    for j, (sec, cnt) in enumerate(zip(sections, counts)):
        tail = " | ".join(sc["text"] for sc in scenes[-2:]) or "(this is the start of the video)"
        extra = ""
        if j == 0:
            extra = "The very first scene must be a strong 10-second hook. "
        if j == k - 1:
            extra += "This is the last section: end with a clear conclusion and one short line asking viewers to subscribe. "
        part = _ask_json(model, (
            f"You are writing section {j + 1} of {k} of a {minutes}-minute video in language code '{lang}' about: {about}\\n"
            f"Video outline:\\n{outline}\\n"
            f"Write ONLY section {j + 1} ('{sec['title']}': {sec['summary']}) as exactly {cnt} scenes. "
            f"Each scene is about {words} words (1-3 sentences). {extra}"
            f"The story so far ends with: {tail}\\n"
            f"Facts must be accurate. {speaker_rule}\\n"
            "Each scene needs an image_prompt in ENGLISH that shows EXACTLY what that scene's text is about. "
            "Rules for image_prompt: 15-30 words, start with the main subject, name the concrete place/object/action, "
            "no abstract words, no text in the image, no real or famous people, no logos. "
            "Keep recurring characters visually identical in every scene: same face, eye shape/color, hairstyle, skin tone and age. Change only pose, expression, clothing when the story requires it, and environment. Show clear physical actions and dynamic poses. Every image_prompt must make sense on its own.\\n"
            'Reply as JSON: {"scenes": [{"speaker": str, "text": str, "image_prompt": str}]}', "script"))
        got = part.get("scenes") or []
        if len(got) < 3:
            raise ValueError(f"section {j + 1} came back with {len(got)} scenes")
        scenes += got
        print(f"[script] section {j + 1}/{k}: {len(got)} scenes (total {len(scenes)})", flush=True)
        time.sleep(4)                                        # be gentle with free-tier rate limits

    for sc in scenes:
        if sc.get("speaker") not in cfg["voices"]:
            sc["speaker"] = "narrator"
    s = {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
         "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""), "character_bible": plan.get("character_bible", ""), "scenes": scenes}
    s["shorts"] = _pick_shorts(model, scenes, ch)
    return s
