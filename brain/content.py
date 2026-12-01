
import json, random, time

# Global flag: set True when all LLM providers are quota-exhausted
_QUOTA_EXHAUSTED = False


def _set_quota_exhausted():
    global _QUOTA_EXHAUSTED
    _QUOTA_EXHAUSTED = True
    print("[llm] QUOTA EXHAUSTED - switching to pure fallback mode", flush=True)


def _is_quota_exhausted():
    return _QUOTA_EXHAUSTED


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

    def __init__(self, api_key, models, openrouter_key=None, openrouter_models=None, or_first=None):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.models = models
        self.or_key = openrouter_key
        self.or_models = openrouter_models or []
        self.or_first = set(or_first or [])          # tasks that try OpenRouter before Gemini
        self.model_down_until = {}                   # model name -> time until which it is skipped after 503s
        self.gemini_down_until = 0.0                 # while now < this, Gemini is treated as busy -> OpenRouter first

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
        gemini_quota_exhausted = False
        now = time.time()
        live = [m for m in self.models if self.model_down_until.get(m, 0) <= now]
        g = [("gemini", m) for m in (live or self.models)]
        o = [("openrouter", m) for m in self.or_models] if self.or_key else []
        gemini_busy = time.time() < self.gemini_down_until
        if gemini_busy:
            print("[llm] Gemini marked busy (recent 503s) - OpenRouter first", flush=True)
        tries = (o + g) if (task in self.or_first or gemini_busy) else (g + o)
        gemini_503_models = 0
        for kind, name in tries:
            if kind == "gemini" and gemini_quota_exhausted:
                continue   # skip other Gemini models but still fall through to OpenRouter
            fn = self._gemini if kind == "gemini" else self._openrouter
            # 503 = capacity problem on Google's side, hammering it for minutes does not help:
            # 2 quick tries per Gemini model, then move on to the next model / OpenRouter.
            max_attempts = 2 if kind == "gemini" else 3
            hit_503 = False
            for attempt in range(max_attempts):
                try:
                    return fn(name, prompt)
                except Exception as e:  # 404 gone, 429 quota, 503 busy, bad JSON, etc.
                    last = e
                    print(f"[llm] {name} try {attempt + 1} failed: {e}", flush=True)
                    msg = str(e)
                    last_try = attempt == max_attempts - 1
                    if "404" in msg:
                        break  # model gone: retrying is pointless, try the next one
                    if "RESOURCE_EXHAUSTED" in msg and kind == "gemini":
                        gemini_quota_exhausted = True
                        break
                    if "429" in msg and kind == "openrouter":
                        if not last_try:
                            wait = 30 * (attempt + 1)
                            print(f"[llm] OpenRouter rate limited, waiting {wait}s...", flush=True)
                            time.sleep(wait)
                            continue
                        break
                    if "503" in msg or "UNAVAILABLE" in msg:
                        hit_503 = True
                    if not last_try:   # never sleep after the final attempt
                        time.sleep(5 * (attempt + 1) + random.random() * 3 if hit_503 else 15 * (attempt + 1))
            if hit_503 and kind == "gemini":
                self.model_down_until[name] = time.time() + 300   # skip this model for 5 min
                gemini_503_models += 1
                if gemini_503_models >= len(g):
                    # every Gemini model returned 503 -> try OpenRouter first for the next 10 minutes
                    self.gemini_down_until = time.time() + 600
                    print("[llm] all Gemini models busy - cooling down Gemini for 10 min", flush=True)
            if gemini_quota_exhausted and kind == "gemini":
                print("[llm] Gemini quota exhausted, skipping remaining Gemini models", flush=True)
        if gemini_quota_exhausted:
            _set_quota_exhausted()
        raise last


def _clean_scenes(raw, title="topic"):
    """LLMs sometimes return scenes missing fields (or non-dicts). Repair so downstream never KeyErrors."""
    out = []
    for n, sc in enumerate(raw or []):
        if not isinstance(sc, dict):
            continue
        text = str(sc.get("text") or "").strip()
        if not text:
            continue                      # nothing to narrate -> drop the scene
        ip = str(sc.get("image_prompt") or "").strip()
        if not ip:
            ip = f"3D Pixar-style render of {title}: {text[:90]}, vibrant colors, soft lighting"
            print(f"[warn] scene {n+1} had no image_prompt - built one from its text", flush=True)
        sc["text"], sc["image_prompt"] = text, ip
        sc.setdefault("speaker", "narrator")
        out.append(sc)
    return out


def _ask_json(model, prompt, task=None):
    # If quota exhausted, try direct OpenRouter call first (bypasses the normal order)
    # Only use pure fallback if OpenRouter also fails
    if _is_quota_exhausted():
        print(f"[llm] Gemini quota exhausted - trying OpenRouter directly for task={task}", flush=True)
        if model.or_key and model.or_models:
            try:
                return model._openrouter(model.or_models[0], prompt)
            except Exception as e:
                print(f"[llm] OpenRouter also failed: {e}", flush=True)
                # Fall through to pure fallback
        print(f"[llm] Using pure fallback for task={task}", flush=True)
        if task == "topic":
            return {"title": "Fallback Topic", "idea": "A fascinating science question", "kind": "whatif"}
        elif task == "script":
            return {"title": "Fallback Short", "description": "Auto-generated", "tags": [], "visual_bible": "3D Pixar style", "shorts": [{"title": "Fallback Short", "summary": "A short science fact"}]}
        elif task == "shorts":
            return {"shorts": [[0, 1, 2]]}
        elif task == "section":
            return {"scenes": []}  # Will trigger fallback in caller
        raise RuntimeError("Quota exhausted and no fallback for task")

    try:
        return model.ask_json(prompt, task)
    except Exception as e:
        print(f"[llm] All providers failed for task={task}: {e}", flush=True)
        # Return a safe fallback structure based on task type
        if task == "topic":
            return {"title": "Fallback Topic", "idea": "A fascinating science question", "kind": "whatif"}
        elif task == "script":
            return {"title": "Fallback Short", "description": "Auto-generated", "tags": [], "visual_bible": "3D Pixar style", "shorts": [{"title": "Fallback Short", "summary": "A short science fact"}]}
        elif task == "shorts":
            return {"shorts": [[0, 1, 2]]}
        elif task == "section":
            return {"scenes": []}  # Will trigger fallback in caller
        raise


def pick_topic(cfg, state, model):
    mix = cfg["content_mix"]
    kind = random.choices(list(mix), weights=list(mix.values()))[0]
    used = "; ".join(state["used_topics"][-100:]) or "none yet"
    data = _ask_json(model, KINDS[kind] + f" Never repeat any of these: {used}. "
                     'Reply as JSON: {"title": str, "idea": str}', "topic")
    # Defensive: ensure data has required fields
    if not isinstance(data, dict) or "title" not in data or "idea" not in data:
        data = {"title": "Fallback Topic", "idea": "A fascinating science question"}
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
        # Defensive: handle malformed response
        shorts_list = data.get("shorts") if isinstance(data, dict) else []
        if not isinstance(shorts_list, list):
            shorts_list = []
        for grp in shorts_list:
            if isinstance(grp, list):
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
    # ~12-15 words per scene for ~50s Shorts with good pacing
    words = max(8, round(secs * 2.0))
    story = topic["kind"] == "story"
    speaker_rule = ("Tag each scene with speaker = narrator, male or female." if story
                    else "speaker is always narrator.")
    about = f"{topic['title']} - {topic['idea']}. Type: {topic['kind']}."
    plan = _ask_json(model, (
        f"Plan {k} YouTube Shorts in language code '{lang}' about: {about}\n"
        "Each Short is ~50 seconds with exactly {size} scenes. "
        "CRITICAL: Scene 1 must grab attention in FIRST 3 seconds with a strong hook "
        "(question, surprising fact, or urgent question). The last scene must have a payoff "
        "and a very short follow call-to-action. Facts must be accurate. "
        "Also write visual_bible: ONE short English phrase (max 10 words) for the shared look across all Shorts.\n"
        'Reply as JSON: {"title": str, "description": str, "tags": [str], "visual_bible": str, '
        '"shorts": [{"title": str, "summary": str}]}').replace("{size}", str(size)).replace("{words}", str(words)), "script")
    # Defensive: ensure plan["shorts"] is a list of dicts, not a list of lists
    raw_items = plan.get("shorts") or []
    items = []
    for idx, it in enumerate(raw_items[:k]):
        if isinstance(it, dict) and "title" in it:
            items.append(it)
        elif isinstance(it, list):
            # Fallback: malformed list - wrap as dict
            items.append({"title": f"Short {idx+1}", "summary": str(it)})
    if not items:
        raise ValueError("no valid shorts in the plan")

    # If quota exhausted, skip per-Short LLM calls and generate all fallbacks
    if _is_quota_exhausted():
        print("[script] Quota exhausted - generating all Shorts with fallbacks", flush=True)
        scenes, groups, titles = [], [], []
        for j in range(len(items)):
            # Generate fallback scenes for this Short
            fallback_scenes = []
            for s in range(size):
                fallback_scenes.append({
                    "speaker": "narrator",
                    "text": f"Scene {s+1} about {items[j].get('title', 'topic')}.",
                    "image_prompt": f"3D Pixar-style render of {items[j].get('title', 'topic')}, scene {s+1}, vibrant colors"
                })
            groups.append(list(range(len(scenes), len(scenes) + size)))
            scenes += fallback_scenes
            titles.append(items[j].get("title", f"Short {j+1}"))
            print(f"[script] Short {j + 1}/{len(items)}: {size} fallback scenes", flush=True)
        for sc in scenes:
            if sc.get("speaker") not in cfg["voices"]:
                sc["speaker"] = "narrator"
        return {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
                "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""),
                "scenes": scenes, "shorts": groups, "short_titles": titles}

    scenes, groups, titles = [], [], []
    for j, it in enumerate(items):
        part = _ask_json(model, (
            f"Write Short {j + 1} of {len(items)} in language code '{lang}' about: {about}\n"
            f"This Short: '{it['title']}': {it['summary']}\n"
            f"Write exactly {size} scenes. Each scene: ~{words} words (one short sentence, max 2). "
            "Scene 1: Hook in first 3 seconds — make viewer want to keep watching. "
            "Scenes 2-{size-1}: Build with engaging content, vivid description, or mini-conflict. "
            "Scene {size}: Payoff + brief follow call-to-action (like, follow, comment). "
            "Facts must be accurate. {speaker_rule}\n"
            "Each scene needs an image_prompt in ENGLISH for an 3D ANIMATED vertical picture. Rules: "
            "12-20 words, start with main subject, 3D Pixar-style animation render, smooth rounded characters, expressive faces, vibrant colors, soft lighting. "
            "Describe concrete character pose/action with specific animation details (expressions, motion lines, effects). "
            "No abstract words, no text in image, no real/famous people, no logos. "
            "Include ONE dynamic animation element per scene (character motion, camera pan, visual effects, pose change). "
            "Every prompt must be VISUALLY UNIQUE — different character, angle, or action per scene.\n"
            'Reply as JSON: {"scenes": [{"speaker": str, "text": str, "image_prompt": str}]}'), "script")
        # Defensive: handle malformed response
        raw_scenes = part.get("scenes")
        if isinstance(raw_scenes, list):
            got = _clean_scenes(raw_scenes[:size], it.get('title', 'topic'))
        else:
            print(f"[warn] Short {j+1}: malformed scenes response, using fallback", flush=True)
            got = []
        if len(got) < 3:
            # Generate minimal fallback scenes
            print(f"[warn] Short {j+1}: only {len(got)} scenes, generating fallback", flush=True)
            fallback_scenes = []
            for s in range(size):
                fallback_scenes.append({
                    "speaker": "narrator",
                    "text": f"Scene {s+1} about {it.get('title', 'topic')}.",
                    "image_prompt": f"3D Pixar-style render of {it.get('title', 'topic')}, scene {s+1}, vibrant colors"
                })
            got = fallback_scenes
        groups.append(list(range(len(scenes), len(scenes) + len(got))))
        scenes += got
        titles.append(it["title"])
        print(f"[script] Short {j + 1}/{len(items)}: {len(got)} scenes", flush=True)
        time.sleep(4)
    for sc in scenes:
        if sc.get("speaker") not in cfg["voices"]:
            sc["speaker"] = "narrator"
    return {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
            "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""),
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
        '"sections": [{"title": str, "summary": str}]}', "script"))
    # Defensive: ensure plan["sections"] is a list of dicts
    raw_sections = plan.get("sections") or []
    sections = []
    for idx, sec in enumerate(raw_sections[:n_sec]):
        if isinstance(sec, dict) and "title" in sec:
            sections.append(sec)
        elif isinstance(sec, list):
            sections.append({"title": f"Section {idx+1}", "summary": str(sec)})
    if not sections:
        raise ValueError("no valid sections in the plan")
    sections = sections[:n_sec]
    k = len(sections)
    counts = [total // k + (1 if j < total % k else 0) for j in range(k)]
    outline = "\\n".join(f"{j + 1}. {s['title']}: {s['summary']}" for j, s in enumerate(sections))

    # If quota exhausted, skip all per-section LLM calls
    if _is_quota_exhausted():
        print("[script] Quota exhausted - generating all sections with fallbacks", flush=True)
        scenes = []
        for j, (sec, cnt) in enumerate(zip(sections, counts)):
            fallback_scenes = []
            for s in range(cnt):
                fallback_scenes.append({
                    "speaker": "narrator",
                    "text": f"Scene {s+1} of {sec.get('title', 'section')}.",
                    "image_prompt": f"3D Pixar-style render of {sec.get('title', 'topic')}, scene {s+1}, vibrant colors"
                })
            scenes += fallback_scenes
            print(f"[script] section {j + 1}/{k}: {cnt} fallback scenes", flush=True)
        for sc in scenes:
            if sc.get("speaker") not in cfg["voices"]:
                sc["speaker"] = "narrator"
        s = {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
             "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""), "scenes": scenes}
        s["shorts"] = _pick_shorts(model, scenes, ch)
        return s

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
            "Each scene needs an image_prompt in ENGLISH for an 3D ANIMATED picture. Rules: "
            "12-20 words, start with main subject, 3D Pixar-style animation render, smooth rounded characters, expressive faces, vibrant colors, soft lighting. "
            "Describe concrete character pose/action with specific animation details (expressions, motion lines, effects). "
            "No abstract words, no text in image, no real/famous people, no logos. "
            "Include ONE dynamic animation element per scene (character motion, camera pan, visual effects, pose change). "
            "Every prompt must be VISUALLY UNIQUE — different character, angle, or action per scene.\\n"
            'Reply as JSON: {"scenes": [{"speaker": str, "text": str, "image_prompt": str}]}', "script"))
        # Defensive: handle malformed response
        raw_scenes = part.get("scenes")
        if isinstance(raw_scenes, list):
            got = _clean_scenes(raw_scenes[:cnt], sec.get('title', 'topic'))
        else:
            print(f"[warn] Section {j+1}: malformed scenes response, using fallback", flush=True)
            got = []
        if len(got) < 3:
            print(f"[warn] Section {j+1}: only {len(got)} scenes, generating fallback", flush=True)
            fallback_scenes = []
            for s in range(cnt):
                fallback_scenes.append({
                    "speaker": "narrator",
                    "text": f"Scene {s+1} of {sec.get('title', 'section')}.",
                    "image_prompt": f"3D Pixar-style render of {sec.get('title', 'topic')}, scene {s+1}, vibrant colors"
                })
            got = fallback_scenes
        scenes += got
        print(f"[script] section {j + 1}/{k}: {len(got)} scenes (total {len(scenes)})", flush=True)
        time.sleep(4)                                        # be gentle with free-tier rate limits

    for sc in scenes:
        if sc.get("speaker") not in cfg["voices"]:
            sc["speaker"] = "narrator"
    s = {"title": plan.get("title") or topic["title"], "description": plan.get("description", ""),
         "tags": plan.get("tags", []), "visual_bible": plan.get("visual_bible", ""), "scenes": scenes}
    s["shorts"] = _pick_shorts(model, scenes, ch)
    return s
