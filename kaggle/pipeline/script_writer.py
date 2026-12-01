"""
Script Writer — Generates video scripts via FreeLLMAPI
Calls Gemini / OpenRouter through FreeLLMAPI for script generation.
"""

import os
import json
import requests
from typing import Dict, List, Any
from pathlib import Path

import yaml


FREE_LLM_API_URL = os.environ.get("FREE_LLM_API_URL", "http://localhost:8000")
FREE_LLM_API_KEY = os.environ.get("FREE_LLM_API_KEY", "")

CONFIG_PATH = Path(__file__).parent.parent / "config" / "style_prompt.yaml"


def load_style_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def call_freellm_api(prompt: str, model: str = "gemini-2.0-flash", max_tokens: int = 4000) -> str:
    """Call FreeLLMAPI for text generation."""
    headers = {
        "Authorization": f"Bearer {FREE_LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7
    }

    response = requests.post(
        f"{FREE_LLM_API_URL}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def build_script_prompt(topic: str, video_type: str, max_duration: int, style_config: Dict) -> str:
    """Build the prompt for script generation."""

    if video_type == "short":
        format_instructions = f"""
FORMAT: YouTube Short (vertical 9:16), ~{max_duration} seconds max.
STRUCTURE:
- Hook (0-3s): One shocking fact or question
- Body (3-{max_duration-5}s): 3-4 quick points, each 1-2 sentences
- CTA ({max_duration-5}-{max_duration}s): "Follow for more!"
PACING: Fast. ~150 words per minute. Short punchy sentences.
VISUAL CUES: Add [SCENE: description] tags for each visual beat.
CAPTIONS: Word-by-word, highlight key terms in **yellow**.
"""
    else:
        format_instructions = f"""
FORMAT: YouTube Long-form (horizontal 16:9), up to {max_duration//60} minutes.
STRUCTURE:
- Hook (0-30s): Story/question that promises value
- Chapters: 4-6 sections with clear transitions
- Deep-dive: Explain the *why* and *how*, not just *what*
- Conclusion: Summary + open question for comments
PACING: ~130 words per minute. Conversational but authoritative.
VISUAL CUES: Add [SCENE: description] tags for each major section.
CAPTIONS: Full sentences, highlight key terms in **yellow**.
"""

    style_desc = style_config.get("style_prompt", "")

    return f"""You are an expert science/tech/history communicator writing for YouTube.

TOPIC: "{topic}"
{format_instructions}

VISUAL STYLE (for your scene descriptions):
{style_desc}

WRITING RULES:
- Active voice, present tense where possible
- No jargon without explanation
- Use analogies and concrete examples
- Every claim must be accurate (you're an expert)
- Inject personality: curiosity, wonder, slight humor
- No markdown formatting in output
- Output ONLY the script with [SCENE:] tags

EXAMPLE SHORT SCRIPT:
"Hook: Did you know quantum particles can be in two places at once?
[SCENE: protagonist looking confused at a glowing particle splitting in two]
Body: It's called superposition. The particle doesn't choose until measured.
[SCENE: particle vibrating between two positions, question mark above head]
Body: Schrödinger's cat isn't a paradox — it's how reality works.
[SCENE: cartoon cat half-in-half-out of a box, waving]
CTA: Reality is weirder than fiction. Follow for more!
[SCENE: protagonist gives thumbs up, text 'FOLLOW' appears]"

Now write the script for: {topic}"""


def write_scripts(topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate scripts for all selected topics."""
    style_config = load_style_config()
    scripts = []

    for topic_info in topics:
        topic = topic_info["topic"]
        video_type = topic_info["type"]
        max_duration = topic_info["max_duration"]

        prompt = build_script_prompt(topic, video_type, max_duration, style_config)

        # Try Gemini first, fallback to OpenRouter
        try:
            script_text = call_freellm_api(prompt, model="gemini-2.0-flash")
        except Exception as e:
            print(f"Gemini failed, trying OpenRouter: {e}")
            script_text = call_freellm_api(prompt, model="openrouter/auto")

        # Parse scenes from script
        scenes = parse_scenes(script_text)

        scripts.append({
            "topic": topic,
            "type": video_type,
            "max_duration": max_duration,
            "style": topic_info["style"],
            "script": script_text,
            "scenes": scenes
        })

    return scripts


def parse_scenes(script: str) -> List[Dict[str, str]]:
    """Extract [SCENE: ...] tags from script."""
    import re
    scenes = []
    for match in re.finditer(r'\[SCENE:\s*([^\]]+)\]', script):
        scenes.append({"description": match.group(1).strip()})
    return scenes


if __name__ == "__main__":
    # Test with sample topics
    test_topics = [
        {"topic": "Why black holes don't actually suck", "type": "short", "max_duration": 60, "style": "vertical"},
        {"topic": "How LLMs actually work", "type": "short", "max_duration": 60, "style": "vertical"},
        {"topic": "The Library of Alexandria: what we lost", "type": "long", "max_duration": 900, "style": "horizontal"}
    ]
    results = write_scripts(test_topics)
    for r in results:
        print(f"\n=== {r['topic']} ({r['type']}) ===")
        print(r['script'][:500])
        print(f"Scenes: {len(r['scenes'])}")