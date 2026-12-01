"""
TTS Generation — Calls FreeLLMAPI for text-to-speech
Generates audio files for each video script.
"""

import os
import requests
from pathlib import Path
from typing import Dict, List, Any
import yaml


FREE_LLM_API_URL = os.environ.get("FREE_LLM_API_URL", "http://localhost:8000")
FREE_LLM_API_KEY = os.environ.get("FREE_LLM_API_KEY", "")

OUTPUT_DIR = Path("/kaggle/working/audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "voice.yaml"


def load_voice_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def call_freellm_tts(text: str, voice: str, speed: float, model: str = "kokoro") -> bytes:
    """Call FreeLLMAPI for TTS generation."""
    headers = {
        "Authorization": f"Bearer {FREE_LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "input": text,
        "voice": voice,
        "speed": speed,
        "response_format": "mp3"
    }

    response = requests.post(
        f"{FREE_LLM_API_URL}/v1/audio/speech",
        headers=headers,
        json=payload,
        timeout=120
    )
    response.raise_for_status()
    return response.content


def call_edge_tts(text: str, voice: str, speed: float) -> bytes:
    """Fallback: Use edge-tts directly (no API key needed)."""
    import subprocess
    import tempfile

    # edge-tts uses rate like "+20%" for 20% faster
    rate = f"+{int((speed - 1) * 100)}%"

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            "edge-tts",
            "--voice", voice,
            "--rate", rate,
            "--text", text,
            "--write-media", tmp_path
        ]
        result = subprocess.run(cmd, capture_output=True, timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"edge-tts failed: {result.stderr.decode()}")

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def clean_script_for_tts(script: str) -> str:
    """Remove [SCENE: ...] tags and other markup for clean TTS."""
    import re
    # Remove scene tags
    text = re.sub(r'\[SCENE:[^\]]+\]', '', script)
    # Remove any remaining brackets
    text = re.sub(r'\[.*?\]', '', text)
    # Clean up extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def generate_tts(scripts: List[Dict[str, Any]]) -> Dict[int, str]:
    """
    Generate TTS audio for each video script.
    Returns: {video_index: audio_file_path}
    """
    voice_config = load_voice_config()
    voice_settings = voice_config["voice"]
    overrides = voice_config.get("overrides", {})

    audio_files = {}

    for video_idx, script_data in enumerate(scripts):
        video_type = script_data["type"]
        script_text = script_data["script"]

        # Clean script for TTS
        clean_text = clean_script_for_tts(script_text)

        # Get voice settings for this video type
        type_override = overrides.get(video_type, {})
        voice_name = type_override.get("voice_name", voice_settings["voice_name"])
        speed = type_override.get("speed", voice_settings["speed"])

        print(f"Generating TTS for video {video_idx} ({video_type})...")
        print(f"  Voice: {voice_name}, Speed: {speed}x")
        print(f"  Text length: {len(clean_text)} chars")

        try:
            # Try FreeLLMAPI first (Kokoro)
            audio_bytes = call_freellm_tts(clean_text, voice_name, speed, model="kokoro")
        except Exception as e:
            print(f"  FreeLLMAPI TTS failed: {e}, trying edge-tts...")
            try:
                audio_bytes = call_edge_tts(clean_text, voice_name, speed)
            except Exception as e2:
                print(f"  edge-tts also failed: {e2}")
                raise

        # Save audio file
        audio_path = OUTPUT_DIR / f"video_{video_idx}.mp3"
        audio_path.write_bytes(audio_bytes)
        audio_files[video_idx] = str(audio_path)
        print(f"  ✓ Saved to {audio_path}")

    return audio_files


if __name__ == "__main__":
    # Test
    test_scripts = [
        {"topic": "Test", "type": "short", "script": "Hello world! This is a test. [SCENE: stickman waving]"},
        {"topic": "Test Long", "type": "long", "script": "Welcome to this long video. [SCENE: intro] Here we go deeper."}
    ]
    results = generate_tts(test_scripts)
    print(results)