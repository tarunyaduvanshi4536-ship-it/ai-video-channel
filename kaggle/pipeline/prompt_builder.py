"""
Prompt Builder — Converts script scenes into SDXL image prompts
Applies the visual style consistently across all scenes.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Any


CONFIG_PATH = Path(__file__).parent.parent / "config" / "style_prompt.yaml"


def load_style_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def build_prompts(scripts: List[Dict[str, Any]]) -> Dict[int, List[str]]:
    """
    Build image prompts for each video's scenes.
    Returns: {video_index: [prompt1, prompt2, ...]}
    """
    style_config = load_style_config()
    style_prompt = style_config["style_prompt"]
    negative_prompt = style_config["negative_prompt"]
    characters = style_config.get("characters", {})
    environments = style_config.get("environments", {})

    all_prompts = {}

    for video_idx, script_data in enumerate(scripts):
        scenes = script_data.get("scenes", [])
        video_type = script_data["type"]
        topic = script_data["topic"]

        prompts = []

        for scene_idx, scene in enumerate(scenes):
            scene_desc = scene["description"]

            # Determine character and environment from scene description
            char_prompt = pick_character(scene_desc, characters)
            env_prompt = pick_environment(scene_desc, environments, video_type)

            # Build full prompt
            full_prompt = f"{scene_desc}, {char_prompt}, {env_prompt}, {style_prompt}"

            # Ensure vertical for shorts, horizontal for long
            if video_type == "short":
                full_prompt += ", vertical 9:16 composition"
            else:
                full_prompt += ", horizontal 16:9 composition"

            prompts.append(full_prompt.strip())

        # If no scenes parsed, generate default prompts based on topic
        if not prompts:
            prompts = generate_default_prompts(topic, video_type, style_prompt)

        all_prompts[video_idx] = prompts

    return all_prompts


def pick_character(scene_desc: str, characters: Dict) -> str:
    """Pick appropriate character based on scene content."""
    desc_lower = scene_desc.lower()

    if any(word in desc_lower for word in ["rival", "smug", "competitor", "enemy", "opponent"]):
        char = characters.get("rival", {})
        return char.get("description", "2D flat white oval-head stick-limb cartoon character")
    elif any(word in desc_lower for word in ["protagonist", "hero", "main character", "curious", "explorer"]):
        char = characters.get("protagonist", {})
        return char.get("description", "2D flat white oval-head stick-limb cartoon character")
    else:
        # Default to protagonist
        char = characters.get("protagonist", {})
        return char.get("description", "2D flat white oval-head stick-limb cartoon character")


def pick_environment(scene_desc: str, environments: Dict, video_type: str) -> str:
    """Pick appropriate environment based on scene content."""
    desc_lower = scene_desc.lower()

    # Check for night/space/dark keywords
    if any(word in desc_lower for word in ["night", "dark", "space", "star", "moon", "glow", "neon", "universe", "cosmos", "black hole"]):
        env = environments.get("night_park", {})
        return env.get("description", "deep navy sky with glowing lights")
    else:
        env = environments.get("day_park", {})
        return env.get("description", "bright green rolling hills, blue sky, amusement park")


def generate_default_prompts(topic: str, video_type: str, style_prompt: str) -> List[str]:
    """Generate sensible default prompts when no scenes parsed."""
    num_scenes = 8 if video_type == "short" else 15

    # Topic-specific scene ideas
    topic_lower = topic.lower()

    if "quantum" in topic_lower or "particle" in topic_lower:
        base_scenes = [
            "curious stickman observing a glowing particle splitting in two",
            "particle vibrating between two positions with question marks",
            "Schrödinger cat half in half out of box waving",
            "wave function collapsing into definite state",
            "double slit experiment with interference pattern",
            "entanglement: two particles linked across distance",
            "quantum computer with glowing qubits",
            "stickman mind blown by quantum weirdness"
        ]
    elif "black hole" in topic_lower:
        base_scenes = [
            "stickman floating near event horizon looking curious",
            "light bending around black hole gravitational lensing",
            "spaghettification cartoon - stickman stretching",
            "Hawking radiation particles escaping",
            "black hole merging with another, gravitational waves",
            "accretion disk glowing orange and red",
            "information paradox visualization",
            "stickman safe at distance giving thumbs up"
        ]
    elif "llm" in topic_lower or "transformer" in topic_lower or "ai" in topic_lower:
        base_scenes = [
            "stickman looking at giant neural network diagram",
            "attention mechanism: colorful lines connecting words",
            "training: massive books feeding into model",
            "transformer layers stacking like building blocks",
            "RLHF: human giving thumbs up/down to outputs",
            "emergent abilities appearing at scale",
            "stickman chatting with AI hologram",
            "future AGI concept art"
        ]
    elif "history" in topic_lower or "alexandria" in topic_lower or "rome" in topic_lower:
        base_scenes = [
            "ancient library scrolls burning, stickman horrified",
            "printing press printing first books",
            "Silk Road caravan crossing desert",
            "Roman aqueduct carrying water",
            "Viking longship navigating by stars",
            "coffee house intellectuals debating",
            "Tesla and Edison lightning battle",
            "stickman holding recovered ancient knowledge"
        ]
    else:
        # Generic science scenes
        base_scenes = [
            f"stickman exploring {topic} in amusement park lab",
            "colorful scientific diagram floating in air",
            "experiment with glowing results",
            "stickman amazed by discovery",
            "animated explanation visual",
            "microscopic world revealed",
            "stickman teaching other stickmen",
            "celebration of knowledge"
        ]

    # Extend or truncate to match num_scenes
    prompts = []
    for i in range(num_scenes):
        scene = base_scenes[i % len(base_scenes)]
        if video_type == "short":
            prompt = f"{scene}, {style_prompt}, vertical 9:16 composition"
        else:
            prompt = f"{scene}, {style_prompt}, horizontal 16:9 composition"
        prompts.append(prompt)

    return prompts


def get_negative_prompt() -> str:
    """Get the negative prompt for image generation."""
    style_config = load_style_config()
    return style_config.get("negative_prompt", "")


if __name__ == "__main__":
    # Test
    test_scripts = [
        {
            "topic": "Why black holes don't actually suck",
            "type": "short",
            "scenes": [
                {"description": "protagonist floating near event horizon looking curious"},
                {"description": "light bending around black hole gravitational lensing"},
                {"description": "stickman giving thumbs up from safe distance"}
            ]
        }
    ]
    prompts = build_prompts(test_scripts)
    for idx, p in prompts.items():
        print(f"Video {idx}: {len(p)} prompts")
        for j, prompt in enumerate(p):
            print(f"  Scene {j+1}: {prompt[:120]}...")