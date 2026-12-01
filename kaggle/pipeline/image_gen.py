"""
Image Generation — Calls FreeLLMAPI for SDXL image generation
Generates images for all scenes in parallel batches.
"""

import os
import base64
import requests
from pathlib import Path
from typing import Dict, List, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import time


FREE_LLM_API_URL = os.environ.get("FREE_LLM_API_URL", "http://localhost:8000")
FREE_LLM_API_KEY = os.environ.get("FREE_LLM_API_KEY", "")

OUTPUT_DIR = Path("/kaggle/working/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def call_freellm_image(prompt: str, negative_prompt: str, model: str = "sdxl",
                       width: int = 1080, height: int = 1920, steps: int = 25) -> bytes:
    """Call FreeLLMAPI for image generation."""
    headers = {
        "Authorization": f"Bearer {FREE_LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": 7,
        "sampler": "euler_a"
    }

    response = requests.post(
        f"{FREE_LLM_API_URL}/v1/images/generations",
        headers=headers,
        json=payload,
        timeout=180
    )
    response.raise_for_status()

    # FreeLLMAPI returns base64 or URL
    data = response.json()
    if "data" in data and len(data["data"]) > 0:
        img_data = data["data"][0]
        if "b64_json" in img_data:
            return base64.b64decode(img_data["b64_json"])
        elif "url" in img_data:
            # Download from URL
            img_resp = requests.get(img_data["url"], timeout=60)
            img_resp.raise_for_status()
            return img_resp.content

    raise ValueError("No image data in response")


def generate_images(prompts: Dict[int, List[str]], negative_prompt: str = None) -> Dict[int, List[str]]:
    """
    Generate images for all videos' scenes.
    Returns: {video_index: [image_path1, image_path2, ...]}
    """
    if negative_prompt is None:
        # Load from config
        import yaml
        config_path = Path(__file__).parent.parent / "config" / "style_prompt.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        negative_prompt = config.get("negative_prompt", "")

    all_images = {}

    for video_idx, video_prompts in prompts.items():
        print(f"Generating {len(video_prompts)} images for video {video_idx}...")
        video_dir = OUTPUT_DIR / f"video_{video_idx}"
        video_dir.mkdir(parents=True, exist_ok=True)

        image_paths = []

        # Generate in batches of 3 to avoid rate limits
        batch_size = 3
        for i in range(0, len(video_prompts), batch_size):
            batch = video_prompts[i:i+batch_size]

            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = {}
                for j, prompt in enumerate(batch):
                    scene_num = i + j
                    # Determine resolution based on video type (we'll pass it via prompt)
                    is_vertical = "9:16" in prompt or "vertical" in prompt
                    w, h = (1080, 1920) if is_vertical else (1920, 1080)

                    future = executor.submit(
                        call_freellm_image, prompt, negative_prompt, "sdxl", w, h
                    )
                    futures[future] = scene_num

                for future in as_completed(futures):
                    scene_num = futures[future]
                    try:
                        img_bytes = future.result()
                        img_path = video_dir / f"scene_{scene_num:03d}.png"
                        img_path.write_bytes(img_bytes)
                        image_paths.append(str(img_path))
                        print(f"  ✓ Scene {scene_num} saved")
                    except Exception as e:
                        print(f"  ✗ Scene {scene_num} failed: {e}")
                        # Create placeholder
                        placeholder = create_placeholder(w, h, f"Scene {scene_num}")
                        img_path = video_dir / f"scene_{scene_num:03d}.png"
                        img_path.write_bytes(placeholder)
                        image_paths.append(str(img_path))

            # Small delay between batches
            if i + batch_size < len(video_prompts):
                time.sleep(2)

        all_images[video_idx] = image_paths

    return all_images


def create_placeholder(width: int, height: int, text: str) -> bytes:
    """Create a simple placeholder image."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new('RGB', (width, height), color=(30, 30, 50))
    draw = ImageDraw.Draw(img)

    # Try to use a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
    except:
        font = ImageFont.load_default()

    # Draw text centered
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (width - text_w) // 2
    y = (height - text_h) // 2

    draw.text((x, y), text, fill=(200, 200, 255), font=font)

    # Add style indicator
    style_text = "STICKMAN 3D PARK STYLE"
    bbox2 = draw.textbbox((0, 0), style_text, font=font)
    tw2 = bbox2[2] - bbox2[0]
    draw.text(((width - tw2) // 2, y + text_h + 20), style_text, fill=(100, 255, 100), font=font)

    from io import BytesIO
    buf = BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


if __name__ == "__main__":
    # Test
    test_prompts = {
        0: [
            "stickman floating near black hole, stylized 3D amusement park, vertical 9:16",
            "light bending around black hole, stylized 3D amusement park, vertical 9:16"
        ]
    }
    results = generate_images(test_prompts)
    print(results)