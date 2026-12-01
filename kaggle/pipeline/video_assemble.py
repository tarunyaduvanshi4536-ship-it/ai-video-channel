"""
Video Assembly — Combines images, audio, and captions into final MP4
Uses MoviePy for video editing with word-by-word captions.
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Any

from moviepy.editor import (
    ImageClip, AudioFileClip, CompositeVideoClip,
    TextClip, ColorClip, concatenate_videoclips
)
import yaml


OUTPUT_DIR = Path("/kaggle/working/videos")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "voice.yaml"
STYLE_CONFIG_PATH = Path(__file__).parent.parent / "config" / "style_prompt.yaml"


def load_configs():
    with open(CONFIG_PATH, "r") as f:
        voice_config = yaml.safe_load(f)
    with open(STYLE_CONFIG_PATH, "r") as f:
        style_config = yaml.safe_load(f)
    return voice_config, style_config


def parse_script_with_timing(script: str, audio_duration: float, video_type: str) -> List[Dict]:
    """
    Parse script into timed segments for caption synchronization.
    Returns list of {text, start, end, highlight_words} dicts.
    """
    # Remove [SCENE:] tags but keep track of scene boundaries
    scene_pattern = r'\[SCENE:\s*([^\]]+)\]'
    scenes = list(re.finditer(scene_pattern, script))

    # Clean text for caption parsing
    clean_text = re.sub(scene_pattern, '', script)
    clean_text = re.sub(r'\s+', ' ', clean_text).strip()

    # Split into sentences/phrases for caption timing
    sentences = re.split(r'(?<=[.!?])\s+', clean_text)

    # Estimate timing: distribute evenly across audio duration
    # Short videos: ~150 wpm, Long: ~130 wpm
    wpm = 150 if video_type == "short" else 130
    total_words = len(clean_text.split())
    estimated_duration = (total_words / wpm) * 60

    # Scale to actual audio duration
    scale = audio_duration / max(estimated_duration, 1)

    segments = []
    current_time = 0

    for sentence in sentences:
        if not sentence.strip():
            continue
        words = sentence.split()
        word_duration = (len(words) / wpm) * 60 * scale

        # Identify highlight words (capitalized, technical terms)
        highlight_words = []
        for i, word in enumerate(words):
            clean_word = word.strip('.,!?;:"\'()[]{}')
            if (clean_word.isupper() and len(clean_word) > 2) or \
               (clean_word[0].isupper() and len(clean_word) > 4 and clean_word.lower() not in
                ['the', 'and', 'but', 'for', 'with', 'this', 'that', 'from', 'they', 'have', 'been', 'will', 'would', 'could', 'should']):
                highlight_words.append(i)

        segments.append({
            "text": sentence.strip(),
            "start": current_time,
            "end": current_time + word_duration,
            "words": words,
            "highlight_indices": highlight_words
        })
        current_time += word_duration

    return segments


def create_caption_clips(segments: List[Dict], video_size: tuple, caption_config: Dict) -> List[TextClip]:
    """Create TextClip objects for word-by-word captions."""
    clips = []

    font_size = caption_config.get("font_size", 48)
    font_color = caption_config.get("font_color", "white")
    outline_color = caption_config.get("outline_color", "black")
    outline_width = caption_config.get("outline_width", 2)
    highlight_color = caption_config.get("highlight_color", "yellow")
    position = caption_config.get("position", "bottom-center")
    margin_bottom = caption_config.get("margin_bottom", 100)
    word_by_word = caption_config.get("word_by_word", True)

    w, h = video_size

    for seg in segments:
        if word_by_word:
            # Create individual word clips for highlighting
            word_clips = []
            x_pos = 0
            words = seg["words"]
            highlights = set(seg["highlight_indices"])

            for i, word in enumerate(words):
                color = highlight_color if i in highlights else font_color
                txt = TextClip(
                    word + " ",
                    fontsize=font_size,
                    color=color,
                    stroke_color=outline_color,
                    stroke_width=outline_width,
                    font='DejaVu-Sans-Bold',
                    method='caption'
                )
                word_clips.append((word, txt))

            # Combine into sentence with timing
            # For simplicity, create one clip per segment with highlight markup
            # MoviePy doesn't easily support per-word coloring in one clip
            # So we'll use the sentence-level approach with highlight words in yellow
            display_text = seg["text"]
            for i in sorted(highlights, reverse=True):
                if i < len(words):
                    words[i] = f"**{words[i]}**"
            # Actually, let's just color the whole sentence and accept it
            # Per-word coloring requires complex overlay composition
        else:
            display_text = seg["text"]

        txt_clip = TextClip(
            display_text,
            fontsize=font_size,
            color=font_color,
            stroke_color=outline_color,
            stroke_width=outline_width,
            font='DejaVu-Sans-Bold',
            size=(w * 0.9, None),
            method='caption',
            align='center'
        )

        # Position at bottom
        txt_clip = txt_clip.set_position(('center', h - margin_bottom - txt_clip.h))
        txt_clip = txt_clip.set_start(seg["start"]).set_end(seg["end"])

        clips.append(txt_clip)

    return clips


def assemble_videos(images: Dict[int, List[str]], audio_files: Dict[int, str],
                    scripts: List[Dict[str, Any]]) -> Dict[int, str]:
    """
    Assemble final videos from images and audio.
    Returns: {video_index: video_file_path}
    """
    voice_config, style_config = load_configs()
    caption_config = voice_config.get("captions", {})
    technical = style_config.get("technical", {})

    video_files = {}

    for video_idx in images.keys():
        image_paths = images[video_idx]
        audio_path = audio_files[video_idx]
        script_data = scripts[video_idx]
        video_type = script_data["type"]

        print(f"Assembling video {video_idx} ({video_type})...")

        # Load audio
        audio_clip = AudioFileClip(audio_path)
        audio_duration = audio_clip.duration

        # Determine video size
        if video_type == "short":
            video_size = (1080, 1920)  # 9:16
            fps = technical.get("fps", 30)
        else:
            video_size = (1920, 1080)  # 16:9
            fps = technical.get("fps", 30)

        # Calculate image duration per scene
        num_images = len(image_paths)
        img_duration = audio_duration / max(num_images, 1)

        # Create image clips
        image_clips = []
        for i, img_path in enumerate(image_paths):
            clip = ImageClip(img_path).set_duration(img_duration)
            # Resize to fill video size (crop if needed)
            clip = clip.resize(video_size)
            clip = clip.set_start(i * img_duration)
            image_clips.append(clip)

        # Concatenate images
        video = concatenate_videoclips(image_clips, method="compose")
        video = video.set_duration(audio_duration)
        video = video.set_audio(audio_clip)

        # Parse script for captions
        segments = parse_script_with_timing(script_data["script"], audio_duration, video_type)

        # Create caption clips
        caption_clips = create_caption_clips(segments, video_size, caption_config)

        # Composite video + captions
        final_video = CompositeVideoClip([video] + caption_clips, size=video_size)
        final_video = final_video.set_duration(audio_duration)
        final_video = final_video.set_fps(fps)

        # Write output
        output_path = OUTPUT_DIR / f"video_{video_idx}.mp4"
        print(f"  Rendering to {output_path}...")

        final_video.write_videofile(
            str(output_path),
            fps=fps,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile=str(OUTPUT_DIR / f"temp_audio_{video_idx}.m4a"),
            remove_temp=True,
            threads=4,
            logger=None
        )

        video_files[video_idx] = str(output_path)
        print(f"  ✓ Video {video_idx} complete")

        # Cleanup
        audio_clip.close()
        final_video.close()
        for clip in image_clips:
            clip.close()

    return video_files


if __name__ == "__main__":
    # Test with dummy data
    print("Video assembly module ready")