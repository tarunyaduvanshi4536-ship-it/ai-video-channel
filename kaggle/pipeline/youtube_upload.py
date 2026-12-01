"""
YouTube Upload — Uploads videos to YouTube via Data API v3
Uses OAuth refresh token for authentication.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError


def get_youtube_service() -> Any:
    """Build YouTube service with OAuth credentials."""
    client_id = os.environ.get("YOUTUBE_CLIENT_ID")
    client_secret = os.environ.get("YOUTUBE_CLIENT_SECRET")
    refresh_token = os.environ.get("YOUTUBE_REFRESH_TOKEN")

    if not all([client_id, client_secret, refresh_token]):
        raise ValueError("Missing YouTube OAuth credentials in environment")

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        client_id=client_id,
        client_secret=client_secret,
        token_uri="https://oauth2.googleapis.com/token"
    )

    # Refresh if needed
    if creds.expired:
        creds.refresh(Request())

    return build("youtube", "v3", credentials=creds)


def generate_title(topic: str, video_type: str) -> str:
    """Generate YouTube title from topic."""
    if video_type == "short":
        return f"{topic} #shorts"
    else:
        return topic


def generate_description(topic: str, video_type: str) -> str:
    """Generate YouTube description."""
    base = f"Learn about {topic.lower()} in this {'quick' if video_type == 'short' else 'deep-dive'} video.\n\n"
    base += "🔔 Subscribe for daily science, AI & history content!\n\n"
    base += "#Science #AI #History #Education"
    return base


def generate_tags(topic: str, video_type: str) -> List[str]:
    """Generate relevant tags."""
    base_tags = ["science", "education", "explainer", "animation"]
    if video_type == "short":
        base_tags.append("shorts")
    # Add topic-specific tags
    topic_lower = topic.lower()
    if "quantum" in topic_lower: base_tags.append("quantum")
    if "black hole" in topic_lower: base_tags.append("blackhole")
    if "ai" in topic_lower or "llm" in topic_lower: base_tags.append("artificialintelligence")
    if "history" in topic_lower: base_tags.append("history")
    return base_tags[:15]  # YouTube limit


def upload_video(service: Any, video_path: str, topic: str, video_type: str) -> Dict[str, Any]:
    """Upload a single video to YouTube."""
    title = generate_title(topic, video_type)
    description = generate_description(topic, video_type)
    tags = generate_tags(topic, video_type)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "27",  # Education
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en"
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False
        }
    }

    # Determine if Short (vertical, under 60s)
    is_short = video_type == "short"
    if is_short:
        body["snippet"]["title"] = title  # Already has #shorts

    print(f"Uploading: {title}")

    media = MediaFileUpload(video_path, chunksize=-1, resumable=True, mimetype="video/mp4")

    request = service.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"  Uploaded {int(status.progress() * 100)}%")

    video_id = response["id"]
    video_url = f"https://youtube.com/watch?v={video_id}"
    short_url = f"https://youtube.com/shorts/{video_id}"

    print(f"  ✓ Uploaded: {video_url}")

    return {
        "video_id": video_id,
        "title": title,
        "url": short_url if is_short else video_url,
        "status": "uploaded"
    }


def upload_videos(video_files: Dict[int, str], scripts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Upload all videos to YouTube."""
    service = get_youtube_service()
    results = []

    for video_idx, video_path in video_files.items():
        script_data = scripts[video_idx]
        topic = script_data["topic"]
        video_type = script_data["type"]

        try:
            result = upload_video(service, video_path, topic, video_type)
            results.append(result)
        except HttpError as e:
            error = json.loads(e.content.decode())
            print(f"  ✗ Upload failed: {error.get('error', {}).get('message', str(e))}")
            results.append({
                "video_id": None,
                "title": generate_title(topic, video_type),
                "url": None,
                "status": f"failed: {error.get('error', {}).get('message', str(e))}"
            })
        except Exception as e:
            print(f"  ✗ Upload failed: {e}")
            results.append({
                "video_id": None,
                "title": generate_title(topic, video_type),
                "url": None,
                "status": f"failed: {str(e)}"
            })

    return results


if __name__ == "__main__":
    print("YouTube upload module ready")