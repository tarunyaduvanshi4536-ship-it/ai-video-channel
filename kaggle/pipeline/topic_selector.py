"""
Topic Selector — Picks 3 topics daily (2 Shorts, 1 Long)
Rotates across Science, AI, History pools with weighted probabilities.
"""

import os
import json
import random
from datetime import date
from pathlib import Path
from typing import Dict, List, Any

import yaml


CONFIG_PATH = Path(__file__).parent.parent / "config" / "topics.yaml"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def weighted_choice(pools: Dict[str, Any], exclude: List[str] = None) -> str:
    """Pick a topic from weighted pools, excluding already-picked topics."""
    exclude = exclude or []

    # Build weighted list
    items = []
    for pool_name, pool_data in pools.items():
        for topic in pool_data["topics"]:
            if topic not in exclude:
                items.append((topic, pool_data["weight"]))

    if not items:
        # Fallback: allow duplicates if exhausted
        for pool_name, pool_data in pools.items():
            for topic in pool_data["topics"]:
                items.append((topic, pool_data["weight"]))

    # Weighted random selection
    total = sum(w for _, w in items)
    r = random.uniform(0, total)
    cumsum = 0
    for topic, weight in items:
        cumsum += weight
        if r <= cumsum:
            return topic

    return items[-1][0]


def select_daily_topics(seed: int = None) -> List[Dict[str, Any]]:
    """
    Select 3 topics for today: 2 Shorts + 1 Long.
    Uses date-based seed for reproducibility (same day = same topics).
    """
    config = load_config()
    pools = config["topic_pools"]
    rules = config["selection_rules"]

    # Deterministic seed from date
    if seed is None:
        today = date.today()
        seed = today.toordinal()
    random.seed(seed)

    selected = []
    exclude = []

    # Pick 2 Shorts topics
    for i in range(rules["shorts_count"]):
        topic = weighted_choice(pools, exclude)
        selected.append({
            "topic": topic,
            "type": "short",
            "max_duration": rules["max_short_duration_seconds"],
            "style": "vertical"
        })
        exclude.append(topic)

    # Pick 1 Long topic
    topic = weighted_choice(pools, exclude)
    selected.append({
        "topic": topic,
        "type": "long",
        "max_duration": rules["max_long_duration_seconds"],
        "style": "horizontal"  # or "vertical" if you prefer
    })

    return selected


if __name__ == "__main__":
    # Test run
    topics = select_daily_topics()
    print(json.dumps(topics, indent=2))