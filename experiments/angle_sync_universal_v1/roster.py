"""Frozen source roster: distinct scenes, prompts and seeds across all splits."""
import json
from pathlib import Path


TRAIN_SCENES = [
    "a glass vase with yellow tulips on a dark stone shelf",
    "a sailboat on a calm sea beneath a pink sunrise",
    "a sandstone canyon with winding rock formations",
    "a white dog running across a field of tall grass",
    "a plate of sliced citrus fruit on a blue cloth",
    "a wooden footbridge crossing a shallow stream",
    "a silver wristwatch resting beside an open notebook",
    "a colorful hot air balloon above rolling farmland",
    "an empty library aisle with tall bookshelves",
    "a bowl of fresh strawberries on a marble counter",
    "a snowy cabin beneath a clear winter sky",
    "a pair of hiking boots on a gravel path",
    "a waterfall flowing over moss-covered rocks",
    "a brown horse standing beside a wooden fence",
    "an antique brass compass on a folded map",
    "a modern train arriving at an open-air station",
    "a cluster of purple grapes on a ceramic plate",
    "a lighthouse on a rugged ocean cliff",
    "a green parrot perched on a branch",
    "a vintage camera on a leather travel bag",
    "a sunlit greenhouse with rows of leafy seedlings",
    "a small fishing harbor with colorful moored boats",
    "a ballet studio with a wooden floor and large mirrors",
    "a chocolate cake with raspberries on a white stand",
    "a quiet desert road passing between sand dunes",
    "a basket of folded wool scarves beside a chair",
    "a stone fountain in a formal garden",
    "a violin resting in an open velvet case",
    "a herd of sheep on a green hillside",
    "a beach umbrella and deck chair on pale sand",
    "a close-up of dewdrops on a spider web",
    "an industrial workshop with metal tools on a workbench"
]
DEV_SCENES = [
    "an outdoor swimming pool surrounded by palm trees",
    "a market stall displaying pumpkins and squash",
    "a woven hammock between two tropical trees",
    "a foggy avenue lined with autumn trees"
]
TEST_SCENES = [
    "a copper coffee pot beside a bowl of roasted beans",
    "a rocky alpine meadow filled with wildflowers",
    "a stone archway opening onto a narrow courtyard",
    "a spotted deer standing in a birch woodland",
    "a stack of pottery bowls on a rustic kitchen rack",
    "a river ferry beneath a steel suspension bridge",
    "a small observatory dome on a barren ridge",
    "a close-up of a seashell resting on wet sand",
    "a greenhouse cactus garden with terracotta pots",
    "a blue rowing boat tied to a lakeside jetty",
    "a cello beside a stage curtain in an empty concert hall",
    "a snowy city square with warm shop windows"
]


def sources():
    rows = []
    for split, scenes, seed in (("train", TRAIN_SCENES, 2026120100),
                                ("dev", DEV_SCENES, 2026120200),
                                ("test", TEST_SCENES, 2026120300)):
        for index, scene in enumerate(scenes):
            rows.append({"id": f"{split}{index+1:02d}", "split": split,
                         "source_group": f"{split}-scene-{index+1:02d}", "seed": seed+index,
                         "prompt": f"A photograph of {scene}, natural lighting, realistic detail, no text."})
    # Exact old four sources are DEV only, allowing verified cache import.
    old = Path(__file__).resolve().parent.parent/"angle_sync_v1"/"config.json"
    if not old.exists():
        old = Path(__file__).with_name("per_image_config.json")
    originals = json.loads(old.read_text(encoding="utf-8"))["sources"]
    rows.extend({**source, "split": "dev", "source_group": "old-pilot-"+source["id"]} for source in originals)
    return rows


def validate_roster(rows, cfg):
    counts = {split: sum(r["split"] == split for r in rows) for split in cfg["split_counts"]}
    if counts != cfg["split_counts"] or len(rows) != sum(counts.values()):
        raise ValueError("Frozen split counts differ")
    for field in ("id", "seed", "prompt"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate source {field}")
    groups = {}
    for row in rows:
        previous = groups.setdefault(row["source_group"], row["split"])
        if previous != row["split"]:
            raise ValueError("Source family crosses splits")
    return rows
