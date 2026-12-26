"""Convert legacy file_path annotations to video_name without changing the input."""

import argparse
import json
from pathlib import Path


def convert(source, destination):
    data = json.loads(source.read_text())
    for item in data["annotations"]:
        old_path = item.pop("file_path", None)
        if old_path:
            name = Path(old_path).name
            if item.setdefault("video_name", name) != name:
                raise ValueError(f"conflicting video name: {name}")
        if not item.get("video_name"):
            raise ValueError("missing video name")
    with destination.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
