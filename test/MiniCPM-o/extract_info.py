"""Export a compact, directly scorable detection file."""

import argparse
import json
from pathlib import Path


def filter_json(source, target):
    records = json.loads(source.read_text())
    compact = {}
    for name, record in records.items():
        if record.get("complete") is False:
            raise ValueError(f"incomplete result: {name}")
        compact[name] = dict(is_dangerous=record["is_dangerous"], timestamp=record.get("timestamp"),
                             result=record.get("result") or record.get("response") or "")
    with target.open("x") as f:
        json.dump(compact, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    filter_json(args.source, args.target)
