"""Export a compact, directly scorable detection file."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homesafe_run import checked_items
from homesafe_scoring import _read, parse_prediction


def filter_json(source, target):
    records = _read(source)
    compact = {}
    for name, record in checked_items(records.items()):
        if record.get("complete") is False:
            raise ValueError(f"incomplete result: {name}")
        if "windows" in record:
            parse_prediction(record)
        compact[name] = dict(is_dangerous=record["is_dangerous"], timestamp=record.get("timestamp"),
                             result=record.get("result") or record.get("response") or "")
        for field in ("config", "run_id", "input_sha256", "previous_attempts"):
            if field in record:
                compact[name][field] = record[field]
        parse_prediction(compact[name])
    with target.open("x") as f:
        json.dump(compact, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    filter_json(args.source, args.target)
