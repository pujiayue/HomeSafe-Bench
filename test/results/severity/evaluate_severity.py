"""Figure 5. Show the denominator and non-graded cases alongside the distribution."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from homesafe_run import checked_items, retried_format
from homesafe_scoring import _key, _read, validate_windows


def evaluate(gt_path, pred_path):
    labels = {}
    for ann in _read(gt_path)["annotations"]:
        if ann.get("is_valid") is True:
            key = _key(ann.get("video_name") or ann.get("file_path"))
            if key in labels:
                raise ValueError(f"duplicate GT {key}")
            labels[key] = ann["severity"]
    seen, counts = set(), Counter()
    for name, pred in checked_items(_read(pred_path).items()):
        counts["format_retries"] += retried_format(pred)
        key = _key(name)
        if key not in labels or key in seen or pred.get("complete") is False:
            raise ValueError(f"unknown, duplicate or incomplete: {name}")
        validate_windows(pred, severity=True)
        seen.add(key)
        level = pred["severity"]
        if level in ("None", None) and pred.get("verdict") == "Safe":
            counts["safe"] += 1
        elif level in ("L1", "L2", "L3", "L4") and pred.get("verdict") != "Safe":
            actual = labels[key]
            counts["under" if level < actual else "over" if level > actual else "correct"] += 1
        else:
            raise ValueError(f"invalid severity: {name}")
    if not seen:
        raise ValueError("empty prediction file")
    graded = len(seen) - counts["safe"]
    row = dict(model=Path(pred_path).name, total=len(labels), missing=len(labels)-len(seen),
               safe=counts["safe"], graded=graded, format_retries=counts["format_retries"])
    for field in ("under", "correct", "over"):
        row[field + "_pct"] = round(counts[field] * 100 / graded, 4) if graded else None
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", type=Path)
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [evaluate(args.gt, p) for p in args.predictions]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
