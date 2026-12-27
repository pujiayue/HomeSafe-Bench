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
    predictions = _read(pred_path)
    if not isinstance(predictions, dict):
        raise ValueError("expected severity predictions keyed by video name")
    for name, pred in checked_items(predictions.items()):
        key = _key(name)
        if not isinstance(pred, dict) or "verdict" not in pred or "severity" not in pred:
            raise ValueError(f"{name}: expected both verdict and severity")
        if key not in labels or key in seen or pred.get("complete", True) is not True:
            raise ValueError(f"unknown, duplicate or incomplete: {name}")
        try:
            validate_windows(pred, severity=True)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc

        # Compact legacy exports have no window trace to validate the pair.
        verdict, level = pred["verdict"], pred["severity"]
        if verdict == "Safe" and level in ("None", None):
            counts["safe"] += 1
        elif verdict == "Dangerous" and level in ("L1", "L2", "L3", "L4"):
            actual = labels[key]
            counts["under" if level < actual else "over" if level > actual else "correct"] += 1
        else:
            raise ValueError(f"{name}: expected Safe with None or Dangerous with L1-L4")
        seen.add(key)
        counts["format_retries"] += retried_format(pred)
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
    rows = []
    for path in args.predictions:
        try:
            rows.append(evaluate(args.gt, path))
        except (ValueError, OSError) as exc:
            parser.error(f"{path}: {exc}")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
