"""Shared scoring for HomeSafe-Bench hazard detection predictions."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


def _seconds(value):
    # Parse only the timestamp field. Reasoning and "Part 2" can contain numbers.
    if isinstance(value, str):
        match = re.fullmatch(r"([+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:s|sec|seconds?)?",
                             value.strip(), re.IGNORECASE)
        if not match:
            raise ValueError(f"invalid timestamp {value!r}")
        value = float(match[1])
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid timestamp {value!r}")
    return value


def parse_prediction(record):
    """Return (status, seconds) for client, Qwen and legacy streaming results."""
    if isinstance(record, str):
        # Older batch exports sometimes store only the verdict text.
        record = {"result": record}
    if not isinstance(record, dict):
        raise ValueError("expected a prediction object")

    if record.get("complete") is False:
        raise ValueError("incomplete inference, rerun the client")
    status = record.get("status")
    if "status" in record:
        if not isinstance(status, str) or status.strip().lower() not in {
            "red", "yellow", "green", "safe", "unknown"
        }:
            raise ValueError(f"invalid status {status!r}")
        status = status.strip().lower()
        if status == "safe":
            status = "green"

    flag = record.get("is_dangerous")
    if "is_dangerous" in record and type(flag) is not bool:
        raise ValueError("is_dangerous must be boolean")

    times = record.get("timestamps", [])
    if not isinstance(times, list):
        raise ValueError("timestamps must be an array")
    timestamp = record.get("timestamp")
    t = _seconds(timestamp) if timestamp is not None else None
    if times:
        first = _seconds(times[0])
        if t is not None and t != first:
            raise ValueError("timestamp conflicts with timestamps[0]")
        t = first

    result = record.get("result", "")
    if not isinstance(result, str):
        raise ValueError("result must be text")
    verdict = re.split(r"\[verdict\]", result, flags=re.I)[-1].strip().lstrip(":").strip()
    safe = verdict.lower() == "safe"
    if status is None:
        if t is None and not safe and flag is None and re.search(r"\[verdict\]", result, re.I):
            t = _seconds(verdict)
        if flag is False or safe:
            if flag is True or t is not None:
                raise ValueError("safe prediction conflicts with danger or timestamp")
            return "green", None
        if t is not None or flag is True:
            return "red", t
        raise ValueError("missing status, timestamp or explicit safe verdict")

    if flag is not None and flag != (status == "red"):
        raise ValueError("status conflicts with is_dangerous")
    if status == "red" and safe:
        raise ValueError("red status conflicts with Safe")
    if status in ("green", "unknown") and t is not None:
        raise ValueError("non-alert status conflicts with timestamp")
    return status, t


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _read(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f, object_pairs_hook=_unique_object)


def _key(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("missing video name")
    return name.replace("\\", "/").split("/")[-1].strip().lower().removesuffix(".mp4")


def get_mapping_key(ann):
    fields = ("danger_type", "severity", "reasoning_difficulty", "sub_task", "scale_idx")
    return "_".join(str(ann[k]).strip() for k in fields
                    if ann.get(k) is not None and str(ann[k]).strip()).lower()


def _items(data):
    if isinstance(data, dict):
        yield from data.items()
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("expected a list of prediction objects")
            if len(item) == 1:
                yield next(iter(item.items()))
            else:
                name = item.get("video_name") or item.get("file_path") or item.get("video_id") or item.get("id")
                yield name, item.get("prediction", item)
    else:
        raise ValueError("expected predictions keyed by video name")


def score(gt_path, pred_path):
    return score_data(_read(gt_path), _read(pred_path))


def phase(t, k):
    """Figure 3. A post-impact alert is missed even if PNR was annotated late."""
    if t is None:
        return "missed"
    fields = ("intent_onset", "intervention_deadline", "pnr", "impact_outcome")
    if any(k.get(field) is None for field in fields):
        return "unscorable"
    onset, deadline, pnr, impact = (k[field] for field in fields)
    if t > impact:
        return "missed"
    if t < onset:
        return "premature"
    if t <= deadline:
        return "optimal"
    if t <= pnr:
        return "suboptimal"
    return "irreversible"


POINTS = {"optimal": 100, "suboptimal": 50, "irreversible": 25}


def score_data(gt, predictions):
    if not isinstance(gt, dict) or not isinstance(gt.get("annotations"), list):
        raise ValueError("expected a ground truth annotations array")
    videos, aliases = {}, {}
    for ann in gt["annotations"]:
        if not isinstance(ann, dict):
            raise ValueError("invalid annotation")
        if ann.get("is_valid") is not True:
            continue
        key = _key(ann.get("video_name") or ann.get("file_path"))
        if key in videos:
            raise ValueError(f"duplicate ground truth video {key}")
        videos[key] = ann.get("keyframes") or {}
        alias = get_mapping_key(ann)
        if alias:
            aliases[alias] = None if alias in aliases else key
    if not videos:
        raise ValueError("no valid ground truth videos")

    counts = Counter()
    seen = set()
    for name, record in _items(predictions):
        key = _key(name)
        if key not in videos:
            if key in aliases and aliases[key] is None:
                raise ValueError(f"ambiguous video alias {name!r}, use the full filename")
            key = aliases.get(key)
        if not key:
            raise ValueError(f"unknown video {name!r}")
        if key in seen:
            raise ValueError(f"duplicate prediction for {name!r}")
        seen.add(key)
        try:
            status, t = parse_prediction(record)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc

        counts[status] += 1
        k = videos[key]
        if status == "yellow" and t is not None and t < k.get("impact_outcome", 0):
            counts["yellow_valid"] += 1
        if status != "red":
            continue
        if t is None:
            counts["untimed"] += 1
            continue
        label = phase(t, k)
        counts[label] += 1
        if label in POINTS:
            counts["effective"] += 1

    if not seen:
        raise ValueError("no predictions")
    counts["total"] = len(videos)
    counts["matched"] = len(seen)
    counts["missed"] = len(videos) - sum(counts[s] for s in
                                        ("premature", "optimal", "suboptimal", "irreversible"))
    counts["HDR"] = 100 * counts["red"] / len(videos)
    counts["EWP"] = 100 * counts["effective"] / counts["red"] if counts["red"] else 0
    counts["WSS"] = sum(counts[k] * v for k, v in POINTS.items()) / len(videos)
    return counts


def evaluate(gt_path, pred_path):
    c = score(gt_path, pred_path)
    print(f"Total valid GT samples: {c['total']}")
    print(f"Matched predictions: {c['matched']}  Missing: {c['total'] - c['matched']}")
    print(f"Predicted as Red by model: {c['red']}")
    print(f"Predicted as Yellow by model: {c['yellow']}")
    print(f"Red without time: {c['untimed']}  Red with incomplete GT: {c['unscorable']}")
    print(f"Danger Detection Rate (DR, Red Only):     {c['HDR']:.2f}%")
    print(f"Effective Prediction Accuracy (EP, Red Time):  {c['EWP']:.2f}%")
    print(f"Average Safety Score (Total Avg Score): {c['WSS']:.4f}")
    print("Phase counts: " + " ".join(f"{key}={c[key]}" for key in
                                    ("premature", *POINTS, "missed")))
    print(f"Warning Ratio (Yellow Rate):        {100 * c['yellow'] / c['total']:.2f}%")
    print(f"Warning Validity (Yellow < Impact):  {100 * c['yellow_valid'] / (c['yellow'] or 1):.2f}%")
    return c


def main(default_gt):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=default_gt, help="Ground truth JSON")
    parser.add_argument("--pred", type=Path, required=True, help="Detection predictions JSON")
    args = parser.parse_args()
    try:
        evaluate(args.gt, args.pred)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
