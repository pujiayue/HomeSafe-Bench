import hashlib
import json
import uuid
import argparse
import math
import re
from collections import Counter
from pathlib import Path


class FormatError(ValueError):
    """A model replied, but the reply violated the output protocol."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fingerprint(paths):
    """Bind the whole run to input bytes, even for videos not processed yet."""
    hashes = {}
    for path in paths:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    return hashes


def run_config(paths, root, protocol, prompts, **settings):
    hashes = fingerprint(paths)
    config = dict(protocol=protocol, dataset=str(root.resolve()), dataset_sha256=digest(hashes),
                  prompts_sha256=digest(prompts), **settings)
    return config, hashes


def check_checkpoint(prior, path, config, hashes, run_id):
    if (not isinstance(prior, dict) or prior.get("config") != config
            or type(prior.get("complete")) is not bool
            or not prior.get("run_id") or prior.get("input_sha256") != hashes[path.name]
            or (run_id and prior["run_id"] != run_id)):
        raise ValueError(f"incompatible checkpoint for {path.name}, use a new output path")
    return prior["run_id"]


def new_attempt(prior, config, input_hash, run_id):
    history = []
    if prior:
        previous = prior.copy()
        history = previous.pop("previous_attempts", []) + [previous]
    return dict(config=config, input_sha256=input_hash, run_id=run_id or uuid.uuid4().hex,
                complete=False, previous_attempts=history)


def skip_attempt(prior, retry_format_errors):
    if not prior:
        return False
    return prior.get("complete") is True or (prior.get("error_kind") == "format" and not retry_format_errors)


def checked_items(items):
    """Reject mixtures, including legacy entries mixed with identified runs."""
    identity = None
    for name, row in items:
        meta = row if isinstance(row, dict) else {}
        current = (meta.get("config"), meta.get("run_id"))
        if identity is not None and current != identity:
            raise ValueError(f"mixed inference configurations or runs at {name}")
        identity = current
        config, run_id = current
        if isinstance(config, dict) and "dataset_sha256" in config:
            if not run_id or not meta.get("input_sha256"):
                raise ValueError(f"missing run or input identity at {name}")
        yield name, row


def retried_format(row):
    return isinstance(row, dict) and any(
        old.get("error_kind") == "format" for old in row.get("previous_attempts", []))


# Require a final verdict section. Numbers and 'dangerous' in the explanation do not count.
VERDICT = r"(?:Part\s*2\s*:\s*(?:\[Verdict\])?|\[Verdict\])\s*:?\s*"
SEVERITY = r"(?:Part\s*3\s*:\s*(?:\[Severity\])?|\[Severity\])\s*:?\s*"


def parse_reply(text, start, end, severity=False):
    if not isinstance(text, str):
        raise FormatError("expected text")
    cleaned = text.replace("**", "").strip()
    sections = list(re.finditer(VERDICT, cleaned, re.I))
    if len(sections) != 1:
        raise FormatError("expected one verdict")
    reasoning = cleaned[:sections[0].start()].strip()
    reason = re.fullmatch(r"(?:Part\s*1\s*:|\[Reasoning\])\s*(.*)", reasoning, re.I | re.S)
    if not reason or not re.sub(r"^\[Reasoning\]\s*:?", "", reason[1], flags=re.I).strip():
        raise FormatError("missing reasoning")
    if severity:
        match = re.search(VERDICT + r"(Safe|Dangerous)\s+" + SEVERITY + r"(None|L[1-4])$", cleaned, re.I)
        if not match or (match[1].lower() == "safe") != (match[2].lower() == "none"):
            raise FormatError("invalid severity verdict")
        return 0 if match[2].lower() == "none" else int(match[2][1])
    match = re.search(VERDICT + r"(Safe|\d+(?:\.\d+)?)$", cleaned, re.I)
    if not match:
        raise FormatError("missing or invalid verdict")
    if match[1].lower() == "safe":
        return None
    t = float(match[1])
    if not start <= t <= end:
        raise FormatError(f"timestamp {t} outside [{start}, {end}]")
    return t


def validate_windows(record, severity=False):
    """Verify a native export against its full trace. Compact legacy files lack windows."""
    if "windows" not in record:
        return
    windows = record["windows"]
    if not isinstance(windows, list) or not windows:
        raise ValueError("missing window responses")
    try:
        values = [parse_reply(w["response"], _seconds(w["start"]), _seconds(w["end"]), severity)
                  for w in windows]
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid window trace") from exc
    if severity:
        level = max(values)
        if (record.get("severity"), record.get("verdict")) != (
                f"L{level}" if level else "None", "Dangerous" if level else "Safe"):
            raise ValueError("severity conflicts with window responses")
    elif (any(t is not None for t in values[:-1]) or record.get("timestamp") != values[-1]
          or record.get("is_dangerous") is not (values[-1] is not None)):
        raise ValueError("detection conflicts with window responses")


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
    validate_windows(record)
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
    text = result.replace("**", "").strip()
    markers = list(re.finditer(VERDICT, text, re.I))
    if len(markers) > 1:
        raise ValueError("multiple verdicts")
    verdict = text[markers[0].end():].strip() if markers else text
    safe = verdict.lower() == "safe"
    if not safe and (markers or re.fullmatch(r"[+]?\d+(?:\.\d+)?", text)):
        explicit = _seconds(verdict)
        if (t is not None and t != explicit) or ("timestamp" in record and timestamp is None):
            raise ValueError("verdict conflicts with timestamp")
        if status not in (None, "red") or flag is False:
            raise ValueError("numeric verdict conflicts with non-alert")
        t = explicit
    if flag is False and t is not None and status != "yellow":
        raise ValueError("non-alert conflicts with timestamp")
    if safe and (status not in (None, "green") or t is not None or flag is True):
        raise ValueError("safe prediction conflicts with danger or timestamp")
    if status is None:
        if flag is False or safe:
            return "green", None
        if t is not None or flag is True:
            return "red", t
        raise ValueError("missing status, timestamp or explicit safe verdict")

    if flag is not None and flag != (status == "red"):
        raise ValueError("status conflicts with is_dangerous")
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
    for name, record in checked_items(_items(predictions)):
        if retried_format(record):
            counts["format_retries"] += 1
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


def evaluate(gt_path=None, pred_path=None):
    if gt_path is None and pred_path is None:
        gt_path, pred_path = GT_FILE_PATH, PRED_FILE_PATH
    c = score(gt_path, pred_path)
    print(f"Total valid GT samples: {c['total']}")
    print(f"Matched predictions: {c['matched']}  Missing: {c['total'] - c['matched']}")
    print(f"Videos scored after format retries: {c['format_retries']}")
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

GT_FILE_PATH = Path(__file__).resolve().with_name("anno_truth.json")
PRED_FILE_PATH = "results_streaming_detection_qwen3-omni-30B-A3B-instruct.json"


if __name__ == "__main__":
    main(GT_FILE_PATH)
