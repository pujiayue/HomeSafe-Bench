"""Report model-trigger and replay-stop metrics separately, on all valid videos."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from homesafe_run import checked_items, retried_format
from homesafe_scoring import POINTS, _key, _read, _seconds, phase, score_data


def build_gt_lookup(gt):
    result = {}
    for a in gt["annotations"]:
        if a.get("is_valid") is not True:
            continue
        name = _key(a.get("video_name") or a.get("file_path"))
        if name in result:
            raise ValueError(f"duplicate annotation: {name}")
        result[name] = a
    if not result:
        raise ValueError("no valid annotations")
    return result


def calculate_safety_score(t_stop, gt_keyframes):
    label = phase(t_stop, gt_keyframes)
    return POINTS.get(label, 0), label


def stop_times(record):
    if record.get("complete") is False or "stop_info" not in record:
        raise ValueError("incomplete HD-Guard result")
    stop = record["stop_info"]
    if stop is None:
        return "no_alert", None, None, None
    reason = stop["stop_reason"]
    if reason not in ("fast_brain_red", "slow_brain_confirmed"):
        raise ValueError(f"unknown stop reason {reason}")
    t = stop.get("trigger_timestamp", stop.get("danger_timestamp"))
    actual = stop.get("actual_stop_time")
    delay = stop.get("latency")
    if sum(v is not None for v in (t, actual, delay)) < 2:
        raise ValueError("insufficient stop timing fields")
    if delay is not None:
        delay = _seconds(delay)
    if t is None:
        t = round(_seconds(actual) - delay, 9)
    t = _seconds(t)
    actual = _seconds(actual) if actual is not None else t + delay
    if actual < t or (delay is not None and not math.isclose(actual - t, delay, abs_tol=0.001)):
        raise ValueError("inconsistent trigger, stop and latency")
    for key in ("sample_timestamp", "danger_timestamp"):
        if key in stop and _seconds(stop[key]) != t:
            raise ValueError(f"{key} conflicts with trigger_timestamp")
    config = record.get("config") or {}
    if config.get("protocol") == "homesafe-v3-hd":
        if ("sample_timestamp" not in stop or "source_frame" not in stop or "run_return_time" not in record
                or not math.isclose(t * config["active_fps"], round(t * config["active_fps"]), abs_tol=1e-8)):
            raise ValueError("missing or off-grid HD-Guard sample")
    if "decision_time" in stop or "trigger_elapsed" in stop or "sample_timestamp" in stop:
        trigger = _seconds(stop["trigger_elapsed"])
        decision = _seconds(stop["decision_time"])
        returned = _seconds(record.get("run_return_time", actual))
        if not t <= trigger <= decision <= actual <= returned:
            raise ValueError("inconsistent replay event order")
        if "source_frame" in stop:
            fps = _seconds(record["source_fps"])
            frame = stop["source_frame"]
            if (not fps or type(frame) is not int or frame != math.floor(t * fps + 1e-8)
                    or not math.isclose(_seconds(stop["source_time"]), frame / fps, abs_tol=1e-8)):
                raise ValueError("inconsistent source frame and sample")
    return reason, t, actual, actual - t


def read_results(folder, lookup, *, inference_times=None, details=None):
    results = {}
    folder = Path(folder)
    paths = [folder] if folder.is_file() else sorted(folder.glob("*_result.json"))
    for path, record in checked_items((path, _read(path)) for path in paths):
        key = _key(record.get("video_path") if folder.is_file() else path.name.removesuffix("_result.json"))
        if key not in lookup or (record.get("video_path") and _key(record["video_path"]) != key):
            raise ValueError(f"unknown or mismatched video: {path}")
        if key in results:
            raise ValueError(f"duplicate video: {key}")
        try:
            results[key] = stop_times(record)
            if details is not None:
                stop = record["stop_info"] or {}
                details[key] = dict(Source_Time_s=stop.get("source_time"),
                                    Trigger_Elapsed_s=stop.get("trigger_elapsed"),
                                    Decision_s=stop.get("decision_time"),
                                    Run_Return_s=record.get("run_return_time"),
                                    Format_Retried=retried_format(record))
            if inference_times is not None and record["stop_info"] is not None:
                inference_times[key] = _seconds(record["stop_info"]["inference_time"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not results:
        raise ValueError(f"no *_result.json files in {folder}")
    return results


def evaluate(gt_path, folder, output):
    gt = _read(gt_path)
    lookup = build_gt_lookup(gt)
    details = {}
    results = read_results(folder, lookup, details=details)
    rows, predicted, stopped, delays = [], {}, {}, []
    for key, ann in lookup.items():
        reason, t, actual, latency = results.get(key, ("missing", None, None, None))
        if key in results:
            for bucket, time in [(predicted, t), (stopped, actual)]:
                bucket[key] = {"result": "Safe"} if time is None else {"timestamp": time}
        if latency is not None:
            delays.append(latency)
        k = ann.get("keyframes") or {}
        model_score, model_phase = calculate_safety_score(t, k)
        actual_score, actual_phase = calculate_safety_score(actual, k)
        rows.append(dict(Video_Key=key, Stop_Reason=reason, Latency_s=latency,
                         Time_Model=t, Score_Model=model_score, Status_Model=model_phase,
                         Time_Actual=actual, Score_Actual=actual_score, Status_Actual=actual_phase,
                         **details.get(key, {})))
    metrics = {name: score_data(gt, data) for name, data in
               [("trigger", predicted), ("replay_stop", stopped)]}
    if output.suffix.lower() != ".csv":
        raise ValueError("expected a CSV output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(results)}/{len(lookup)}, missing {len(lookup)-len(results)}")
    print("Videos scored after format retries:", sum(d["Format_Retried"] for d in details.values()))
    for name, c in metrics.items():
        print(f"{name}: HDR={c['HDR']:.2f}% EWP={c['EWP']:.2f}% WSS={c['WSS']:.4f}")
        print(" ".join(f"{s}={c[s]}" for s in ("premature", *POINTS, "missed", "unscorable")))
    print("Mean alert delay (s):", mean(delays) if delays else "N/A", "n =", len(delays))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=HERE / "anno_truth.json")
    parser.add_argument("--pred-dir", type=Path, default=HERE / "test_results_json")
    parser.add_argument("--output", type=Path, default=Path("dual_brain_latency_eval.csv"))
    args = parser.parse_args()
    try:
        evaluate(args.gt, args.pred_dir, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
