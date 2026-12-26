"""Report like-for-like decision latency on detections and common detections."""

import argparse
from pathlib import Path
from statistics import mean

from detector_dual_brain.evaluate import build_gt_lookup, read_results
from homesafe_run import checked_items
from homesafe_scoring import _key, _read, _seconds, parse_prediction


def load_measurements(path, gt, replay_delay=False):
    if path.is_dir():
        if not replay_delay:
            times = {}
            read_results(path, gt, inference_times=times)
            return times
        records = read_results(path, gt)
        return {key: delay for key, (_, _, _, delay) in records.items() if delay is not None}
    times, seen = {}, set()
    for name, item in checked_items(_read(path).items()):
        key = _key(name)
        if key not in gt or key in seen or item.get("complete") is False:
            raise ValueError(f"{path}: unknown, duplicate or incomplete video {name}")
        seen.add(key)
        if "frames" not in item:
            parse_prediction(item)
        if "frames" in item:
            alerts = [f for f in item["frames"] if f["signal"] == "Red"]
            if alerts:
                times[key] = _seconds(alerts[0]["latency_seconds"])
        elif item.get("is_dangerous") is True:
            times[key] = _seconds(item["latency_metrics"]["latency"])
        elif item.get("is_dangerous") is not False:
            raise ValueError(f"{path}: no supported latency record for {name}")
    if not seen:
        raise ValueError(f"{path}: empty input")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=Path(__file__).with_name("anno_truth.json"))
    parser.add_argument("inputs", nargs="+", type=Path, help="model JSONs or HD-Guard directories")
    parser.add_argument("--replay-delay", action="store_true",
                        help="report HD-Guard trigger-to-stop delay instead of final decision call time")
    args = parser.parse_args()
    if args.replay_delay and any(not path.is_dir() for path in args.inputs):
        parser.error("--replay-delay only accepts HD-Guard directories")
    try:
        gt = build_gt_lookup(_read(args.gt))
        models = {p: load_measurements(p, gt, args.replay_delay) for p in args.inputs}
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    common = set.intersection(*(set(times) for times in models.values()))
    print("HD-Guard replay delay (s)" if args.replay_delay else "Decision call time on alerts (s)")
    for name, times in models.items():
        for group, keys in [("detected", times.keys()), ("common", common)]:
            for level in ("all", "D1+D2", "D3"):
                values = [times[k] for k in keys if level == "all" or
                          gt[k]["reasoning_difficulty"] in level.split("+")]
                print(name, group, level, len(values), mean(values) if values else "N/A")


if __name__ == "__main__":
    main()
