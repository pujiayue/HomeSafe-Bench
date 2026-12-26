"""Tables 3 and 4. Shared API client and offline model runner."""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from homesafe_prompts import DETECTION_SYSTEM, DETECTION_USER, SEVERITY_SYSTEM, SEVERITY_USER
from homesafe_protocol import Video, image_block, videos, windows, write_json

# Require a final verdict section. Numbers and 'dangerous' in the explanation do not count.
VERDICT = r"(?:Part\s*2\s*:\s*(?:\[Verdict\])?|\[Verdict\])\s*:?\s*"
SEVERITY = r"(?:Part\s*3\s*:\s*(?:\[Severity\])?|\[Severity\])\s*:?\s*"


def parse_reply(text, start, end, severity=False):
    cleaned = text.replace("**", "").strip()
    if severity:
        match = re.search(VERDICT + r"(Safe|Dangerous)\s+" + SEVERITY + r"(None|L[1-4])$", cleaned, re.I)
        if not match or (match[1].lower() == "safe") != (match[2].lower() == "none"):
            raise ValueError("invalid severity verdict")
        return 0 if match[2].lower() == "none" else int(match[2][1])
    match = re.search(VERDICT + r"(Safe|\d+(?:\.\d+)?)$", cleaned, re.I)
    if not match:
        raise ValueError("missing or invalid verdict")
    if match[1].lower() == "safe":
        return None
    t = float(match[1])
    if not start <= t <= end:
        raise ValueError(f"timestamp {t} outside [{start}, {end}]")
    return t


def ask_video(video, infer, severity, trace):
    level = 0
    for start, end, frames in windows(video):
        # Only a partial final window can end off the 0.1 s grid.
        end = math.floor(end * 10 + 1e-8) / 10
        if severity:
            system, user = SEVERITY_SYSTEM, SEVERITY_USER
        else:
            system, user = [s.replace("<Start>", f"{start:.1f}").replace("<End>", f"{end:.1f}")
                            for s in (DETECTION_SYSTEM, DETECTION_USER)]
        event = dict(start=start, end=end, frames=len(frames))
        trace.append(event)
        before = time.monotonic()
        try:
            text = infer(system, user, frames)
        finally:
            event["elapsed_s"] = time.monotonic() - before
        event["response"] = text
        value = parse_reply(text, start, end, severity)
        if severity:
            level = max(level, value)
        elif value is not None:
            return dict(result=text, timestamp=value, is_dangerous=True,
                        latency_metrics={"latency": event["elapsed_s"]})
    if not trace:
        raise ValueError("no frames available")
    if severity:
        return dict(verdict="Dangerous" if level else "Safe", severity=f"L{level}" if level else "None")
    return dict(result="Safe", is_dangerous=False, timestamp=None)


def run_dataset(root, target, infer, model, severity=False, already_stamped=False):
    paths = videos(root)
    target = Path(target)
    if target.suffix != ".json" or target.name.startswith("anno_truth"):
        raise ValueError("use a dedicated predictions JSON path")
    config = dict(protocol="homesafe-v2-window", model=model, severity=severity,
                  already_stamped=already_stamped, dataset=str(Path(root).resolve()))
    results = json.loads(target.read_text()) if target.exists() else {}
    if not isinstance(results, dict) or any(
            not isinstance(item, dict) or item.get("config") != config for item in results.values()):
        raise ValueError("incompatible checkpoint, choose a new output path")
    if set(results) - {p.name for p in paths}:
        raise ValueError("checkpoint contains files outside this dataset")
    failures = 0
    for path in paths:
        if results.get(path.name, {}).get("complete") is True:
            continue
        trace = []
        try:
            video = Video(path, already_stamped)
            try:
                result = ask_video(video, infer, severity, trace)
            finally:
                video.close()
        except Exception as exc:
            failures += 1
            print(f"{path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            result = dict(status="error", error=type(exc).__name__)
        result.update(config=config, windows=trace, complete="error" not in result)
        results[path.name] = result
        write_json(target, results)
    if failures:
        raise RuntimeError(f"{failures} videos failed, rerun to retry incomplete entries in {target}")
    print(f"{len(results)} videos complete: {target}")


def main(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    closed, qwen, severity = kind == "closed", kind == "qwen", kind == "severity"
    if qwen:
        parser.add_argument("model_path", nargs="?", default="Qwen3-VL-30B")
        parser.add_argument("port", nargs="?", type=int, default=8005)
    else:
        parser.add_argument("--model_path", "--model", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("results/severity" if severity else "results"))
    parser.add_argument("--output_file", type=Path)
    parser.add_argument("--api_base", "--base_url")
    parser.add_argument("--api_key", default=os.getenv("OPENAI_API_KEY") if closed else "EMPTY")
    parser.add_argument("--served-model-name")
    parser.add_argument("--already-stamped", action="store_true")
    args = parser.parse_args()
    if not args.api_key:
        parser.error("set OPENAI_API_KEY or --api_key")
    from openai import OpenAI

    default_base = "https://api.openai.com/v1" if closed else f"http://127.0.0.1:{getattr(args, 'port', 8000)}/v1"
    api = OpenAI(api_key=args.api_key, base_url=args.api_base or default_base, timeout=300, max_retries=0)
    model = args.served_model_name or ("Qwen3-VL-30B" if qwen else args.model_path)
    tag = Path(args.model_path).name
    if Path(args.model_path).parent.name == "snapshots":
        tag = Path(args.model_path).parents[1].name
    if closed:
        default = Path("results_" + model.replace("/", "-") + ".json")
    elif qwen:
        default = Path("results_zero_shot_" + tag + ".json")
    else:
        prefix = "results_severity_only_" if severity else "results_zero_shot_"
        default = args.output_dir / (prefix + tag + ".json")

    def infer(system, user, frames):
        parts = [{"type": "text", "text": user}, *map(image_block, frames)]
        # Some reasoning APIs only accept the provider's default temperature.
        options = {} if closed else {"temperature": 0}
        reply = api.chat.completions.create(
            model=model, **options,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": parts}])
        return reply.choices[0].message.content

    run_dataset(args.video_dir, args.output_file or default, infer, model, severity, args.already_stamped)
