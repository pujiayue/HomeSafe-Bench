"""Tables 3 and 4. Shared API client and offline model runner."""

import argparse
import math
import os
import sys
import time
from pathlib import Path

from homesafe_prompts import DETECTION_SYSTEM, DETECTION_USER, SEVERITY_SYSTEM, SEVERITY_USER
from homesafe_run import FormatError, check_checkpoint, digest, new_attempt, run_config, skip_attempt
from homesafe_scoring import _read, parse_reply
from homesafe_protocol import FPS, SIZE, STRIDE, WINDOW, Video, image_block, videos, windows, write_json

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
        except Exception:
            event["error_kind"] = "inference"
            raise
        finally:
            event["elapsed_s"] = time.monotonic() - before
        event["response"] = text if isinstance(text, str) else repr(text)
        try:
            value = parse_reply(text, start, end, severity)
        except FormatError:
            event["error_kind"] = "format"
            raise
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


def run_dataset(root, target, infer, model, severity=False, already_stamped=False, *,
                backend=None, retry_format_errors=False):
    paths = videos(root)
    target = Path(target)
    if target.suffix != ".json" or target.name.startswith("anno_truth"):
        raise ValueError("use a dedicated predictions JSON path")
    prompts = (SEVERITY_SYSTEM, SEVERITY_USER) if severity else (DETECTION_SYSTEM, DETECTION_USER)
    config, hashes = run_config(paths, Path(root), "homesafe-v3-window", prompts, model=model,
                                severity=severity, already_stamped=already_stamped, backend=backend,
                                fps=FPS, size=list(SIZE), window=WINDOW, stride=STRIDE)
    results = _read(target) if target.exists() else {}
    if not isinstance(results, dict) or set(results) - hashes.keys():
        raise ValueError("checkpoint contains files outside this dataset")
    run_id = None
    for path in paths:
        if path.name in results:
            run_id = check_checkpoint(results[path.name], path, config, hashes, run_id)
    failures = 0
    for path in paths:
        prior = results.get(path.name)
        if skip_attempt(prior, retry_format_errors):
            failures += not prior["complete"]
            continue
        result = new_attempt(prior, config, hashes[path.name], run_id)
        run_id = result["run_id"]
        trace = result["windows"] = []
        try:
            video = Video(path, already_stamped)
            try:
                result.update(ask_video(video, infer, severity, trace))
            finally:
                result["stamp_mode"] = video.stamp_mode
                video.close()
            result["complete"] = True
        except Exception as exc:
            failures += 1
            print(f"{path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            kind = trace[-1].get("error_kind", "decode") if trace else "decode"
            result.update(status="error", error=type(exc).__name__, error_kind=kind)
            if kind == "format":
                result["format_error"] = str(exc)
        results[path.name] = result
        write_json(target, results)
    if failures:
        raise RuntimeError(f"{failures} videos failed in {target}; format retries require --retry-format-errors")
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
    parser.add_argument("--retry-format-errors", action="store_true")
    parser.add_argument("--model-revision", help="identity tag for deployed weights")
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

    run_dataset(args.video_dir, args.output_file or default, infer, model, severity, args.already_stamped,
                backend=dict(kind=kind, endpoint_sha256=digest(args.api_base or default_base),
                             model_path=args.model_path, revision=args.model_revision,
                             temperature=None if closed else 0),
                retry_format_errors=args.retry_format_errors)
