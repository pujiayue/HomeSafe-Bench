"""Exercise decoded public videos through a loopback API with fixed responses."""

import argparse
import asyncio
import base64
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector_dual_brain.dual_brain import run_batch
from detector_dual_brain.evaluate import evaluate
from homesafe_prompts import SLOW_SYSTEM, SEVERITY_SYSTEM
from homesafe_protocol import Video
from homesafe_scoring import score


class ResponseFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = req["messages"]
        frames = messages[1]["content"][1:]
        for block in frames:
            data = base64.b64decode(block["image_url"]["url"].split(",")[1])
            image = Image.open(io.BytesIO(data)).convert("RGB")
            assert image.size == (448, 448)
            crop = np.asarray(image)[:110, :95].astype("int32")
            assert (crop[:, :, 0] - crop[:, :, 1] > 60).sum() > 30
            assert (crop.min(axis=2) > 225).sum() > 50
        system = messages[0]["content"]
        if system == SLOW_SYSTEM:
            self.server.calls["expert"] += 1
            assert len(frames) == 3
            verdict = "**ANALYSIS**: offline fixture\n**VERDICT**: SAFE"
        elif system == SEVERITY_SYSTEM:
            self.server.calls["severity"] += 1
            verdict = "Part 1: [Reasoning] offline fixture\nPart 2: [Verdict] Dangerous\nPart 3: [Severity] L2"
        else:
            self.server.calls["detection"] += 1
            assert "Current monitoring window:" in system and 1 <= len(frames) <= 20
            verdict = "Part 1: [Reasoning] offline fixture\nPart 2: [Verdict] "
            verdict += "2.5" if "1.5s to 3.5s" in system else "Safe"
        data = json.dumps(dict(id="test", object="chat.completion", created=1000, model="mock",
                               choices=[dict(index=0, finish_reason="stop",
                                             message=dict(role="assistant", content=verdict))])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class MockFast:
    def __init__(self, *args):
        pass

    def reset(self):
        self.it = iter(["yellow", "yellow", "red"])

    def analyze_chunk(self, frame):
        return dict(category=next(self.it), reason="fixture")


def command(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def check_stamp(path, expected):
    import cv2
    from homesafe_protocol import prepare_frame

    cap = cv2.VideoCapture(str(path))
    ok, original = cap.read()
    cap.release()
    assert ok
    video = Video(path)
    try:
        processed = video.at(0)
        assert video.stamp_mode == expected, (path, video.stamp_mode, expected)
        reference = prepare_frame(original, 0, already_stamped=expected != "raw")
        np.testing.assert_array_equal(processed, reference)
    finally:
        video.close()


def exercise(folder, urls, sources, expected):
    raw = folder / "DATASETS"
    for video in sources:
        if expected:
            check_stamp(video, expected)
        path = raw / video.stem.split("_")[1] / video.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(video.resolve())
    safe = raw / "safe_cases"
    safe.mkdir()
    (safe / "1.mp4").touch()
    for script, extra in [("client_test", ["--model_path", "mock"]),
                          ("client_closed_source", ["--model", "mock", "--api_key", "fake"]),
                          ("client_test_qwen3", []), ("client_test_severity", ["--model_path", "mock"])]:
        dest = folder / (script + ".json")
        command("test/" + script + ".py", "--api_base", urls, "--video_dir", raw,
                "--output_file", dest, *extra)
        if script == "client_test_severity":
            command("test/results/severity/evaluate_severity.py", "anno_truth.json", dest)
        else:
            for record in json.loads(dest.read_text()).values():
                assert record["stamp_mode"] in ("raw", "drive", "client")
                if expected:
                    assert record["stamp_mode"] == expected
            c = score(ROOT / "anno_truth.json", dest)
            assert c["red"] == c["matched"] == len(sources)
    args = SimpleNamespace(video=None, video_dir=raw, output=folder/"hd", active_fps=5, api_base=urls,
                           already_stamped=False, fast_model="fake", slow_model="mock", device="cpu")
    with patch("detector_dual_brain.dual_brain.FastBrain", MockFast):
        asyncio.run(run_batch(args))
    metrics = evaluate(ROOT / "anno_truth.json", folder / "hd", folder / "results.csv")
    assert metrics["trigger"]["red"] == len(sources)
    command("calculate_latency.py", folder / "client_test.json", folder / "hd")
    for path in (folder / "hd").glob("*.json"):
        record = json.loads(path.read_text())
        if expected:
            assert record["stamp_mode"] == expected
        assert record["stop_info"]["stop_reason"] == "fast_brain_red"
        assert [x["timestamp"] for x in record["logs"] if x["type"] == "fast_brain"] == [0, .2, .4]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+", help="public hazard MP4s of at least 3.5 seconds")
    parser.add_argument("--expect-stamp", choices=["drive", "client", "raw"])
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", 0), ResponseFixture) as server:
        server.calls = Counter()
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                exercise(Path(d), f"http://127.0.0.1:{server.server_port}/v1", args.videos, args.expect_stamp)
        finally:
            server.shutdown()
        print("Local HTTP requests:", server.calls)
        print("Smoke test OK, offline fixture responses only.")
