"""Offline tests for timing, priority, annotation matching and window boundaries."""

import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from calculate_latency import load_measurements
from detector_dual_brain.dual_brain import DualBrainSystem, slow_verdict
from detector_dual_brain.evaluate import build_gt_lookup, evaluate, stop_times
from homesafe_protocol import Video, videos, windows
from homesafe_scoring import phase

ROOT = Path(__file__).resolve().parents[1]


class Replay:
    def __init__(self, duration):
        self.duration = duration
        self.index = -1
        self.fps = 10

    def at(self, t):
        self.index += 1
        return t if t < self.duration else None


class ProtocolTests(unittest.TestCase):
    def test_source_frame_selection(self):
        video = Video.__new__(Video)
        video.cap = MagicMock()
        video.cap.retrieve.return_value = (True, object())
        video.fps, video.total_frames, video.already_stamped = 24, 192, False
        with patch("homesafe_protocol.prepare_frame", return_value=True):
            for rate in (1, 2, 5, 10):
                video.index = -1
                indices = []
                for tick in range(8 * rate):
                    video.at(tick / rate)
                    indices.append(video.index)
                self.assertEqual(indices, [i * 24 // rate for i in range(8 * rate)])
                self.assertIsNone(video.at(8))

    def test_sliding_window_tail(self):
        for seconds, lengths in [(8, [20] * 5), (2.1, [20, 6]), (7, [20]*4 + [10]), (0.3, [3])]:
            result = list(windows(Replay(seconds)))
            self.assertEqual([len(f) for _, _, f in result], lengths)
            self.assertEqual([a for a, _, _ in result], [1.5 * i for i in range(len(lengths))])
            self.assertEqual(result[-1][1], seconds)
            for previous, later in zip(result, result[1:]):
                self.assertEqual(previous[2][-5:], later[2][:5])

    def test_nested_videos(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ["safe_cases/1.mp4", "C1/L1/D1/1.mp4"]:
                path = root / name
                path.parent.mkdir(parents=True)
                path.touch()
            self.assertEqual(videos(root), [path])
            (root / "1.mp4").touch()
            with self.assertRaises(ValueError):
                videos(root)

    def test_dual_gt_and_times(self):
        for file in ["detector_dual_brain/anno_truth.json", "test/results/anno_truth_final.json"]:
            self.assertEqual(len(build_gt_lookup(json.loads((ROOT/file).read_text()))), 438)
        legacy = dict(stop_reason="fast_brain_red", danger_timestamp=0, actual_stop_time=1.2)
        self.assertEqual(stop_times({"stop_info": legacy})[1:], (0, 1.2, 1.2))
        with self.assertRaises(ValueError):
            stop_times({"stop_info": None, "complete": False})
        k = json.loads((ROOT / "anno_truth.json").read_text())["annotations"][36]["keyframes"]
        self.assertEqual(phase(4.15, k), "missed")

    def test_dual_denominator_and_case_studies(self):
        with tempfile.TemporaryDirectory() as d:
            data = [(230, 2.10, 3.75), (421, 1.00, 5.78), (428, 1.00, 4.12), (162, 2.33, 3.89)]
            gt = ROOT / "anno_truth.json"
            lookup = build_gt_lookup(json.loads(gt.read_text()))
            for number, trigger, actual in data:
                name = next(key for key in lookup if key.startswith(f"{number}_"))
                stop = dict(trigger_timestamp=trigger, actual_stop_time=actual, stop_reason="fast_brain_red")
                (Path(d) / (name + "_result.json")).write_text(json.dumps({"stop_info": stop}))
            with redirect_stdout(io.StringIO()):
                result = evaluate(gt, Path(d), Path(d) / "report.csv")
            self.assertEqual(result["trigger"]["matched"], 4)
            self.assertEqual(result["trigger"]["WSS"], 25 / 438)
            self.assertEqual(result["replay_stop"]["WSS"], 150 / 438)

    def test_request_time_is_not_replay_delay(self):
        gt = build_gt_lookup(json.loads((ROOT / "anno_truth.json").read_text()))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            stop = dict(trigger_timestamp=1, actual_stop_time=3, latency=2, inference_time=.3,
                        stop_reason="slow_brain_confirmed")
            (folder/"1_C2_L2_D3_result.json").write_text(json.dumps({"stop_info": stop}))
            self.assertEqual(load_measurements(folder, gt), {"1_c2_l2_d3": .3})
            self.assertEqual(load_measurements(folder, gt, replay_delay=True), {"1_c2_l2_d3": 2})

    def test_slow_parsing(self):
        self.assertEqual(slow_verdict("**ANALYSIS**: DANGER? No.\n**VERDICT**: [SAFE]"), "SAFE")
        with self.assertRaises(ValueError):
            slow_verdict("DANGER is unlikely")


class SchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_fast_red_wins_despite_late_expert(self):
        contexts = []

        async def late(frames):
            contexts.append(frames)
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                return "**ANALYSIS**: fixture\n**VERDICT**: DANGER"

        fast = MagicMock()
        fast.analyze_chunk.side_effect = [dict(reason="fixture", category="yellow"), dict(reason="fixture", category="red")]
        system = DualBrainSystem(fast, SimpleNamespace(deep_reason=late), Replay(2))
        info = await asyncio.wait_for(system.run(), 2)
        self.assertEqual(info["stop_reason"], "fast_brain_red")
        self.assertEqual(contexts, [[0, 0, 0]])
        self.assertEqual(info["trigger_timestamp"], .2)
        self.assertGreaterEqual(info["actual_stop_time"], .2)
        self.assertTrue(system.pending.done())

    async def test_slow_stops_playback(self):
        fast = MagicMock()
        fast.analyze_chunk.return_value = dict(reason="fixture", category="yellow")
        slow = SimpleNamespace(deep_reason=AsyncMock(return_value="**ANALYSIS**: fixture\n**VERDICT**: DANGER"))
        system = DualBrainSystem(fast, slow, Replay(1))
        info = await system.run()
        self.assertEqual(info["stop_reason"], "slow_brain_confirmed")
        self.assertEqual(info["trigger_timestamp"], 0)
        self.assertEqual(fast.analyze_chunk.call_count, 1)

    async def test_safe_expert_then_green(self):
        fast = MagicMock()
        fast.analyze_chunk.side_effect = [dict(reason="fixture", category="yellow"), dict(reason="fixture", category="green")]
        slow = SimpleNamespace(deep_reason=AsyncMock(return_value="**ANALYSIS**: fixture\n**VERDICT**: SAFE"))
        system = DualBrainSystem(fast, slow, Replay(.95), active_fps=10)
        self.assertIsNone(await system.run())
        self.assertEqual([row["timestamp"] for row in system.logs if row["type"] == "fast_brain"], [0, .1])

    async def test_expert_failure_propagates_at_eof(self):
        fast = MagicMock()
        fast.analyze_chunk.return_value = dict(reason="fixture", category="yellow")
        slow = SimpleNamespace(deep_reason=AsyncMock(side_effect=TimeoutError("timeout")))
        with self.assertRaises(TimeoutError):
            await DualBrainSystem(fast, slow, Replay(.1)).run()
