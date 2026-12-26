"""Offline regressions for provenance, format errors and HD-Guard timing."""

import asyncio
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from calculate_latency import load_measurements
from detector_dual_brain.dual_brain import fast_verdict, run_batch, slow_verdict
from detector_dual_brain.evaluate import stop_times
from homesafe_client import parse_reply, run_dataset
from homesafe_run import FormatError
from homesafe_scoring import parse_prediction, score_data


class Clip:
    duration = .1
    fps = 24
    index = 0
    total_frames = 2
    stamp_mode = "raw"

    def __init__(self, *args):
        pass

    def at(self, t):
        return 0 if t == 0 else None

    def close(self):
        pass


class RunIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "one.mp4"
        self.video.write_bytes(b"original")
        self.target = self.root / "out.json"
        self.gt = {"annotations": [dict(video_name=name, is_valid=True) for name in ("one", "two")]}
        self.infer = MagicMock(return_value="Part 1: clear\nPart 2: [Verdict] Safe")

    def predict(self, **kwargs):
        with patch("homesafe_client.Video", Clip), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            run_dataset(self.root, self.target, self.infer, "mock", **kwargs)
        return json.loads(self.target.read_text())

    def test_retry_keeps_all_attempts_and_raw_text(self):
        self.infer.side_effect = ["[Verdict] 0", "Part 1: why\n[Verdict] 5", self.infer.return_value]
        with self.assertRaises(RuntimeError):
            self.predict()
        with self.assertRaisesRegex(RuntimeError, "retry-format-errors"):
            self.predict()
        with self.assertRaises(RuntimeError):
            self.predict(retry_format_errors=True)
        records = self.predict(retry_format_errors=True)
        row = records["one.mp4"]
        old = row["previous_attempts"]
        self.assertEqual([r["windows"][0]["response"] for r in old],
                         ["[Verdict] 0", "Part 1: why\n[Verdict] 5"])
        self.assertTrue(all(r["error_kind"] == "format" and not r["complete"] for r in old))
        self.assertEqual(score_data(self.gt, records)["format_retries"], 1)
        self.assertEqual(self.predict(), records)
        self.assertEqual(self.infer.call_count, 3)

    def test_timeout_remains_distinct(self):
        self.infer.side_effect = [TimeoutError(), self.infer.return_value]
        with self.assertRaises(RuntimeError):
            self.predict()
        records = self.predict()
        self.assertEqual(records["one.mp4"]["previous_attempts"][0]["error_kind"], "inference")
        self.assertEqual(score_data(self.gt, records)["format_retries"], 0)

    def test_different_input_prompt_or_backend_refuses_resume(self):
        self.predict()
        before = self.target.read_bytes()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.predict(backend={"revision": "other"})
        with patch("homesafe_client.DETECTION_SYSTEM", "changed"), self.assertRaisesRegex(ValueError, "incompatible"):
            self.predict()
        self.video.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.predict()
        self.assertEqual(self.infer.call_count, 1)
        self.assertEqual(self.target.read_bytes(), before)

    def test_reject_mixed_configs_and_runs_in_score_and_latency(self):
        for left, right in [({"config": {"model": "A"}}, {"config": {"model": "B"}}),
                            ({"run_id": "a"}, {"run_id": "b"}), ({}, {"run_id": "a"})]:
            rows = {"one": dict(is_dangerous=False, **left), "two": dict(is_dangerous=False, **right)}
            with self.assertRaisesRegex(ValueError, "mixed"):
                score_data(self.gt, rows)
            self.target.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "mixed"):
                load_measurements(self.target, rows)

    def test_export_must_match_window_responses(self):
        record = self.predict()["one.mp4"]
        record["windows"][0]["response"] = "Part 1: fire\n[Verdict] 0"
        with self.assertRaisesRegex(ValueError, "window responses"):
            parse_prediction(record)

    def test_verdict_conflicts(self):
        for record in [dict(result="[Verdict] 5.0", timestamp=1.0),
                       dict(result="Part 2: 0", timestamps=[1]),
                       dict(is_dangerous=False, timestamp=0),
                       dict(result="**[Verdict]** 0", is_dangerous=False),
                       dict(result="[Verdict] Safe", status="red"),
                       dict(result="[Verdict] 3\n[Verdict] 2", timestamp=2),
                       dict(result="[Verdict] invalid", timestamp=2)]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_prediction(record)
        self.assertEqual(parse_prediction(dict(result="[Verdict] 0.0", timestamp=0)), ("red", 0))

    def test_missing_or_ambiguous_explanations(self):
        for text in ["[Verdict] 1.1", "Part 1: [Reasoning]\nPart 2: Safe",
                     "Part 1: scene\nPart 2: Safe\n[Verdict] 1"]:
            with self.assertRaises(FormatError):
                parse_reply(text, 0, 2)
        for text in ["VERDICT: DANGER", "ANALYSIS: \nVERDICT: SAFE",
                     "ANALYSIS: test\nVERDICT: SAFE\nVERDICT: DANGER"]:
            with self.assertRaises(FormatError):
                slow_verdict(text)
        for text in ['{"category":"red"}', '{"category":"red","category":"green","reason":"x"}', "[]"]:
            with self.assertRaises(FormatError):
                fast_verdict(text)

    def test_hd_failed_raw_outputs_then_red(self):
        args = SimpleNamespace(video=self.video, output=self.target, active_fps=5, device="cpu",
                               fast_model="a", slow_model="b", api_base="mock", already_stamped=False)
        fast = MagicMock()
        fast.analyze_chunk.side_effect = ["not JSON", '{"category":"yellow","reason":"close"}',
                                          '{"category":"red","reason":"collision"}']
        slow = SimpleNamespace(deep_reason=AsyncMock(return_value="VERDICT: DANGER"))
        api = SimpleNamespace(AsyncOpenAI=MagicMock())
        with patch.dict(sys.modules, {"openai": api}), patch("detector_dual_brain.dual_brain.Video", Clip), \
                patch("detector_dual_brain.dual_brain.FastBrain", return_value=fast), \
                patch("detector_dual_brain.dual_brain.SlowBrain", return_value=slow), redirect_stderr(io.StringIO()):
            for retry in (False, True):
                args.retry_format_errors = retry
                with self.assertRaises(RuntimeError):
                    asyncio.run(run_batch(args))
            asyncio.run(run_batch(args))
            row = json.loads(self.target.read_text())
            a, b = row["previous_attempts"]
            self.assertEqual(a["logs"][0]["response"], "not JSON")
            self.assertEqual(b["logs"][-1]["verdict_text"], "VERDICT: DANGER")
            self.assertEqual((a["error_kind"], b["error_kind"]), ("format", "format"))
            self.assertEqual(stop_times(row)[:2], ("fast_brain_red", 0))
            self.video.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "incompatible"):
                asyncio.run(run_batch(args))

    def test_off_grid_sample_is_rejected_for_new_replays(self):
        stop = dict(stop_reason="slow_brain_confirmed", trigger_timestamp=2.1, sample_timestamp=2.1,
                    trigger_elapsed=2.25, decision_time=3.1, actual_stop_time=3.2, source_frame=50,
                    source_time=50 / 24)
        record = dict(source_fps=24, stop_info=stop, run_return_time=3.5)
        self.assertEqual(stop_times(record)[1], 2.1)
        record["config"] = {"protocol": "homesafe-v3-hd", "active_fps": 5}
        with self.assertRaisesRegex(ValueError, "off-grid"):
            stop_times(record)
        record["config"]["active_fps"] = 10
        self.assertEqual(stop_times(record)[1], 2.1)

    def test_clocks_and_source_frame(self):
        stop = dict(stop_reason="slow_brain_confirmed", trigger_timestamp=.2, sample_timestamp=.2,
                    trigger_elapsed=.25, decision_time=.31, actual_stop_time=.32, source_frame=4,
                    source_time=4 / 24)
        record = dict(source_fps=24, stop_info=stop, run_return_time=.5)
        self.assertAlmostEqual(stop_times(record)[3], .12)
        for key, val in [("trigger_elapsed", .1), ("decision_time", .5), ("source_frame", 5),
                         ("danger_timestamp", .3), ("source_time", .2)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                stop_times(dict(record, stop_info=dict(stop, **{key: val})))
