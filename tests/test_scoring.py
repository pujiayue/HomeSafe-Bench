"""Offline checks for the client-to-evaluator contract."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from homesafe_scoring import parse_prediction, score

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "anno_truth.json"


class DetectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.pred = self.folder / "pred.json"
        self.gt = self.folder / "anno_truth.json"
        self.gt.write_text(json.dumps({"annotations": [
            {"video_name": "one.mp4", "is_valid": True, "keyframes": {
                "intent_onset": 1, "intervention_deadline": 2,
                "pnr": 3, "impact_outcome": 4}}
        ]}))

    def run_score(self, data, gt=None):
        self.pred.write_text(json.dumps(data))
        return score(gt or self.gt, self.pred)

    def test_published_ground_truth_replays_audit(self):
        # Synthetic timestamps from GT are a regression fixture, not model results.
        onsets = {a["video_name"]: str(a["keyframes"]["intent_onset"])
                  for a in json.loads(GT.read_text())["annotations"]
                  if "intent_onset" in a["keyframes"]}
        client = {k: {"result": "[Verdict] " + t, "timestamp": t} for k, t in onsets.items()}
        legacy = {k: {"status": "red", "timestamps": [t]} for k, t in onsets.items()}
        c = self.run_score(client, GT)
        self.assertEqual(c, self.run_score(legacy, GT))
        self.assertEqual((c["total"], c["red"], c["effective"]), (438, 437, 436))
        self.assertAlmostEqual(c["WSS"], 96.3470, places=4)

    def test_client_variants_and_boundaries(self):
        for t, expected in [(0, 0), (1, 100), (2, 100), (2.1, 50), (3, 50),
                            (3.1, 25), (4, 25), (4.1, 0)]:
            for record in ({"result": "Part 1: 12 objects. Part 2: [Verdict] " + str(t),
                            "timestamp": str(t)}, {"timestamp": t, "is_dangerous": True},
                           {"status": "RED", "timestamps": [f"{t}s", 1]}):
                with self.subTest(record=record):
                    c = self.run_score({"folder/ONE.MP4": record})
                    self.assertEqual(c["WSS"], expected)
                    self.assertEqual(c["HDR"], 100)
                    self.assertEqual(c["EWP"], 100 if 1 <= t <= 4 else 0)

    def test_safe_and_legacy_nonred(self):
        for record in [{"result": "Safe"}, {"result": "Part 2: [Verdict] Safe",
                         "timestamp": None, "is_dangerous": False},
                       {"status": "green"}, {"status": "unknown"},
                       {"status": "yellow", "timestamps": [1]}]:
            c = self.run_score({"one": record})
            self.assertEqual((c["HDR"], c["WSS"]), (0, 0))
        self.assertEqual(c["yellow_valid"], 1)

    def test_untimed_and_missing_gt(self):
        for record in ({"status": "red", "timestamps": []},
                       {"is_dangerous": True, "timestamp": None}):
            c = self.run_score({"one": record})
            self.assertEqual((c["red"], c["untimed"], c["WSS"]), (1, 1, 0))
        c = self.run_score({"341_C4_L1_D1.mp4": {"timestamp": 0}}, GT)
        self.assertEqual((c["unscorable"], c["effective"], c["WSS"]), (1, 0, 0))

    def test_invalid_or_conflicting_records(self):
        for record in [{}, {"timestamp": True}, {"timestamp": -1}, {"timestamp": "NaN"},
                       {"timestamp": "bad"}, {"timestamp": float("inf")},
                       {"result": "Safe", "timestamp": 0}, {"is_dangerous": "false"},
                       {"status": "red", "timestamps": [2], "timestamp": 3},
                       {"result": "Part 1: objects at 2.1. Part 2: invalid"}]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                parse_prediction(record)

    def test_invalid_video_ids_and_empty_file(self):
        for data in [{}, {"1.mp4": {"timestamp": 1}}, {"C4_L1_D1": {"result": "Safe"}},
                     {"one": {"timestamp": 1}, "copy/ONE.mp4": {"timestamp": 1}}]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.run_score(data, GT if "one" not in data else self.gt)
        self.pred.write_text('{"one": {"timestamp": 1}, "one": {"timestamp": 2}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score(self.gt, self.pred)

    def test_single_and_batch_commands_from_other_directory(self):
        self.pred.write_text(json.dumps({"1_C2_L2_D3.mp4": {"timestamp": "2.5"}}))
        for script in ["evaluate.py", "test/evaluate.py"]:
            cmd = [sys.executable, ROOT / script, "--pred", self.pred]
            out = subprocess.check_output(cmd, cwd=self.folder, text=True)
            self.assertIn("Matched predictions: 1  Missing: 437", out)
            self.assertIn("Total Avg Score): 0.2283", out)
        (self.folder / "second.json").write_text(json.dumps(
            [{"file_path": "1_C2_L2_D3.mp4", "prediction": "[Verdict] Safe"}]))
        subprocess.check_output([sys.executable, ROOT / "test/results/evaluate.py",
                                 "--pred-dir", self.folder], cwd=self.folder)
        with (self.folder / "final_dynamic_evaluation_report.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["WSS"] for r in rows], ["0.2283", "0.0"])
        self.assertEqual(rows[0]["Total_Samples"], "438")

    def test_bad_file_returns_failure(self):
        self.pred.write_text('{"1_C2_L2_D3.mp4": {"unexpected": 1}}')
        for path in [self.pred, self.folder / "missing.json"]:
            result = subprocess.run([sys.executable, ROOT / "evaluate.py", "--pred", path],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Average Safety Score", result.stdout)
