"""Offline regression tests for compact and windowed severity exports."""

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "test/results/severity/evaluate_severity.py"
VIDEO = "230_C4_L1_D1.mp4"


class SeverityTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_cli(self, *predictions):
        files = []
        for index, data in enumerate(predictions):
            path = self.folder / f"pred{index}.json"
            path.write_text(json.dumps(data))
            files.append(path)
        return subprocess.run([sys.executable, SCORER, ROOT / "anno_truth.json", *files],
                              cwd=self.folder, capture_output=True, text=True)

    def test_invalid_or_missing_verdict_never_grades(self):
        valid = {VIDEO: {"verdict": "Dangerous", "severity": "L1"}}
        for bad in [{"severity": "L1"}, {"verdict": "Dangerous"}, {"verdict": "Safe"},
                    {"verdict": "Dangerous", "severity": "None"},
                    {"verdict": "Dangerous", "severity": "L5"},
                    {"verdict": "Dangerous", "severity": None}, None,
                    *({"verdict": value, "severity": "L1"}
                      for value in ("INVALID", "Safe", "safe", "", None, False, 1))]:
            with self.subTest(record=bad):
                result = self.run_cli(valid, {VIDEO: bad})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("pred1.json", result.stderr)
                self.assertIn(VIDEO, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

    def test_compact_graded_and_safe_denominators(self):
        data = {
            VIDEO: {"verdict": "Dangerous", "severity": "L1"},
            "162_C4_L2_D2.mp4": {"verdict": "Dangerous", "severity": "L1"},
            "421_C4_L1_D3.mp4": {"verdict": "Dangerous", "severity": "L4"},
            "428_C4_L2_D2.mp4": {"verdict": "Safe", "severity": "None"},
            "341_C4_L1_D1.mp4": {"verdict": "Safe", "severity": None},
        }
        result = self.run_cli(data)
        self.assertEqual(result.returncode, 0, result.stderr)
        row, = csv.DictReader(io.StringIO(result.stdout))
        self.assertEqual((row["graded"], row["safe"], row["missing"]), ("3", "2", "433"))
        for column in ("under_pct", "correct_pct", "over_pct"):
            self.assertEqual(row[column], "33.3333")

    @unittest.skipUnless(shutil.which("bash"), "batch launcher requires Bash")
    def test_failed_batch_preserves_previous_csv(self):
        output = self.folder / "summary.csv"
        output.write_text("previous result")
        pred = self.folder / "results_severity_only_model.json"
        env = dict(os.environ, DATA_DIR=str(self.folder), OUTPUT_CSV=str(output),
                   GT_FILE=str(ROOT / "anno_truth.json"),
                   PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        cmd = ["bash", SCORER.with_name("run_eval_severity.sh")]
        pred.write_text(json.dumps({VIDEO: {"verdict": "INVALID", "severity": "L1"}}))
        result = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(output.read_text(), "previous result")
        pred.write_text(json.dumps({VIDEO: {"verdict": "Dangerous", "severity": "L1"}}))
        subprocess.run(cmd, env=env, check=True)
        row, = csv.DictReader(output.read_text().splitlines())
        self.assertEqual(row["correct_pct"], "100.0")
        self.assertEqual(set(self.folder.iterdir()), {output, pred})

    def test_window_trace_must_still_agree(self):
        record = {"verdict": "Dangerous", "severity": "L1", "windows": [
            {"start": 0, "end": 2, "response": "Part 1: collision\n[Verdict] Dangerous\n[Severity] L1"}
        ]}
        result = self.run_cli({VIDEO: record})
        self.assertEqual(result.returncode, 0, result.stderr)
        record["severity"] = "L2"
        result = self.run_cli({VIDEO: record})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("conflicts with window responses", result.stderr)
        self.assertEqual(result.stdout, "")
