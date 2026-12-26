"""Exercise real client JSON writers without a server, GPU or model downloads."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from homesafe_client import parse_reply
from homesafe_scoring import score
from homesafe_local import omni_backend

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = [
    ("client_test.py", ["--model_path", "mock", "--output_dir", "."]),
    ("client_closed_source.py", ["--model", "mock", "--api_key", "offline"]),
    ("client_test_qwen3.py", []),
]


def response(verdict):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=f"Part 1: 3 objects.\nPart 2: [Verdict] {verdict}"))])


class ClientIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.folder)
        self.api = MagicMock()
        self.request = self.api.chat.completions.create
        self.video = MagicMock(duration=2.0, stamp_mode="raw")
        self.video.at.side_effect = lambda t: MagicMock() if t < 2 else None

    def invoke(self, script, extra):
        module = SimpleNamespace(OpenAI=lambda **kw: self.api)
        args = [script, "--video_dir", str(self.folder), *extra]
        with patch.dict(sys.modules, {"openai": module}), patch.object(sys, "argv", args), \
                patch("homesafe_client.Video", return_value=self.video), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            runpy.run_path(str(ROOT / "test" / script), run_name="__main__")

    def test_client_files_score_identically(self):
        for name in ["1_C2_L2_D3.mp4", "2_C3_L3_D3.mp4"]:
            (self.folder / name).touch()
        for script, extra in CLIENTS:
            with self.subTest(script=script):
                self.request.side_effect = [response("2"), response("Safe")]
                self.invoke(script, extra)
                messages = self.request.call_args.kwargs["messages"]
                self.assertIn("0.0s to 2.0s", messages[0]["content"])
                self.assertEqual(len(messages[1]["content"]), 21)
                path, = self.folder.glob("*.json")
                result = score(ROOT / "anno_truth.json", path)
                self.assertEqual((result["red"], result["green"], result["premature"]), (1, 1, 1))
                path.unlink()

    def test_timeout_is_retryable_and_not_safe(self):
        (self.folder / "1_C2_L2_D3.mp4").touch()
        for script, extra in CLIENTS:
            with self.subTest(script=script):
                self.request.side_effect = [TimeoutError("offline"), response("Safe")]
                with self.assertRaises(RuntimeError):
                    self.invoke(script, extra)
                path, = self.folder.glob("*.json")
                row = json.loads(path.read_text())["1_C2_L2_D3.mp4"]
                self.assertFalse(row["complete"])
                self.assertNotIn("result", row)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    score(ROOT / "anno_truth.json", path)
                self.invoke(script, extra)
                self.assertEqual(score(ROOT / "anno_truth.json", path)["green"], 1)
                path.unlink()

    def test_severity_reads_only_final_sections(self):
        self.assertEqual(parse_reply("Part 1: not dangerous\n[Verdict] Safe\n[Severity] None", 0, 2, True), 0)
        self.assertEqual(parse_reply("Part 1: fire\n[Verdict] Dangerous\nPart 3: [Severity] L4", 0, 2, True), 4)
        for bad in ["Part 2: 3", "reasoning 1.3", "[Verdict] Unsafe", "[Verdict] -1", ""]:
            with self.assertRaises(ValueError):
                parse_reply(bad, 0, 2)
        self.assertEqual(parse_reply("Part 1: impact\n[Verdict] 0", 0, 2), 0)

    def test_omni_request_contains_images(self):
        llm = MagicMock()
        llm.chat.return_value[0].outputs[0].text = "ok"
        module = SimpleNamespace(LLM=lambda **kw: llm, SamplingParams=MagicMock())
        with patch.dict(sys.modules, {"vllm": module}):
            infer = omni_backend(SimpleNamespace(model_path="mock", tp=1))
            self.assertEqual(infer("system", "prompt", [MagicMock()] * 20), "ok")
        content = llm.chat.call_args.args[0][1]["content"]
        self.assertEqual([x["type"] for x in content], ["text"] + ["image_url"] * 20)
