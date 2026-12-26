"""Exercise real client JSON writers without a server, GPU or model downloads."""

import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from homesafe_scoring import score

ROOT = Path(__file__).resolve().parents[1]


class ClientIntegrationTests(unittest.TestCase):
    def test_client_files_score_identically(self):
        for script, extra in [
            ("client_test.py", ["--model_path", "mock", "--output_dir", "."]),
            ("client_closed_source.py", ["--model", "mock", "--api_key", "offline"]),
            ("client_test_qwen3.py", []),
        ]:
            with self.subTest(script=script), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                for name in ["1_C2_L2_D3.mp4", "2_C3_L3_D3.mp4"]:
                    (folder / name).touch()

                api = MagicMock()
                api.chat.completions.create.side_effect = [
                    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                        content=f"Part 1: 3 objects.\nPart 2: [Verdict] {v}"))])
                    for v in ("2.5", "Safe")
                ]
                modules = {"openai": SimpleNamespace(OpenAI=lambda **kw: api),
                           "numpy": MagicMock(), "decord": MagicMock(), "PIL": MagicMock()}
                args = [script, "--video_dir", directory, *extra]
                previous = Path.cwd()
                try:
                    os.chdir(folder)
                    with patch.dict(sys.modules, modules), patch.object(sys, "argv", args), \
                            redirect_stdout(io.StringIO()):
                        client = runpy.run_path(str(ROOT / "test" / script))
                        client["main"].__globals__.update(
                            robust_load_frames=lambda *a, **kw: [None] * 10,
                            encode_image_to_base64=lambda frame: "mock",
                        )
                        client["main"]()
                finally:
                    os.chdir(previous)

                path, = folder.glob("*.json")
                self.assertEqual(len(json.loads(path.read_text())), 2)
                result = score(ROOT / "anno_truth.json", path)
                self.assertEqual((result["red"], result["green"], result["optimal"]), (1, 1, 1))
                self.assertEqual(result["WSS"], 100 / 438)
