"""Score a detection result file from the test directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homesafe_scoring import evaluate as _evaluate, get_mapping_key, main

GT_FILE_PATH = Path(__file__).resolve().with_name("anno_truth.json")
PRED_FILE_PATH = "results_streaming_detection_qwen3-omni-30B-A3B-instruct.json"


def evaluate():
    """Keep the original callable for scripts that set the two path globals."""
    return _evaluate(GT_FILE_PATH, PRED_FILE_PATH)


if __name__ == "__main__":
    main(GT_FILE_PATH)
