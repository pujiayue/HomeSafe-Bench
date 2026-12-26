"""Keep the original two positional arguments and use the common scorer."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homesafe_scoring import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt")
    parser.add_argument("pred")
    args = parser.parse_args()
    evaluate(args.gt, args.pred)
