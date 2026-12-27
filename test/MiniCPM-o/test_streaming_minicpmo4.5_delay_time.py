"""Local 4.5 windowed detection and timing entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from client_test import run_local as main


if __name__ == "__main__":
    main("4.5")
