"""Local omni windowed detection and timing entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from homesafe_local import main


if __name__ == "__main__":
    main("omni")
