"""HomeSafe-Bench open inference entry point."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from homesafe_client import main as run_client


def main():
    run_client("open")


if __name__ == "__main__":
    main()
