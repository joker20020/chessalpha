"""Installed entry point. Resolve every runtime asset relative to this bundle."""

import sys
from pathlib import Path

from serpens.__main__ import installed_main

if __name__ == "__main__":
    sys.exit(installed_main(Path(__file__).resolve().parent))
