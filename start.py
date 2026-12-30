"""One-command launcher for Golden 30.

Checks that the required packages are installed, installs any that are missing,
sets the port to 3000, and starts the app.

Run with:  python start.py
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = "3000"

# Import name for each package listed in requirements.txt.
PACKAGES = {
    "flask": "flask",
    "python-dotenv": "dotenv",
    "requests": "requests",
    "yt-dlp": "yt_dlp",
    "imageio-ffmpeg": "imageio_ffmpeg",
    "faster-whisper": "faster_whisper",
    "av": "av",
}


def missing_packages() -> list[str]:
    return [name for name, module in PACKAGES.items() if importlib.util.find_spec(module) is None]


def main() -> int:
    missing = missing_packages()
    if missing:
        print(f"Missing packages: {', '.join(missing)}")
        print("Installing requirements...")
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
        if result.returncode != 0:
            print("Could not install the required packages. Check your internet connection and try again.")
            return result.returncode

    env = os.environ.copy()
    env["PORT"] = PORT
    try:
        return subprocess.call([sys.executable, str(ROOT / "app.py")], cwd=ROOT, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
