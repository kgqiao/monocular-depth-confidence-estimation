"""Where the app data is: `use-confhead/appdata`, or $USE_CONFHEAD_APPDATA."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
APPDATA = Path(os.environ.get("USE_CONFHEAD_APPDATA") or PROJECT / "appdata").expanduser()
DA2_DIR = APPDATA / "da2_checkpoints"
HEAD_DIR = APPDATA / "confhead_checkpoints"
VIDEO_DIR = APPDATA / "video_sources"
LUT_DIR = APPDATA / "luts"
FRONTEND_DIST = PROJECT / "frontend" / "dist"

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
