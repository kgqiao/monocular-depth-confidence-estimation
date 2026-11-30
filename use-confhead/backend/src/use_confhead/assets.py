"""Downloads into the app data folder: the depth weights, head checkpoints, and LUT files."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from confhead.hub import REPO_ID
from huggingface_hub import HfApi, hf_hub_download

from . import luts
from .paths import DA2_DIR, HEAD_DIR, LUT_DIR

DA2_REPOS = {
    "vits": "depth-anything/Depth-Anything-V2-Small",
    "vitb": "depth-anything/Depth-Anything-V2-Base",
    "vitl": "depth-anything/Depth-Anything-V2-Large",
}
HEAD_FILES = ("best.pt", "config.json", "history.json")
DEFAULT_RUN = "m1-features-only"
LUT_LISTING = "https://api.github.com/repos/fiji/fiji/contents/luts"
LUT_RAW = "https://raw.githubusercontent.com/fiji/fiji/master/luts/"
USER_AGENT = "use-confhead"


def da2_path(encoder: str) -> Path:
    return DA2_DIR / f"depth_anything_v2_{encoder}.pth"


def fetch_da2(encoder: str = "vitb") -> Path:
    if encoder not in DA2_REPOS:
        raise ValueError(f"encoder {encoder!r}: use one of {', '.join(DA2_REPOS)}")
    DA2_DIR.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(DA2_REPOS[encoder], da2_path(encoder).name, local_dir=DA2_DIR))


def remote_runs(repo_id: str = REPO_ID, revision: str | None = None) -> list[str]:
    """The run folders of the repository that hold a best.pt."""
    files = HfApi().list_repo_files(repo_id, revision=revision)
    return sorted(f.rsplit("/", 1)[0] for f in files if f.endswith("/best.pt") and f.count("/") == 1)


def fetch_head(run: str, repo_id: str = REPO_ID, revision: str | None = None) -> Path:
    """Download best.pt, config.json, and history.json of one run; the path of best.pt."""
    HEAD_DIR.mkdir(parents=True, exist_ok=True)
    for name in HEAD_FILES:
        hf_hub_download(repo_id, f"{run}/{name}", revision=revision, local_dir=HEAD_DIR)
    return HEAD_DIR / run / "best.pt"


@dataclass
class LocalRun:
    name: str
    path: Path
    config: dict | None  # None when the run folder has no config.json


def local_runs() -> list[LocalRun]:
    """Every folder of the checkpoint folder that holds a best.pt."""
    runs = []
    for best in sorted(HEAD_DIR.glob("*/best.pt")):
        config = best.with_name("config.json")
        runs.append(LocalRun(best.parent.name, best, json.loads(config.read_text()) if config.is_file() else None))
    return runs


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def fetch_luts() -> tuple[list[str], dict[str, str]]:
    """Download the `.lut` files of Fiji; the names written, and the error of each file ImageJ could not read."""
    LUT_DIR.mkdir(parents=True, exist_ok=True)
    names = [e["name"] for e in json.loads(_get(LUT_LISTING)) if e["type"] == "file" and e["name"].endswith(".lut")]
    written, errors = [], {}
    for name in names:
        raw = _get(LUT_RAW + quote(name))
        try:
            luts.parse(raw)
        except ValueError as e:
            errors[name] = str(e)
            continue
        (LUT_DIR / name).write_bytes(raw)
        written.append(name)
    return written, errors
