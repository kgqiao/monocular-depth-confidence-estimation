"""ImageJ and Fiji lookup tables, each as (256, 3) uint8 RGB.

The built-in tables are ports of ij/plugin/LutLoader.java of ImageJ. The files
in the LUT folder are the `.lut` files that Fiji ships, in any of the three
formats ImageJ reads: 768 raw bytes (256 reds, then greens, then blues), the
same after a 32-byte NIH Image header, or a text table of 256 rows.
"""

from __future__ import annotations

import colorsys
import struct
from pathlib import Path

import numpy as np

NIH_MAGIC = 1229147980  # "ICOL"

_FIRE = (
    (0, 0, 1, 25, 49, 73, 98, 122, 146, 162, 173, 184, 195, 207, 217, 229, 240, 252, 255, 255, 255, 255, 255, 255, 255,
     255, 255, 255, 255, 255, 255, 255),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 35, 57, 79, 101, 117, 133, 147, 161, 175, 190, 205, 219, 234, 248, 255,
     255, 255, 255),
    (0, 61, 96, 130, 165, 192, 220, 227, 210, 181, 151, 122, 93, 64, 35, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 35, 98,
     160, 223, 255),
)
_ICE = (
    (0, 0, 0, 0, 0, 0, 19, 29, 50, 48, 79, 112, 134, 158, 186, 201, 217, 229, 242, 250, 250, 250, 250, 251, 250, 250,
     250, 250, 251, 251, 243, 230),
    (156, 165, 176, 184, 190, 196, 193, 184, 171, 162, 146, 125, 107, 93, 81, 87, 92, 97, 95, 93, 93, 90, 85, 69, 64,
     54, 47, 35, 19, 0, 4, 0),
    (140, 147, 158, 166, 170, 176, 209, 220, 234, 225, 236, 246, 250, 251, 250, 250, 245, 230, 230, 222, 202, 180, 163,
     142, 123, 114, 106, 94, 84, 64, 26, 27),
)


def interpolate(table: np.ndarray) -> np.ndarray:
    """(n, 3) -> (256, 3), as LutLoader.interpolate: linear between entries, truncated to bytes."""
    n = len(table)
    pos = np.arange(256) * (n / 256.0)
    i1 = pos.astype(int)
    i2 = np.minimum(i1 + 1, n - 1)
    frac = (pos - i1)[:, None]
    return ((1.0 - frac) * table[i1] + frac * table[i2]).astype(np.uint8)


def _spectrum() -> np.ndarray:
    return np.array([[round(c * 255) for c in colorsys.hsv_to_rgb(i / 255.0, 1.0, 1.0)] for i in range(256)], np.uint8)


def builtin() -> dict[str, np.ndarray]:
    ramp = np.arange(256, dtype=np.uint8)
    return {
        "Grays": np.stack([ramp, ramp, ramp], axis=1),
        "Fire": interpolate(np.array(_FIRE, dtype=np.float64).T),
        "Ice": interpolate(np.array(_ICE, dtype=np.float64).T),
        "Spectrum": _spectrum(),
    }


def parse(raw: bytes) -> np.ndarray:
    """The table of one LUT file. A ValueError names what is wrong with the file."""
    if len(raw) >= 32 and struct.unpack(">i", raw[:4])[0] == NIH_MAGIC:
        n = struct.unpack(">h", raw[6:8])[0]
        body = raw[32:32 + 3 * n]
        if n < 1 or len(body) < 3 * n:
            raise ValueError(f"NIH Image header names {n} colors, but the file holds {len(raw) - 32} bytes after it")
        table = np.frombuffer(body, np.uint8).reshape(3, n).T
        return table.copy() if n == 256 else interpolate(table.astype(np.float64))
    if len(raw) == 768:
        return np.frombuffer(raw, np.uint8).reshape(3, 256).T.copy()
    return _parse_text(raw)


def _parse_text(raw: bytes) -> np.ndarray:
    try:
        text = raw.decode("ascii").replace("\x1a", "")  # some files end with a DOS end-of-file byte
        lines = [line.replace(",", " ").split() for line in text.splitlines() if line.strip()]
    except UnicodeDecodeError:
        raise ValueError(f"{len(raw)} bytes that are neither a 768-byte table, an NIH Image LUT, nor text") from None
    rows = []
    for fields in lines:
        try:
            rows.append([float(f) for f in fields])
        except ValueError:
            if rows:
                raise ValueError(f"a text row that is not numbers: {' '.join(fields)!r}") from None
    widths = {len(r) for r in rows}
    if len(rows) != 256 or len(widths) != 1 or widths.pop() not in (3, 4):
        raise ValueError(f"a text table of {len(rows)} rows; ImageJ reads 256 rows of 3 or 4 columns")
    table = np.array(rows)
    return table[:, -3:].astype(np.uint8)


def load_folder(folder: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The tables of the `.lut` files of a folder by file stem, and the error of each file that did not parse."""
    tables, errors = {}, {}
    for path in sorted(folder.glob("*.lut"), key=lambda p: p.stem.lower()):
        try:
            tables[path.stem] = parse(path.read_bytes())
        except ValueError as e:
            errors[path.name] = str(e)
    return tables, errors


def all_tables(folder: Path) -> dict[str, np.ndarray]:
    """The built-in tables, then the tables of the folder. A file replaces a built-in table of the same name."""
    tables, _ = load_folder(folder) if folder.is_dir() else ({}, {})
    return {**builtin(), **tables}
