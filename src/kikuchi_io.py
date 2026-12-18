"""I/O for the 1.28 Kikuchi dataset (Zenodo 10.5281/zenodo.25202751).

The FluCam ``.emi`` files have no companion ``.ser``; TIA embedded the 512x512
image directly. We read it as little-endian int32 at a fixed byte offset (2288),
found by matching against the exported TIF (the TIFs are 8-bit display exports
with a burnt-in scale bar and saturated disks, so we prefer the raw EMI).
Tilts (alpha, beta) are parsed from the file name in units of 0.01 deg.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np

_CANDIDATES = [
    "/content/data/1.28/extracted/Hackathon Files",  # Colab (see fetch_data.py)
    os.path.join(os.path.dirname(__file__), "..", "data", "extracted", "Hackathon Files"),
]
DEFAULT_ROOT = os.environ.get("KIKUCHI_DATA") or next(
    (p for p in _CANDIDATES if os.path.isdir(p)), _CANDIDATES[0])
EMI_OFFSET = 2288
SHAPE = (512, 512)


@dataclass
class Pattern:
    name: str
    path: str
    image: np.ndarray  # float64 counts, 512x512
    alpha: float | None  # deg
    beta: float | None  # deg
    tags: str  # e.g. "no haadf", "no aperture"

    @property
    def known(self) -> bool:
        return self.alpha is not None


def read_emi(path: str) -> np.ndarray:
    size = os.path.getsize(path)
    if size < EMI_OFFSET + 4 * SHAPE[0] * SHAPE[1]:
        raise ValueError(f"{path}: too small for an embedded 512x512 int32 image")
    with open(path, "rb") as fh:
        buf = fh.read()
    hdr = np.frombuffer(buf, dtype="<i4", count=2, offset=EMI_OFFSET - 8)
    if tuple(hdr) != SHAPE:
        raise ValueError(f"{path}: unexpected dims header {hdr}")
    im = np.frombuffer(buf, dtype="<i4", count=SHAPE[0] * SHAPE[1], offset=EMI_OFFSET)
    return im.reshape(SHAPE).astype(np.float64)


_TILT_RE = re.compile(r"FluCam\s*([+-]?\d+)\s+([+-]?\d+)")


def parse_tilt(fname: str):
    base = os.path.basename(fname)
    if "UNKNOWN" in base.upper():
        return None, None, ""
    if re.search(r"FluCam\s+00\b", base):
        return 0.0, 0.0, ""
    m = _TILT_RE.search(base)
    if not m:
        return None, None, ""
    a, b = int(m.group(1)) / 100.0, int(m.group(2)) / 100.0
    tags = base[m.end():].replace(".emi", "").strip().lower()
    return a, b, tags


def load_all(root: str = DEFAULT_ROOT) -> list[Pattern]:
    files = sorted(glob.glob(os.path.join(root, "*FluCam*.emi")))
    files += sorted(glob.glob(os.path.join(root, "Unknown", "*FluCam*.emi")))
    out = []
    for f in files:
        a, b, tags = parse_tilt(f)
        out.append(Pattern(os.path.basename(f).replace(".emi", ""), f, read_emi(f), a, b, tags))
    return out


if __name__ == "__main__":
    for p in load_all():
        print(f"{p.name:45s} a={p.alpha} b={p.beta} tags='{p.tags}' max={p.image.max():.0f} sum={p.image.sum():.3g}")
