"""A slice of the real BGL log for the pipeline tests (data/raw/bgl/BGL.log in the repository root)."""
from itertools import islice
from pathlib import Path

import pytest

BGL = Path(__file__).resolve().parents[3] / "data/raw/bgl/BGL.log"


def write_slice(path, lines=300_000):
    if not BGL.exists():
        pytest.skip("needs the real BGL.log")
    with open(BGL, "rb") as src, open(path, "wb") as dst:
        dst.writelines(islice(src, lines))
