"""A feature located on a decimated read belongs at the CENTRE of its source block.

``SubImage.to_global`` returns the first source pixel of the block behind a decimated pixel. Used
for a fitted line that places it half a block low and half a block left; on a tilted line the
column half block becomes a row error of slope times half a block.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from hipp.image import SubImage

W, H, S = 2000, 800, 10


def _line_tif(path: Path, slope: float) -> None:
    """Dark image with one bright line 10 rows thick whose centre row is 300 + slope * column."""
    rows = np.arange(H)[:, None]
    centre = 300.0 + slope * (np.arange(W, dtype=float)[None, :] + 0.0)
    img = np.where(np.abs(rows - centre) <= 5.0, 220, 12).astype(np.uint8)
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint8") as dst:
        dst.write(img, 1)


def _sub(path: Path) -> SubImage:
    with rasterio.open(path) as src:
        return SubImage(src, Window(0, 0, W, H), out_shape=(1, H // S, W // S), resampling=Resampling.average)


def test_block_centre_and_its_inverse(tmp_path: Path) -> None:
    p = tmp_path / "flat.tif"
    _line_tif(p, 0.0)
    sub = _sub(p)
    pts = np.array([[0.0, 0.0], [7.0, 3.0], [199.0, 79.0]])
    g = sub.to_global_center(pts)
    assert np.allclose(g, pts * S + (S - 1) / 2.0)                 # mean index of the S source pixels
    assert np.allclose(sub.to_local_center(g), pts)
    assert np.allclose(g - sub.to_global(pts), (S - 1) / 2.0)      # what to_global leaves out


def test_a_tilted_line_is_recovered_at_its_true_rows(tmp_path: Path) -> None:
    slope = 0.05                                                    # rows per column
    p = tmp_path / "tilt.tif"
    _line_tif(p, slope)
    sub = _sub(p)
    band = sub.band.astype(float)
    cols = np.arange(band.shape[1], dtype=float)
    # intensity-weighted row of the line in every decimated column
    w = np.clip(band - 12.0, 0.0, None)
    rows = (w * np.arange(band.shape[0])[:, None]).sum(axis=0) / w.sum(axis=0)
    local = np.column_stack([cols, rows])
    truth = lambda x: 300.0 + slope * x                             # noqa: E731
    gc = sub.to_global_center(local)
    g0 = sub.to_global(local)
    assert np.abs(gc[:, 1] - truth(gc[:, 0])).max() < 0.6           # centre convention: on the line
    err0 = np.median(g0[:, 1] - truth(g0[:, 0]))
    assert abs(err0 - (-(S - 1) / 2.0 + slope * (S - 1) / 2.0)) < 0.3   # first-pixel convention: low and left
