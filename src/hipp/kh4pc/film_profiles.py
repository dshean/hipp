"""
Copyright (c) 2026 HIPP developers
Description: one bounded-memory pass over a merged panoramic frame scan that stores every
    statistic the frame-limit detectors need, so the detectors themselves never read the
    raster and can be developed, tested and scored from the stored profiles alone.

Stored per frame (``FilmProfiles``):

- ``row_med`` / ``row_std`` / ``row_max``: for each block of ``block`` columns, one value per
  raster ROW (full row resolution). The median across a block keeps what is continuous along
  the film (format edges, longitudinal traces, film edges) and drops what is short (dots,
  dashes, dust); the maximum keeps the short marks.
- ``col_mean`` / ``col_max``: for each band of ``band_rows`` rows, one value per ``cell_cols``
  columns (the along-film view: exposure ends, end tabs, auxiliary exposures).
- ``dec8``: the 8 x 8 average of the raster, for review figures and for edge shapes that need
  a finer column sampling than a block.
- ``blobs``: small bright blobs on a quiet (flat) background: centroid x, y (raster px),
  area, bounding width, bounding height, peak contrast, background level. Rail-hole images,
  time marks and fiducial dots are in this table; so is dust.

The raster is read in column chunks of the full height; peak memory is a few chunks.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.windows import Window


@dataclass
class FilmProfileParams:
    """Sampling of ``compute_film_profiles``."""

    #: columns per block of the row profiles
    block: int = 256
    #: columns read at a time (a multiple of ``block``)
    chunk: int = 2048
    #: rows per band and columns per cell of the column profiles
    band_rows: int = 32
    cell_cols: int = 4
    #: side of the square opening that removes a blob from its background, px; marks wider
    #: AND taller than this are not blobs
    blob_window: int = 41
    #: a blob pixel stands above the opened background by this many noise sigmas (the noise is
    #: measured on the flat part of each chunk, with a floor of ``noise_floor`` DN)
    blob_sigma: float = 6.0
    noise_floor: float = 1.3
    #: the background is "quiet" where the local standard deviation of the opened image is
    #: below this many noise sigmas
    quiet_sigma: float = 1.5
    #: blob area limits, px
    blob_min_area: int = 6
    blob_max_area: int = 80000


@dataclass
class FilmProfiles:
    """Stored statistics of one merged frame scan (see the module docstring)."""

    height: int
    width: int
    block: int
    band_rows: int
    cell_cols: int
    row_med: NDArray[np.uint8]
    row_std: NDArray[np.floating]
    row_max: NDArray[np.uint8]
    col_mean: NDArray[np.uint8]
    col_max: NDArray[np.uint8]
    dec8: NDArray[np.uint8]
    blobs: NDArray[np.floating]

    @property
    def block_centers(self) -> NDArray[np.floating]:
        """Center column of each row-profile block, raster px."""
        return (np.arange(self.row_med.shape[0]) + 0.5) * self.block

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            rp_med=self.row_med,
            rp_std=self.row_std.astype(np.float16),
            rp_max=self.row_max,
            cp_mean=self.col_mean,
            cp_max=self.col_max,
            dec8=self.dec8,
            cands=self.blobs.astype(np.float32),
            shape=np.array([self.height, self.width]),
            blk=self.block,
            rb=self.band_rows,
            cd=self.cell_cols,
        )

    @classmethod
    def load(cls, path: str | Path) -> "FilmProfiles":
        z = np.load(path)
        h, w = (int(v) for v in z["shape"])
        return cls(
            height=h,
            width=w,
            block=int(z["blk"]),
            band_rows=int(z["rb"]),
            cell_cols=int(z["cd"]),
            row_med=z["rp_med"],
            row_std=z["rp_std"].astype(np.float32),
            row_max=z["rp_max"],
            col_mean=z["cp_mean"],
            col_max=z["cp_max"],
            dec8=z["dec8"],
            blobs=z["cands"].astype(np.float64),
        )


def _blobs_of_chunk(
    a: NDArray[np.uint8], x_off: int, core0: int, core1: int, p: FilmProfileParams
) -> list[tuple[float, float, float, float, float, float, float]]:
    """Bright blobs of one chunk whose centroid column is in [core0, core1) (raster px)."""
    k = np.ones((p.blob_window, p.blob_window), np.uint8)
    op = cv2.morphologyEx(a, cv2.MORPH_OPEN, k)
    th = cv2.subtract(a, op)
    of = op.astype(np.float32)
    m1 = cv2.blur(of, (p.blob_window, p.blob_window))
    m2 = cv2.blur(of * of, (p.blob_window, p.blob_window))
    var = m2 - m1 * m1
    # noise of the flat film: robust spread of the top-hat where the background is flattest
    flat = var <= np.percentile(var[::8, ::8], 25)
    t = th[::4, ::4][flat[::4, ::4]].astype(np.float32)
    sigma = max(p.noise_floor, 1.4826 * float(np.median(np.abs(t - np.median(t))))) if t.size else p.noise_floor
    quiet = var < (p.quiet_sigma * sigma) ** 2
    mask = ((th >= p.blob_sigma * sigma) & quiet).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for q in range(1, n):
        area = int(st[q, cv2.CC_STAT_AREA])
        if area < p.blob_min_area or area > p.blob_max_area:
            continue
        if not (core0 <= cen[q, 0] + x_off < core1):
            continue
        bx, by, bw, bh = (int(v) for v in st[q, :4])
        sub = th[by : by + bh, bx : bx + bw]
        sel = lab[by : by + bh, bx : bx + bw] == q
        yy, xx = np.nonzero(sel)
        wt = sub[sel].astype(np.float64)
        out.append(
            (
                float((xx * wt).sum() / wt.sum() + bx + x_off),
                float((yy * wt).sum() / wt.sum() + by),
                float(area),
                float(bw),
                float(bh),
                float(wt.max()),
                float(op[by + bh // 2, bx + bw // 2]),
            )
        )
    return out


def compute_film_profiles(raster_filepath: str | Path, params: FilmProfileParams | None = None) -> FilmProfiles:
    """Read a single-band 8-bit merged frame scan once and return its ``FilmProfiles``."""
    p = params or FilmProfileParams()
    if p.chunk % p.block:
        raise ValueError("chunk must be a multiple of block")
    ov = 2 * p.blob_window + 14
    with rasterio.open(raster_filepath) as src:
        h, w = int(src.height), int(src.width)
        nblk = w // p.block
        nb, nc = h // p.band_rows, (nblk * p.block) // p.cell_cols
        row_med = np.zeros((nblk, h), np.uint8)
        row_max = np.zeros((nblk, h), np.uint8)
        row_std = np.zeros((nblk, h), np.float32)
        col_mean = np.zeros((nb, nc), np.uint8)
        col_max = np.zeros((nb, nc), np.uint8)
        dec8 = np.zeros((h // 8, (nblk * p.block) // 8), np.uint8)
        blobs: list[tuple[float, float, float, float, float, float, float]] = []
        for x0 in range(0, nblk * p.block, p.chunk):
            cw = min(p.chunk, nblk * p.block - x0)
            xa, xb = max(0, x0 - ov), min(w, x0 + cw + ov)
            a = src.read(1, window=Window(xa, 0, xb - xa, h))
            core = a[:, x0 - xa : x0 - xa + cw]
            for j in range(cw // p.block):
                b = core[:, j * p.block : (j + 1) * p.block]
                i = x0 // p.block + j
                row_med[i] = np.median(b, axis=1)
                row_max[i] = b.max(axis=1)
                row_std[i] = b.std(axis=1)
            c4 = core[: nb * p.band_rows].reshape(nb, p.band_rows, cw // p.cell_cols, p.cell_cols)
            c0 = x0 // p.cell_cols
            col_mean[:, c0 : c0 + cw // p.cell_cols] = c4.mean(axis=(1, 3))
            col_max[:, c0 : c0 + cw // p.cell_cols] = c4.max(axis=(1, 3))
            d = core[: (h // 8) * 8].reshape(h // 8, 8, cw // 8, 8).mean(axis=(1, 3))
            dec8[:, x0 // 8 : x0 // 8 + cw // 8] = d
            blobs.extend(_blobs_of_chunk(a, xa, x0, x0 + cw, p))
    return FilmProfiles(
        height=h,
        width=w,
        block=p.block,
        band_rows=p.band_rows,
        cell_cols=p.cell_cols,
        row_med=row_med,
        row_std=row_std,
        row_max=row_max,
        col_mean=col_mean,
        col_max=col_max,
        dec8=dec8,
        blobs=np.array(blobs, dtype=np.float64).reshape(-1, 7),
    )
