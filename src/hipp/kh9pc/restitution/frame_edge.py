"""
Copyright (c) 2026 HIPP developers
Description: image-frame edge detection for KH-9 PC scans, with no DN constant.

Across the film, from outside inward, a scan shows: mosaic canvas or scanner background
(flat, DN near 0), the unexposed film border (flat, DN anywhere from 0 to 60 depending on
film stock and scan session), then the image (textured, or brighter than the border, for
thousands of rows). Marks, labels and edge glints are short runs inside the border.

A fixed DN threshold finds the image edge only where the border happens to be darker
than the threshold and the image brighter: with a brighter border the first crossing
is the OUTER FILM EDGE, about a thousand rows farther out. Measured on 247 frames of
12 blocks and 8 missions against the collimation line pair (2026-11-29): a DN-20 rule
passed every check (own verdict, frame height within 0.25 % of the block, edge within
54 px of the line shape, frame centre within 54 px of the line-pair centre) on 45 % of
the frames, this module on 90 %; the frame centre passed on all 225 frames with lines,
and the edge sits 50 to 170 px outside each line.

Method (every comparison is local: rows just inside a candidate against rows just
outside it, in the same column block):

1. ``margin_block_stats``: one decimated, block-averaged read of each margin (4 x 4
   averaging suppresses film grain and keeps scene texture), then per block of columns
   and per row the median and the standard deviation across the block.
2. ``transition_candidates``: a row is a border-to-image transition when the rows just
   inside are, over a short AND a long window, either more textured than the rows just
   outside or brighter than them. Several transitions per block are kept, from the
   outside in; the outer film edge is one of them wherever the border is brighter than
   the scanner background. Each is placed where the row median crosses the mean of the
   outside and the inside level (half height of the edge ramp).
3. ``fit_frame_edges``: the image format has one height, so in each block the top and
   bottom transitions that are one frame height apart (within ``pair_tol``) are the
   image edges; the outer film edges are 5 to 12 % farther apart. The two edges are
   parallel, so one RANSAC polynomial is fitted to both (the bottom positions shifted
   by the median separation), and the separation is then re-estimated on the inliers.
   With ``border_return`` on (off by default), a candidate whose inside falls back to its
   own outside level within the long window (``border_return_mask``) is not offered for
   pairing: on a frame shorter than nominal, a mark row outside the top edge can otherwise
   be the pair closest to the frame height.
"""

from dataclasses import dataclass, field

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.enums import Resampling
from rasterio.windows import Window

from hipp.kh9pc.restitution.base import fit_ransac_poly


@dataclass
class FrameEdgeParams:
    """Parameters of the frame-edge detector. Row counts are in DECIMATED rows."""

    #: decimation of the block-averaged read (source px per averaged px, both axes)
    dec: int = 4
    #: averaged columns per column block (block width = dec * block source px)
    block: int = 64
    #: depth of each margin that is searched, in SOURCE rows (capped at half the raster)
    depth_px: int = 6000
    #: rows just outside a candidate (the plateau it is compared with)
    out_rows: int = 40
    #: rows just inside a candidate: the transition must hold over both windows
    short_rows: int = 25
    long_rows: int = 150
    #: rows skipped on each side of the candidate row
    gap_rows: int = 3
    #: texture test: inside spread >= max(tex_ratio * outside, outside + tex_min)
    tex_ratio: float = 3.0
    tex_min: float = 1.5
    #: level test: inside level - outside level >= max(lev_min, lev_noise * outside spread)
    lev_min: float = 8.0
    lev_noise: float = 6.0
    #: the half-height placement is used when inside and outside levels differ by more
    min_contrast: float = 6.0
    #: transitions kept per column block and side, from the outside in
    kmax: int = 4
    #: image-format height in canvas px (7 um): the median over 243 frames of 12 blocks and 8
    #: missions, 1.0098 x the 21771 px collimation-line separation (5th to 95th percentile
    #: 21874 to 22044, full range 21856 to 22074)
    frame_height_px: float = 21984.0
    #: a top / bottom pair is the image when its separation is within this fraction of
    #: ``frame_height_px`` (the outer film edges are 5 to 12 % farther apart)
    pair_tol: float = 0.015
    #: RANSAC polynomial of the joint fit
    degree: int = 2
    residual_px: float = 80.0
    max_trials: int = 1000
    #: fewer paired column blocks than this is no fit
    min_pairs: int = 20
    #: drop, before pairing, a candidate whose inside falls back to its own outside level
    #: (a mark, label or glint in the border, not the start of the image); off by default
    border_return: bool = False
    #: decimated rows inside the long window that must look like the border for the drop
    border_return_rows: int = 8


class ParallelEdgeModel:
    """One side of the joint parallel fit: the shared polynomial plus this side's offset.

    ``predict`` is sklearn-compatible; ``inlier_mask_`` is aligned with the side's points.
    Module-level so fitted strategies stay picklable.
    """

    def __init__(self, shared: object, offset: float, inlier_mask: NDArray[np.bool_]):
        self.shared = shared
        self.offset = float(offset)
        self.inlier_mask_ = inlier_mask

    def predict(self, X: NDArray[np.floating]) -> NDArray[np.floating]:
        x = np.asarray(X, dtype=float).reshape(-1, 1)
        return np.asarray(self.shared.predict(x), dtype=float).ravel() + self.offset  # type: ignore[attr-defined]


@dataclass
class FrameEdgeFit:
    """Result of ``fit_frame_edges``. Coordinates are SOURCE raster px."""

    #: (N, 2) paired transition positions [column, row] per side, N = paired column blocks
    top_points: NDArray[np.floating]
    bottom_points: NDArray[np.floating]
    top_model: ParallelEdgeModel
    bottom_model: ParallelEdgeModel
    #: inliers of the joint fit over ALL column blocks (unpaired blocks count against it)
    top_inlier_ratio: float
    bottom_inlier_ratio: float
    #: bottom - top of the two parallel curves, source px
    separation_px: float
    #: fraction of column blocks with a top / bottom pair at the frame height
    paired_fraction: float
    n_blocks: int
    #: mean number of transitions kept per column block (top, bottom)
    candidates_per_block: tuple[float, float] = field(default=(0.0, 0.0))
    #: column blocks (top, bottom) where ``border_return`` dropped at least one candidate
    border_return_blocks: tuple[int, int] = field(default=(0, 0))


def margin_block_stats(
    src: rasterio.DatasetReader, left: int, right: int, params: FrameEdgeParams
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating], int, int]:
    """Block statistics of both margins between the exposure's left and right columns.

    Returns ``(med, sd, xc, depth, n_blocks)``: ``med`` and ``sd`` have shape
    (2, n_blocks, rows) with side 0 = top and 1 = bottom, BOTH ordered from the raster
    edge inward; ``xc`` holds the block centre columns (source px); ``depth`` is the
    searched depth in source rows. The decimated read uses average resampling, so it is
    served from average overviews when the raster has them.
    """
    d, bw = params.dec, params.block
    depth = (min(params.depth_px, src.height // 2) // d) * d
    nb = (int(right) - int(left)) // (d * bw)
    if nb < 1 or depth < d * (params.out_rows + params.long_rows + 2 * params.gap_rows + 2):
        raise ValueError("raster too small for the frame-edge search")
    w = nb * d * bw
    med = np.empty((2, nb, depth // d), dtype=np.float32)
    sd = np.empty((2, nb, depth // d), dtype=np.float32)
    for k, row0 in enumerate((0, src.height - depth)):
        a = src.read(
            1, window=Window(int(left), row0, w, depth), out_shape=(depth // d, w // d), resampling=Resampling.average
        ).reshape(depth // d, nb, bw)
        m, s = np.median(a, axis=2).T, a.std(axis=2).T
        if k == 1:  # bottom margin: flip so that row 0 is the raster edge
            m, s = m[:, ::-1], s[:, ::-1]
        med[k], sd[k] = m, s
    xc = int(left) + (np.arange(nb) + 0.5) * d * bw
    return med, sd, xc, depth, nb


def _padded_cumsum(x: NDArray[np.floating]) -> NDArray[np.floating]:
    return np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1, dtype=np.float64)], axis=1)


def _window_mean(c: NDArray[np.floating], a: NDArray[np.integer], b: NDArray[np.integer]) -> NDArray[np.floating]:
    """Mean over rows [a, b) from a padded cumulative sum of shape (blocks, rows + 1)."""
    nr = c.shape[1] - 1
    a, b = np.clip(a, 0, nr), np.clip(b, 0, nr)
    return (c[:, b] - c[:, a]) / np.maximum(b - a, 1)


def transition_candidates(
    med: NDArray[np.floating], sd: NDArray[np.floating], params: FrameEdgeParams
) -> NDArray[np.floating]:
    """Border-to-image transitions of one margin.

    ``med`` and ``sd`` are (blocks, rows), ordered from the raster edge inward. Returns
    (blocks, kmax) positions in decimated rows from the raster edge, nan where a block
    has fewer transitions; column 0 is the outermost.
    """
    m = np.asarray(med, dtype=np.float64)
    t = np.asarray(sd, dtype=np.float64)
    nb, nr = m.shape
    g, n_out, n_s, n_l, kmax = params.gap_rows, params.out_rows, params.short_rows, params.long_rows, params.kmax
    r = np.arange(nr)
    cm, ct = _padded_cumsum(m), _padded_cumsum(t)
    s_out, m_out = _window_mean(ct, r - g - n_out, r - g), _window_mean(cm, r - g - n_out, r - g)
    s_s, s_l = _window_mean(ct, r + g, r + g + n_s), _window_mean(ct, r + g, r + g + n_l)
    m_s, m_l = _window_mean(cm, r + g, r + g + n_s), _window_mean(cm, r + g, r + g + n_l)
    thr_t = np.maximum(params.tex_ratio * s_out, s_out + params.tex_min)
    thr_l = np.maximum(params.lev_min, params.lev_noise * s_out)
    cand = ((s_s >= thr_t) & (s_l >= thr_t)) | ((m_s - m_out >= thr_l) & (m_l - m_out >= thr_l))
    cand[:, : g + n_out] = False
    cand[:, nr - g - n_l :] = False
    # A run of passing rows is one transition. The image edge lies between the run's first row
    # (the inside windows have just reached the image; the outside window is still clear of it)
    # and its last row (the outside window has just filled with image), so the outside level is
    # read at the first row and the inside level beyond the last.
    starts = cand & ~np.concatenate([np.zeros((nb, 1), dtype=bool), cand[:, :-1]], axis=1)
    ends = cand & ~np.concatenate([cand[:, 1:], np.zeros((nb, 1), dtype=bool)], axis=1)
    run_start = np.maximum.accumulate(np.where(starts, r[None, :], -1), axis=1)
    rank = np.cumsum(ends, axis=1)
    pos = np.full((nb, kmax), np.nan)
    for k in range(kmax):
        hit = ends & (rank == k + 1)
        rows = np.argmax(hit, axis=1)
        for i in np.flatnonzero(hit.any(axis=1)):
            a = int(rows[i])
            st = int(run_start[i, a])
            inside = slice(a + g + 10, a + g + 10 + 3 * n_s)
            lo, hi = float(m_out[i, st]), float(np.median(m[i, inside]))
            if hi - lo > params.min_contrast:
                e = _half_height(m[i], st, a + g + 10, lo, hi)
            else:  # no level step (image as dark as the border): place it on the texture step
                e = _half_height(t[i], st, a + g + 10, float(s_out[i, st]), float(np.median(t[i, inside])))
            pos[i, k] = e if e is not None else float(a + g)
    return pos


def border_return_mask(
    med: NDArray[np.floating], sd: NDArray[np.floating], pos: NDArray[np.floating], params: FrameEdgeParams
) -> NDArray[np.bool_]:
    """Candidates of ``transition_candidates`` whose inside falls back to the border.

    ``med``, ``sd`` are (blocks, rows) from the raster edge inward and ``pos`` the (blocks,
    kmax) candidate rows, all in decimated rows. A candidate is flagged when, within the long
    window inside it, at least ``border_return_rows`` consecutive rows have a median within
    ``lev_min / 2`` of the candidate's own outside level and a spread below the texture
    threshold of its own outside spread: the rows went back to the border, so the candidate
    was a short feature in it (mark, label, glint) and not the start of the image. Only the
    block's own numbers enter; nan candidates are never flagged.
    """
    m = np.asarray(med, dtype=np.float64)
    t = np.asarray(sd, dtype=np.float64)
    g, n_out, n_l, n_run = params.gap_rows, params.out_rows, params.long_rows, params.border_return_rows
    flag = np.zeros(pos.shape, dtype=bool)
    for i, k in zip(*np.nonzero(np.isfinite(pos))):
        r = round(float(pos[i, k]))
        a0 = max(r - g - n_out, 0)
        a1 = max(r - g, a0 + 1)
        lo_m, lo_t = float(m[i, a0:a1].mean()), float(t[i, a0:a1].mean())
        thr_t = max(params.tex_ratio * lo_t, lo_t + params.tex_min)
        seg = slice(r + g, r + g + n_l)
        flat = (np.abs(m[i, seg] - lo_m) < params.lev_min / 2) & (t[i, seg] < thr_t)
        edges = np.diff(np.concatenate([[0], flat.astype(np.int8), [0]]))
        runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
        flag[i, k] = runs.size > 0 and int(runs.max()) >= n_run
    return flag


def _half_height(v: NDArray[np.floating], r0: int, r1: int, lo: float, hi: float) -> float | None:
    """Row in [r0, r1) where the 3-row mean of ``v`` first rises through the mean of ``lo`` and
    ``hi`` and stays there (a glint does not), interpolated between rows; None when it never does."""
    j0 = max(r0 - 2, 0)
    seg = np.convolve(v[j0 : r1 + 2], np.ones(3) / 3, mode="same")
    mid = 0.5 * (lo + hi)
    above = seg >= mid
    for j in np.flatnonzero(above):
        if above[j : j + 8].mean() > 0.8:
            if j > 0 and seg[j - 1] < mid:
                return float(j0 + j - 1 + (mid - seg[j - 1]) / max(seg[j] - seg[j - 1], 1e-6))
            return float(j0 + j)
    return None


def fit_frame_edges(
    med: NDArray[np.floating],
    sd: NDArray[np.floating],
    xc: NDArray[np.floating],
    depth: int,
    raster_height: int,
    sy: float = 1.0,
    params: FrameEdgeParams | None = None,
) -> FrameEdgeFit | None:
    """Fit the two image-frame edges from the block statistics of ``margin_block_stats``.

    ``sy`` scales source rows to canvas px (scan pitch / 7 um) for the frame-height test.
    Returns None when fewer than ``min_pairs`` column blocks have a top / bottom pair at
    the frame height.
    """
    p = params or FrameEdgeParams()
    d = p.dec
    nb = med.shape[1]
    c_top = transition_candidates(med[0], sd[0], p)
    c_bot = transition_candidates(med[1], sd[1], p)
    ncand = (float(np.isfinite(c_top).sum(axis=1).mean()), float(np.isfinite(c_bot).sum(axis=1).mean()))
    n_drop = (0, 0)
    if p.border_return:
        f_top = border_return_mask(med[0], sd[0], c_top, p)
        f_bot = border_return_mask(med[1], sd[1], c_bot, p)
        n_drop = (int(f_top.any(axis=1).sum()), int(f_bot.any(axis=1).sum()))
        c_top = np.where(f_top, np.nan, c_top)
        c_bot = np.where(f_bot, np.nan, c_bot)
    top = d * (c_top + 0.5)  # source rows
    bot = raster_height - d * (c_bot + 0.5)
    sep = (bot[:, None, :] - top[:, :, None]) * sy  # (blocks, k top, k bottom), canvas px
    err = np.abs(sep - p.frame_height_px)
    err[~np.isfinite(err)] = np.inf
    flat = err.reshape(nb, -1)
    j = np.argmin(flat, axis=1)
    idx = np.arange(nb)
    ok = flat[idx, j] <= p.pair_tol * p.frame_height_px
    n = int(ok.sum())
    if n < p.min_pairs:
        return None
    k = top.shape[1]
    x = np.asarray(xc, dtype=float)[ok]
    yt, yb = top[idx, j // k][ok], bot[idx, j % k][ok]
    s0 = float(np.median(yb - yt))
    shared = fit_ransac_poly(
        np.concatenate([x, x]),
        np.concatenate([yt, yb - s0]),
        degree=p.degree,
        residual_threshold=p.residual_px,
        max_trials=p.max_trials,
    )
    inl_t, inl_b = shared.inlier_mask_[:n], shared.inlier_mask_[n:]
    base = np.asarray(shared.predict(x.reshape(-1, 1)), dtype=float).ravel()
    off_t = float(np.median((yt - base)[inl_t])) if inl_t.any() else 0.0
    off_b = float(np.median((yb - base)[inl_b])) if inl_b.any() else s0
    return FrameEdgeFit(
        top_points=np.column_stack([x, yt]),
        bottom_points=np.column_stack([x, yb]),
        top_model=ParallelEdgeModel(shared, off_t, inl_t),
        bottom_model=ParallelEdgeModel(shared, off_b, inl_b),
        top_inlier_ratio=float(inl_t.sum() / nb),
        bottom_inlier_ratio=float(inl_b.sum() / nb),
        separation_px=off_b - off_t,
        paired_fraction=float(n / nb),
        n_blocks=nb,
        candidates_per_block=ncand,
        border_return_blocks=n_drop,
    )


def detect_frame_edges(
    raster_filepath: str,
    left: int,
    right: int,
    sy: float = 1.0,
    params: FrameEdgeParams | None = None,
) -> FrameEdgeFit | None:
    """Read the margins of a raster and fit its image-frame edges (see the module docstring)."""
    p = params or FrameEdgeParams()
    with rasterio.open(raster_filepath) as src:
        med, sd, xc, depth, _ = margin_block_stats(src, left, right, p)
        height = int(src.height)
    return fit_frame_edges(med, sd, xc, depth, height, sy=sy, params=p)
