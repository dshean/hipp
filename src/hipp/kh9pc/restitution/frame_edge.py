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
4. When that fit is missing or below the caller's acceptance, a second pass lowers the level
   threshold (``relaxed_lev_noise``) in the column blocks that have no pair and refits. The level
   threshold scales with the border's pixel spread, which is a property of the scan session, not
   of the edge: a flat, dark image (open water) only 9 to 17 DN above a grainy border is missed
   by the first pass. A frame the first pass accepts is never refitted.
"""

from dataclasses import dataclass, field, replace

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
    #: level-test factor of a second pass, run only when the first-pass fit is missing or below the
    #: acceptance inlier ratio, and only on the column blocks the first pass left without a pair; None =
    #: no second pass. ``lev_noise`` scales with the border's pixel spread, which differs by scan session
    #: (1.4 to 2.9 DN at 4x), while the image-edge step does not: on ops234 F003 / F004 (border spread
    #: 2.2 to 2.9 DN, threshold 13 to 17 DN) the 9 to 17 DN step into open water and low-contrast land
    #: was missed on a third of the column blocks (2026-12-05). A frame the first pass accepts is fitted
    #: exactly as before: on the cross-mission set the second pass in every frame moved accepted edges by
    #: up to 60 px and did not bring them closer to the collimation lines.
    relaxed_lev_noise: float | None = 4.0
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
    #: column blocks paired by the second pass (``FrameEdgeParams.relaxed_lev_noise``); 0 = first pass only
    relaxed_pairs: int = 0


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


def _pair_at_frame_height(
    top: NDArray[np.floating], bot: NDArray[np.floating], sy: float, p: FrameEdgeParams
) -> tuple[NDArray[np.integer], NDArray[np.bool_]]:
    """Per column block, the (top, bottom) candidate pair closest to the frame height: the flat index
    ``top_k * kmax + bottom_k`` and whether its separation is within ``pair_tol``."""
    sep = (bot[:, None, :] - top[:, :, None]) * sy  # (blocks, k top, k bottom), canvas px
    err = np.abs(sep - p.frame_height_px)
    err[~np.isfinite(err)] = np.inf
    flat = err.reshape(top.shape[0], -1)
    j = np.argmin(flat, axis=1)
    ok = flat[np.arange(top.shape[0]), j] <= p.pair_tol * p.frame_height_px
    return j, ok


def fit_frame_edges(
    med: NDArray[np.floating],
    sd: NDArray[np.floating],
    xc: NDArray[np.floating],
    depth: int,
    raster_height: int,
    sy: float = 1.0,
    params: FrameEdgeParams | None = None,
    accept_inlier_ratio: float = 0.5,
) -> FrameEdgeFit | None:
    """Fit the two image-frame edges from the block statistics of ``margin_block_stats``.

    ``sy`` scales source rows to canvas px (scan pitch / 7 um) for the frame-height test.
    Returns None when fewer than ``min_pairs`` column blocks have a top / bottom pair at
    the frame height. ``accept_inlier_ratio`` is the caller's acceptance (PolyStrategy passes
    its ``min_inliers_threshold``): when the first-pass fit is missing or either inlier ratio is
    below it, a second pass with ``params.relaxed_lev_noise`` looks for transitions in the column
    blocks that have no pair, and the fit over both passes is returned.
    """
    p = params or FrameEdgeParams()
    d = p.dec
    top = d * (transition_candidates(med[0], sd[0], p) + 0.5)  # source rows
    bot = raster_height - d * (transition_candidates(med[1], sd[1], p) + 0.5)
    j, ok = _pair_at_frame_height(top, bot, sy, p)
    fit = _fit_pairs(top, bot, j, ok, xc, p)
    if p.relaxed_lev_noise is None or not (~ok).any():
        return fit
    if fit is not None and min(fit.top_inlier_ratio, fit.bottom_inlier_ratio) >= accept_inlier_ratio:
        return fit
    # Second pass, only in the column blocks the first left without a pair: the level test with its
    # threshold at ``relaxed_lev_noise`` x the border spread. Blocks paired by the first pass keep their
    # points, and a candidate still has to pair with the other side at the frame height.
    pr = replace(p, lev_noise=float(p.relaxed_lev_noise))
    u = np.flatnonzero(~ok)
    top_u = d * (transition_candidates(med[0][u], sd[0][u], pr) + 0.5)
    bot_u = raster_height - d * (transition_candidates(med[1][u], sd[1][u], pr) + 0.5)
    j_u, ok_u = _pair_at_frame_height(top_u, bot_u, sy, p)
    top, bot, j, ok = top.copy(), bot.copy(), j.copy(), ok.copy()
    top[u], bot[u], j[u], ok[u] = top_u, bot_u, j_u, ok_u
    fit2 = _fit_pairs(top, bot, j, ok, xc, p)
    if fit2 is not None:
        fit2.relaxed_pairs = int(ok_u.sum())
    return fit2


def _fit_pairs(
    top: NDArray[np.floating],
    bot: NDArray[np.floating],
    j: NDArray[np.integer],
    ok: NDArray[np.bool_],
    xc: NDArray[np.floating],
    p: FrameEdgeParams,
) -> FrameEdgeFit | None:
    """The joint parallel fit of the paired transitions (see ``fit_frame_edges``)."""
    nb = top.shape[0]
    ncand = (float(np.isfinite(top).sum(axis=1).mean()), float(np.isfinite(bot).sum(axis=1).mean()))
    idx = np.arange(nb)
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
