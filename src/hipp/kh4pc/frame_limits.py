"""
Copyright (c) 2026 HIPP developers
Description: frame limits and film marks of a KH-4A / KH-4B panoramic frame, measured on the
    stored profiles of ``film_profiles`` (the detectors never read the raster).

What a 7 um scan of one frame shows, from the measurements this module was written on
(31 frames, one KH-4A and two KH-4B passes):

- Across the film: scanner bed, film edge, unexposed film, the image format, unexposed film,
  film edge. The two format edges are SOFT: the image level rises over 50 to 80 px. On KH-4B
  a thin longitudinal trace runs beside each format edge, at the foot of the ramp on one side
  (0.010 in outside the half-height edge) and 0.040 in outside on the other, where the time
  marks are. The traces are exposed through the lens, so they, not the format edges, are the
  across-film datum.
- Along the film: the exposure is about one degree longer than the usable format (out-of-focus
  ends), then clear film, then on some frames an auxiliary (horizon camera) exposure and the
  titling. On KH-4B a rail-hole image every centimeter in each margin, with a second hole at
  the center of format, gives the scan-angle zero and the along-film scale. On KH-4A the
  format edge has V-shaped cut-outs instead.

Every decision is a local comparison (a level against the level beside it, in units of the
noise measured beside it) or a design length from the ``PanoramicFilmSpec``; there is no DN
constant and no per-frame or per-pass setting.

Order of use (``measure_frame`` does all of it and returns one record):

1. ``detect_format_edges``: the image-frame edge detector of the KH-9 module on the stored
   block profiles, with the format height of the spec; then per block the half-height row of
   each edge, and the mean ramp shape of each edge.
2. ``detect_traces``: the narrow ridge beside each edge, per block, and one smooth curve each.
3. ``detect_exposure_ends``: the run of exposed columns that contains the middle of the scan;
   exposure beyond a gap of clear film is reported as auxiliary and never joined.
4. ``detect_rail_holes``: the ladder of hole images in each margin, its pitch and the center
   pair.
5. ``detect_edge_notches``: outward excursions of a format edge (V marks).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hipp.kh4pc.film_profiles import FilmProfiles
from hipp.kh4pc.film_spec import PanoramicFilmSpec
from hipp.kh9pc.restitution.base import fit_ransac_poly
from hipp.kh9pc.restitution.frame_edge import FrameEdgeFit, FrameEdgeParams, fit_frame_edges

FloatArray = NDArray[np.floating]


def _mad_sigma(v: FloatArray) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def _smooth(v: FloatArray, n: int) -> FloatArray:
    if n <= 1:
        return np.asarray(v, dtype=float)
    return np.convolve(np.asarray(v, dtype=float), np.ones(n) / n, mode="same")


# --------------------------------------------------------------------------- format edges


@dataclass
class EdgeRamp:
    """Mean shape of one format edge: the image level, normalized to 0 (film beside the
    format) .. 1 (image plateau), against the distance INTO the image from the half-height
    row, median over the column blocks of the frame."""

    offsets: FloatArray
    level: FloatArray
    #: distance from the half-height row to the 10 % row (negative: outside) and the 90 % row
    foot_px: float
    full_px: float

    @property
    def width_px(self) -> float:
        return self.full_px - self.foot_px


@dataclass
class FormatEdges:
    """Top and bottom limits of the image format."""

    fit: FrameEdgeFit
    #: block center columns and, per block, the half-height row of each edge (nan where the
    #: image beside the edge is not brighter than the film by ``min_contrast_sigma``)
    xc: FloatArray
    top: FloatArray
    bottom: FloatArray
    #: smooth curves through the half-height rows (polynomial coefficients, highest first,
    #: in the normalized column u = (x - x_mid) / x_half)
    top_coef: FloatArray
    bottom_coef: FloatArray
    x_mid: float
    x_half: float
    ramp_top: EdgeRamp | None
    ramp_bottom: EdgeRamp | None

    def top_row(self, x: FloatArray | float) -> FloatArray:
        return np.polyval(self.top_coef, (np.asarray(x, dtype=float) - self.x_mid) / self.x_half)

    def bottom_row(self, x: FloatArray | float) -> FloatArray:
        return np.polyval(self.bottom_coef, (np.asarray(x, dtype=float) - self.x_mid) / self.x_half)

    @property
    def separation_px(self) -> float:
        """Median distance between the two half-height curves."""
        return float(np.nanmedian(self.bottom_row(self.xc) - self.top_row(self.xc)))


def _robust_poly(x: FloatArray, y: FloatArray, degree: int, tol: float, x_mid: float, x_half: float) -> FloatArray:
    """Polynomial through (x, y) after a RANSAC selection at ``tol`` px."""
    ok = np.isfinite(y)
    xs, ys = x[ok], y[ok]
    u = (xs - x_mid) / x_half
    if len(xs) < 3 * (degree + 1):
        return np.polyfit(u, ys, min(1, max(len(xs) - 1, 0))) if len(xs) > 1 else np.array([np.nan])
    r = fit_ransac_poly(xs, ys, degree=min(degree, 2), residual_threshold=tol, max_trials=300)
    inl = r.inlier_mask_
    coef = np.polyfit(u[inl], ys[inl], degree)
    for _ in range(2):  # re-select on the final curve
        res = np.abs(ys - np.polyval(coef, u))
        inl = res <= tol
        if inl.sum() < 3 * (degree + 1):
            break
        coef = np.polyfit(u[inl], ys[inl], degree)
    return np.asarray(coef, dtype=float)


def _edge_rows(
    med: FloatArray,
    model_rows: FloatArray,
    inward: int,
    out_px: tuple[int, int],
    in_px: tuple[int, int],
    min_contrast_sigma: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Half-height row of one edge per block, with the outside and inside levels.

    ``inward`` is +1 when the image lies at larger rows than the edge (top edge), -1 for the
    bottom edge. ``out_px`` and ``in_px`` are the row windows (near, far) on each side of the
    model row in which the two levels are read.
    """
    nb, h = med.shape
    rows = np.full(nb, np.nan)
    lo_all = np.full(nb, np.nan)
    hi_all = np.full(nb, np.nan)
    for i in range(nb):
        e = model_rows[i]
        if not np.isfinite(e):
            continue
        e = int(round(e))
        a0, a1 = sorted((e - inward * out_px[0], e - inward * out_px[1]))
        b0, b1 = sorted((e + inward * in_px[0], e + inward * in_px[1]))
        if a0 < 0 or b0 < 0 or a1 >= h or b1 >= h:
            continue
        m = _smooth(med[i], 5)
        outside = med[i, a0:a1].astype(float)
        lo, hi = float(np.median(outside)), float(np.median(m[b0:b1]))
        noise = _mad_sigma(outside) + 0.5
        lo_all[i], hi_all[i] = lo, hi
        if hi - lo < min_contrast_sigma * noise:
            continue
        mid = 0.5 * (lo + hi)
        # walk from the inside window outward to the first row below half height
        start = e + inward * in_px[0]
        stop = e - inward * out_px[0]
        seq = np.arange(start, stop, -inward)
        below = m[seq] < mid
        if not below.any():
            continue
        j = int(np.argmax(below))
        if j == 0:
            continue
        r1, r0 = seq[j], seq[j - 1]  # r1 below mid, r0 above
        t = (m[r0] - mid) / max(m[r0] - m[r1], 1e-6)
        rows[i] = r0 + t * (r1 - r0)
    return rows, lo_all, hi_all


def _edge_ramp(
    med: FloatArray, rows: FloatArray, lo: FloatArray, hi: FloatArray, inward: int, span: tuple[int, int]
) -> EdgeRamp | None:
    """Median normalized level against the distance into the image from the half-height row."""
    off = np.arange(span[0], span[1] + 1)
    stack = []
    h = med.shape[1]
    for i in np.flatnonzero(np.isfinite(rows)):
        r = int(round(rows[i]))
        idx = r + inward * off
        if idx.min() < 0 or idx.max() >= h:
            continue
        stack.append((med[i, idx].astype(float) - lo[i]) / (hi[i] - lo[i]))
    if len(stack) < 10:
        return None
    level = np.median(np.array(stack), axis=0)
    sm = _smooth(level, 5)
    # outermost row at 10 % and innermost run start at 90 %, both walking from the half height
    k0 = int(np.argmin(np.abs(off)))
    foot = k0
    while foot > 2 and sm[foot] > 0.1:
        foot -= 1
    full = k0
    while full < len(off) - 3 and sm[full] < 0.9:
        full += 1
    return EdgeRamp(offsets=off.astype(float), level=level, foot_px=float(off[foot]), full_px=float(off[full]))


def detect_format_edges(
    prof: FilmProfiles,
    spec: PanoramicFilmSpec,
    pitch_um: float,
    degree: int = 3,
    min_contrast_sigma: float = 8.0,
    tol_px: float = 25.0,
) -> FormatEdges | None:
    """Top and bottom format edges from the block row profiles (None when there is no fit)."""
    h, d = prof.height, 4
    depth = (h // 2 // d) * d
    med_f = prof.row_med.astype(np.float32)
    sd_f = prof.row_std.astype(np.float32)

    def halves(a: FloatArray) -> FloatArray:
        top = a[:, :depth].reshape(a.shape[0], depth // d, d).mean(axis=2)
        bot = a[:, h - depth :].reshape(a.shape[0], depth // d, d).mean(axis=2)[:, ::-1]
        return np.stack([top, bot]).astype(np.float32)

    params = FrameEdgeParams(
        dec=d,
        block=max(prof.block // d, 1),
        depth_px=depth,
        frame_height_px=spec.px(spec.format_height_mm, pitch_um),
        pair_tol=spec.format_height_tol,
    )
    xc = prof.block_centers
    fit = fit_frame_edges(halves(med_f), halves(sd_f), xc, depth, h, sy=1.0, params=params)
    if fit is None:
        return None
    x0, x1 = float(fit.top_points[:, 0].min()), float(fit.top_points[:, 0].max())
    inside = (xc >= x0) & (xc <= x1)
    mt = np.where(inside, fit.top_model.predict(xc), np.nan)
    mb = np.where(inside, fit.bottom_model.predict(xc), np.nan)
    mm = lambda v: int(round(spec.px(v, pitch_um)))  # noqa: E731
    # levels are read clear of the ramp and of the marks beside the format
    out_px, in_px = (mm(0.6), mm(1.6)), (mm(1.0), mm(2.5))
    top, lo_t, hi_t = _edge_rows(med_f, mt, +1, out_px, in_px, min_contrast_sigma)
    bot, lo_b, hi_b = _edge_rows(med_f, mb, -1, out_px, in_px, min_contrast_sigma)
    x_mid, x_half = 0.5 * (x0 + x1), max(0.5 * (x1 - x0), 1.0)
    ct = _robust_poly(xc, top, degree, tol_px, x_mid, x_half)
    cb = _robust_poly(xc, bot, degree, tol_px, x_mid, x_half)
    span = (-mm(0.8), mm(1.2))
    return FormatEdges(
        fit=fit,
        xc=xc,
        top=top,
        bottom=bot,
        top_coef=ct,
        bottom_coef=cb,
        x_mid=x_mid,
        x_half=x_half,
        ramp_top=_edge_ramp(med_f, top, lo_t, hi_t, +1, span),
        ramp_bottom=_edge_ramp(med_f, bot, lo_b, hi_b, -1, span),
    )


# --------------------------------------------------------------------------- parallel curves


def fit_parallel_curves(
    x_top: FloatArray,
    y_top: FloatArray,
    x_bottom: FloatArray,
    y_bottom: FloatArray,
    x_mid: float,
    x_half: float,
    degree: int,
    min_tol_px: float,
    tol_sigma: float = 0.0,
    start_top: NDArray[np.bool_] | None = None,
    start_bottom: NDArray[np.bool_] | None = None,
    min_rows: int = 10,
    max_iter: int = 25,
) -> tuple[FloatArray, float, NDArray[np.bool_], NDArray[np.bool_], FloatArray, FloatArray] | None:
    """One midline polynomial and one separation through two sets of measured rows.

    The model is ``top = mid(x) - sep / 2``, ``bottom = mid(x) + sep / 2`` with ``mid`` a
    polynomial in ``u = (x - x_mid) / x_half``: both curves share ONE shape, so each is
    supported wherever either was measured. The fit starts from the rows flagged in
    ``start_*`` (all finite rows by default) and is repeated on the rows within the tolerance
    (``min_tol_px``, or ``tol_sigma`` robust sigmas of the residuals when that is larger) of
    the previous fit, until the selection stops changing: rows near the frame ends that a
    first, stiffer fit left out are picked up as the curve reaches them.

    Returns (midline coefficients, separation, kept top rows, kept bottom rows, top residuals,
    bottom residuals), or None when fewer than ``min_rows`` rows support either curve or fewer
    than ``3 * (degree + 1)`` support the shape.
    """
    x_top, y_top = np.asarray(x_top, dtype=float), np.asarray(y_top, dtype=float)
    x_bottom, y_bottom = np.asarray(x_bottom, dtype=float), np.asarray(y_bottom, dtype=float)
    fin_t, fin_b = np.isfinite(y_top), np.isfinite(y_bottom)
    ok_t = fin_t if start_top is None else (fin_t & start_top)
    ok_b = fin_b if start_bottom is None else (fin_b & start_bottom)
    ut, ub = (x_top - x_mid) / x_half, (x_bottom - x_mid) / x_half
    need = 3 * (degree + 1)
    out = None
    for _ in range(max_iter):
        if ok_t.sum() < min_rows or ok_b.sum() < min_rows or ok_t.sum() + ok_b.sum() < need:
            break
        a = np.vstack(
            [
                np.column_stack([np.vander(ut[ok_t], degree + 1), -0.5 * np.ones(ok_t.sum())]),
                np.column_stack([np.vander(ub[ok_b], degree + 1), +0.5 * np.ones(ok_b.sum())]),
            ]
        )
        sol = np.linalg.lstsq(a, np.concatenate([y_top[ok_t], y_bottom[ok_b]]), rcond=None)[0]
        res_t = y_top - (np.polyval(sol[:-1], ut) - 0.5 * sol[-1])
        res_b = y_bottom - (np.polyval(sol[:-1], ub) + 0.5 * sol[-1])
        out = (np.asarray(sol[:-1], dtype=float), float(sol[-1]), ok_t.copy(), ok_b.copy(), res_t, res_b)
        tol = max(min_tol_px, tol_sigma * _mad_sigma(np.concatenate([res_t[ok_t], res_b[ok_b]])))
        new_t, new_b = fin_t & (np.abs(res_t) <= tol), fin_b & (np.abs(res_b) <= tol)
        if (new_t == ok_t).all() and (new_b == ok_b).all():
            break
        ok_t, ok_b = new_t, new_b
    return out


# --------------------------------------------------------------------------- traces


@dataclass
class Trace:
    """One longitudinal trace beside a format edge."""

    side: str  # "top" | "bottom"
    #: block center columns and trace center row per block (nan where no ridge was found)
    xc: FloatArray
    rows: FloatArray
    #: smooth curve (polynomial in u = (x - x_mid) / x_half, highest power first)
    coef: FloatArray
    x_mid: float
    x_half: float
    #: fraction of the frame's column blocks with a ridge on the curve
    support: float
    #: median distance from the half-height format edge OUTWARD to the trace, px
    offset_px: float
    #: robust scatter of the ridge rows about the curve, px
    scatter_px: float
    #: median ridge height above its local background, DN
    contrast: float

    def row(self, x: FloatArray | float) -> FloatArray:
        return np.polyval(self.coef, (np.asarray(x, dtype=float) - self.x_mid) / self.x_half)


def _ridge_peaks(m: FloatArray, r0: int, r1: int, k: int, n_keep: int, min_sigma: float) -> list[tuple[float, float]]:
    """Narrow ridges of a row profile in rows [r0, r1): (center row, height above background).

    A ridge is a row that stands above BOTH rows ``k`` away; on a monotonic ramp that is never
    the case, so the image edge itself is not a ridge.
    """
    r0, r1 = max(r0, k), min(r1, len(m) - k)
    if r1 - r0 < 3:
        return []
    seg = m[r0:r1]
    ridge = seg - np.maximum(m[r0 - k : r1 - k], m[r0 + k : r1 + k])
    # noise of the flat film from the quietest quarter of the window: the soft image edge and
    # the ridges themselves can fill more than half of it (0.3186 = 25th percentile of |N(0,1)|)
    noise = float(np.percentile(np.abs(ridge), 25)) / 0.3186 + 0.3
    out: list[tuple[float, float]] = []
    r = ridge.copy()
    for _ in range(n_keep):
        j = int(np.argmax(r))
        if r[j] < min_sigma * noise:
            break
        y = r0 + j
        ys = np.arange(y - k + 1, y + k)
        bg = np.interp(ys, [y - k, y + k], [m[y - k], m[y + k]])
        w = np.clip(m[ys] - bg, 0, None)
        if w.sum() > 0:
            out.append((float((ys * w).sum() / w.sum()), float(r[j])))
        r[max(j - k, 0) : j + k + 1] = -np.inf
    return out


def detect_traces(
    prof: FilmProfiles,
    spec: PanoramicFilmSpec,
    pitch_um: float,
    edges: FormatEdges,
    degree: int = 6,
    tol_px: float = 4.0,
    min_sigma: float = 5.0,
    min_support: float = 0.5,
) -> dict[str, Trace | None]:
    """The trace beside each format edge, {"top": ..., "bottom": ...}; None where the film
    carries none or fewer than ``min_support`` of the frame's blocks show one.

    Each trace is first found alone (the ridge line with the most blocks on it). When both are
    found they are fitted TOGETHER as two parallel curves (``fit_parallel_curves``): the traces
    are a constant distance apart to a fraction of a pixel, so the shared shape reaches the
    frame ends, where a single stiff curve leaves the ridge rows out, and holds each curve where
    its own trace is hidden (end tabs, a damaged margin).
    """
    out: dict[str, Trace | None] = {"top": None, "bottom": None}
    if not spec.traces:
        return out
    med = prof.row_med.astype(np.float32)
    xc = prof.block_centers
    width = spec.px(max(t.width_mm for t in spec.traces), pitch_um)
    k = int(round(width)) + 3
    far = spec.px(max(t.offset_mm for t in spec.traces), pitch_um)
    reach_out, reach_in = int(round(far + spec.px(0.6, pitch_um))), int(round(spec.px(0.35, pitch_um)))
    frame = np.isfinite(edges.top) | np.isfinite(edges.bottom)
    n_frame = max(int(frame.sum()), 1)
    stiff = min(degree, 4)
    cand: dict[str, tuple[FloatArray, FloatArray, FloatArray, NDArray[np.bool_], FloatArray]] = {}
    for side, inward, edge_row in (("top", +1, edges.top_row), ("bottom", -1, edges.bottom_row)):
        xs: list[float] = []
        ys: list[float] = []
        hs: list[float] = []
        for i in np.flatnonzero(frame):
            e = int(round(float(edge_row(xc[i]))))
            a, b = sorted((e - inward * reach_out, e + inward * reach_in))
            for y, hgt in _ridge_peaks(_smooth(med[i], 3), a, b, k, 3, min_sigma):
                xs.append(float(xc[i]))
                ys.append(y)
                hs.append(hgt)
        if len(xs) < 3 * (stiff + 1):
            continue
        x, y, hh = np.array(xs), np.array(ys), np.array(hs)
        # the trace is the ridge line with the most blocks on it: RANSAC on the distance from
        # the edge curve, so the film tilt and bow are already removed
        dy = y - edge_row(x)
        r = fit_ransac_poly(x, dy, degree=1, residual_threshold=tol_px, max_trials=500)
        inl = r.inlier_mask_
        u = (x - edges.x_mid) / edges.x_half
        coef = np.polyfit(u[inl], y[inl], stiff)
        for _ in range(2):
            res = np.abs(y - np.polyval(coef, u))
            inl = res <= tol_px
            if inl.sum() < 3 * (stiff + 1):
                break
            coef = np.polyfit(u[inl], y[inl], stiff)
        cand[side] = (x, y, hh, inl, np.asarray(coef, dtype=float))
    joint = None
    if "top" in cand and "bottom" in cand:
        joint = fit_parallel_curves(
            cand["top"][0], cand["top"][1], cand["bottom"][0], cand["bottom"][1], edges.x_mid, edges.x_half,
            degree, tol_px, start_top=cand["top"][3], start_bottom=cand["bottom"][3],
        )  # fmt: skip
    for side, inward, edge_row in (("top", +1, edges.top_row), ("bottom", -1, edges.bottom_row)):
        if side not in cand:
            continue
        x, y, hh, inl, coef = cand[side]
        if joint is not None:
            coef = joint[0].copy()
            coef[-1] += (-0.5 if side == "top" else 0.5) * joint[1]
            inl = joint[2] if side == "top" else joint[3]
        res_all = y - np.polyval(coef, (x - edges.x_mid) / edges.x_half)
        rows = np.full(len(xc), np.nan)
        best = np.full(len(xc), np.inf)
        for xi, yi, ri in zip(x[inl], y[inl], np.abs(res_all[inl])):
            i = int(np.argmin(np.abs(xc - xi)))
            if ri < best[i]:
                rows[i], best[i] = yi, ri
        support = float(np.isfinite(rows).sum() / n_frame)
        if support < min_support:
            continue
        off = -inward * (rows - edge_row(xc))
        out[side] = Trace(
            side=side,
            xc=xc,
            rows=rows,
            coef=np.asarray(coef, dtype=float),
            x_mid=edges.x_mid,
            x_half=edges.x_half,
            support=support,
            offset_px=float(np.nanmedian(off)),
            scatter_px=_mad_sigma(res_all[inl]),
            contrast=float(np.median(hh[inl])),
        )
    return out


# --------------------------------------------------------------------------- exposure ends


@dataclass
class ExposureEnds:
    """Left and right ends of the panoramic exposure, raster columns."""

    left: float
    right: float
    #: level of the clear film and of the image used for the half-height placement
    film_level: float
    #: other exposed runs outside [left, right]: (first column, last column, median level)
    auxiliary: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def length_px(self) -> float:
        return self.right - self.left


def detect_exposure_ends(
    prof: FilmProfiles,
    spec: PanoramicFilmSpec,
    pitch_um: float,
    edges: FormatEdges,
    level_sigma: float = 6.0,
    spread_ratio: float = 4.0,
    join_gap_fraction: float = 0.25,
) -> ExposureEnds | None:
    """The run of exposed columns that contains the middle of the frame.

    A column cell is exposed when, over the rows of the image format, its level stands above
    the clear film beside the format by ``level_sigma`` noise sigmas, or its spread down the
    column is ``spread_ratio`` times that of the clear film. Exposure beyond a gap of clear
    film wider than ``join_gap_fraction`` of the spec's clearance to the auxiliary format is
    never joined to the frame (it is reported in ``auxiliary``).
    """
    cc, rb = prof.cell_cols, prof.band_rows
    ncell = prof.col_mean.shape[1]
    xcell = (np.arange(ncell) + 0.5) * cc
    ok = np.isfinite(edges.top) & np.isfinite(edges.bottom)
    if ok.sum() < 5:
        return None
    t_in = float(np.nanmax(edges.top_row(edges.xc[ok])))
    b_in = float(np.nanmin(edges.bottom_row(edges.xc[ok])))
    hgt = b_in - t_in
    bands = np.arange(prof.col_mean.shape[0])
    brow = (bands + 0.5) * rb
    img = (brow > t_in + 0.1 * hgt) & (brow < b_in - 0.1 * hgt)
    if img.sum() < 8:
        return None
    a = prof.col_mean[img].astype(np.float32)
    level = np.median(a, axis=0)
    p10, p90 = np.percentile(a, [10, 90], axis=0)
    spread = p90 - p10
    # clear film: the bands just outside the format, clear of the trace and time-mark rows,
    # over the middle of the frame (the end tabs are bright)
    t_out = float(np.nanmin(edges.top_row(edges.xc[ok])))
    b_out = float(np.nanmax(edges.bottom_row(edges.xc[ok])))
    g0, g1 = spec.px(2.2, pitch_um), spec.px(5.5, pitch_um)
    film_bands = ((brow < t_out - g0) & (brow > t_out - g1)) | ((brow > b_out + g0) & (brow < b_out + g1))
    xa, xb = float(edges.xc[ok].min()), float(edges.xc[ok].max())
    mid = (xcell > xa + 0.2 * (xb - xa)) & (xcell < xb - 0.2 * (xb - xa))
    if film_bands.sum() < 2:
        return None
    f = prof.col_mean[film_bands][:, mid].astype(np.float32)
    film = float(np.median(f))
    noise = _mad_sigma(f.ravel()) + 0.5
    fp10, fp90 = np.percentile(f, [10, 90], axis=0)
    film_spread = float(np.median(fp90 - fp10)) + 0.5
    exposed = (level - film > level_sigma * noise) | (spread > spread_ratio * film_spread)
    # majority over 64 px, then runs
    n = max(64 // cc, 1)
    exposed = _smooth(exposed.astype(float), n) > 0.5
    gap = int(round(join_gap_fraction * spec.px(spec.auxiliary_clearance_mm, pitch_um) / cc))
    c = int(np.argmin(np.abs(xcell - 0.5 * (xa + xb))))
    if not exposed[c]:
        return None
    runs = _runs(exposed)
    main = [r for r in runs if r[0] <= c <= r[1]][0]
    lo, hi = main
    changed = True
    while changed:  # join runs across short gaps (dark water, a scratch)
        changed = False
        for r0, r1 in runs:
            if r1 < lo and lo - r1 <= gap:
                lo, changed = r0, True
            if r0 > hi and r0 - hi <= gap:
                hi, changed = r1, True
        runs = [r for r in runs if r[1] < lo or r[0] > hi]
    aux = [
        (float(xcell[r0]), float(xcell[r1]), float(np.median(level[r0 : r1 + 1]))) for r0, r1 in runs if r1 - r0 > 4 * n
    ]
    left = _half_height_col(level, lo, +1, film, n, cc)
    right = _half_height_col(level, hi, -1, film, n, cc)
    return ExposureEnds(left=left, right=right, film_level=film, auxiliary=aux)


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _half_height_col(level: FloatArray, edge: int, inward: int, film: float, n: int, cc: int) -> float:
    """Column where the level crosses half way between the clear film and the image just
    inside the end, walking outward from inside the run."""
    k0, k1 = edge + inward * 6 * n, edge + inward * 30 * n
    a, b = sorted((k0, k1))
    a, b = max(a, 0), min(b, len(level))
    inside = float(np.median(level[a:b])) if b > a else float(level[edge])
    mid = 0.5 * (film + inside)
    k = edge + inward * 6 * n
    k = int(np.clip(k, 0, len(level) - 1))
    while 0 < k < len(level) - 1 and level[k] >= mid:
        k -= inward
    # k is the first cell below mid going outward; interpolate with its inside neighbor
    kin = k + inward
    kin = int(np.clip(kin, 0, len(level) - 1))
    t = float(np.clip((mid - level[k]) / max(level[kin] - level[k], 1e-6), 0.0, 1.0))
    return float((k + 0.5 + inward * t) * cc)


# --------------------------------------------------------------------------- rail holes


@dataclass
class RailHoles:
    """The ladder of rail-hole images in one film margin."""

    side: str
    #: hole centers (x, y), raster px, sorted by x
    xy: FloatArray
    #: ladder index of each hole (consecutive holes differ by 1)
    index: NDArray[np.integer]
    #: fitted pitch (px) and the scatter of the hole columns about the fitted ladder (px)
    pitch_px: float
    scatter_px: float
    #: column of the center-of-format pair (nan when no hole has a companion at the pair gap)
    center_x: float
    center_index: int
    #: median distance from the format edge outward to the hole row, px
    offset_px: float
    #: holes expected between the first and the last index, and how many are missing
    n_missing: int


def detect_rail_holes(
    prof: FilmProfiles,
    spec: PanoramicFilmSpec,
    pitch_um: float,
    edges: FormatEdges,
    ends: ExposureEnds | None = None,
    pitch_tol: float = 0.03,
    row_tol_px: float = 10.0,
) -> dict[str, RailHoles | None]:
    """Rail-hole ladders in the two margins, {"top": ..., "bottom": ...}."""
    out: dict[str, RailHoles | None] = {"top": None, "bottom": None}
    if spec.rail_hole_pitch_mm <= 0 or len(prof.blobs) == 0:
        return out
    b = prof.blobs
    d = spec.px(spec.rail_hole_diameter_mm, pitch_um)
    pitch0 = spec.px(spec.rail_hole_pitch_mm, pitch_um)
    gap = spec.px(spec.center_pair_gap_mm, pitch_um) if spec.center_pair_gap_mm > 0 else 0.0
    # a hole image is a compact blob: a few hole diameters across at most, not a streak
    compact = (
        (b[:, 3] <= 4 * d)
        & (b[:, 4] <= 4 * d)
        & (b[:, 2] >= 0.25 * d * d)
        & (b[:, 3] >= 0.5 * d)
        & (b[:, 4] >= 0.5 * d)
    )
    x_lo = ends.left if ends is not None else float(np.nanmin(edges.xc[np.isfinite(edges.top)]))
    x_hi = ends.right if ends is not None else float(np.nanmax(edges.xc[np.isfinite(edges.top)]))
    margin = 0.5 * (spec.film_width_mm - spec.format_height_mm)
    reach = spec.px(1.6 * margin, pitch_um)
    for side, inward, edge_row in (("top", +1, edges.top_row), ("bottom", -1, edges.bottom_row)):
        dist = -inward * (b[:, 1] - edge_row(b[:, 0]))  # outward distance from the edge
        sel = compact & (dist > 2 * d) & (dist < reach) & (b[:, 0] > x_lo) & (b[:, 0] < x_hi)
        c = b[sel]
        dd = dist[sel]
        if len(c) < 10:
            continue
        # the hole row is not parallel to the format edge, so it is found as a curve: blobs that
        # have another blob one pitch away at nearly the same outward distance are linked, and
        # the row is the smooth curve through the linked blobs
        order = np.argsort(c[:, 0])
        c, dd = c[order], dd[order]
        linked = np.zeros(len(c), dtype=bool)
        j0 = 0
        for i in range(len(c)):
            while j0 < len(c) and c[j0, 0] < c[i, 0] + (1 - pitch_tol) * pitch0:
                j0 += 1
            j = j0
            while j < len(c) and c[j, 0] <= c[i, 0] + (1 + pitch_tol) * pitch0:
                if abs(dd[j] - dd[i]) <= row_tol_px:
                    linked[i] = linked[j] = True
                j += 1
        if linked.sum() < 8:
            continue
        r = fit_ransac_poly(c[linked, 0], dd[linked], degree=2, residual_threshold=row_tol_px, max_trials=500)
        m = np.abs(dd - np.asarray(r.predict(c[:, 0].reshape(-1, 1)), dtype=float).ravel()) <= row_tol_px
        if m.sum() < 8:
            continue
        h, hd = c[m], dd[m]
        # ladder: the pitch and phase of the comb that the most blobs sit on, then a line fit
        best_n, p, phase = 0, pitch0, 0.0
        comb_tol = 0.004 * pitch0
        for pt in np.arange((1 - pitch_tol) * pitch0, (1 + pitch_tol) * pitch0, 0.25):
            ph = np.mod(h[:, 0], pt)
            hist, edges_ = np.histogram(ph, bins=np.arange(0, pt + comb_tol, comb_tol))
            # a comb tooth can straddle a bin edge (and the wrap): sum neighboring bins
            tot = hist + np.roll(hist, -1)
            j = int(np.argmax(tot))
            if tot[j] > best_n:
                best_n, p, phase = int(tot[j]), float(pt), float(edges_[j] + comb_tol)
        x0 = phase
        idx = np.round((h[:, 0] - x0) / p)
        res = h[:, 0] - (x0 + idx * p)
        on = np.abs(res) <= 2 * comb_tol
        for _ in range(4):
            if on.sum() < 5:
                break
            A = np.vstack([idx[on], np.ones(on.sum())]).T
            sol = np.linalg.lstsq(A, h[on, 0], rcond=None)[0]
            p, x0 = float(sol[0]), float(sol[1])
            idx = np.round((h[:, 0] - x0) / p)
            res = h[:, 0] - (x0 + idx * p)
            on = np.abs(res) <= max(comb_tol, 3 * _mad_sigma(res[on]))
        if on.sum() < 5:
            continue
        h, hd, idx, res = h[on], hd[on], idx[on].astype(int), res[on]
        # one blob per index (the one nearest the ladder)
        keep = []
        for i in np.unique(idx):
            j = np.flatnonzero(idx == i)
            keep.append(j[np.argmin(np.abs(res[j]))])
        keep_a = np.array(keep)
        h, hd, idx, res = h[keep_a], hd[keep_a], idx[keep_a], res[keep_a]
        idx = idx - idx.min()
        # center pair: two alike blobs at one column, one pair gap apart across the film, at
        # the hole row or one gap beyond it; of several, the brightest pair
        center_x, center_i = float("nan"), -1
        if gap > 0:
            cand = c[
                np.abs(np.abs(dd - np.asarray(r.predict(c[:, 0].reshape(-1, 1)), dtype=float).ravel())) <= 1.5 * gap
            ]
            o2 = np.argsort(cand[:, 0])
            cand = cand[o2]
            pairs: list[tuple[float, float]] = []
            for i in range(len(cand)):
                j = i + 1
                while j < len(cand) and cand[j, 0] - cand[i, 0] <= 1.5 * d:
                    dy = abs(cand[j, 1] - cand[i, 1])
                    alike = max(cand[i, 2], cand[j, 2]) <= 2.0 * min(cand[i, 2], cand[j, 2]) and max(
                        cand[i, 5], cand[j, 5]
                    ) <= 1.5 * min(cand[i, 5], cand[j, 5])
                    if abs(dy - gap) <= 0.2 * gap and alike:
                        pairs.append((float(0.5 * (cand[i, 0] + cand[j, 0])), float(min(cand[i, 5], cand[j, 5]))))
                    j += 1
            if pairs and ends is not None:
                # the center of format is the middle of the exposure by design: a pair farther
                # than one hole pitch from it is not the center pair
                mid_x = 0.5 * (ends.left + ends.right)
                near = [q for q in pairs if abs(q[0] - mid_x) <= pitch0]
                if near:
                    center_x = max(near, key=lambda q: q[1])[0]
            elif pairs:
                center_x = max(pairs, key=lambda q: q[1])[0]
            if np.isfinite(center_x):
                center_i = int(round((center_x - (x0 + 0 * p)) / p)) - int(round((h[0, 0] - x0) / p))
        out[side] = RailHoles(
            side=side,
            xy=h[:, :2].copy(),
            index=idx,
            pitch_px=p,
            scatter_px=_mad_sigma(res),
            center_x=center_x,
            center_index=center_i,
            offset_px=float(np.median(hd)),
            n_missing=int(idx.max() + 1 - len(idx)),
        )
    return out


# --------------------------------------------------------------------------- edge notches


@dataclass
class EdgeNotch:
    """An outward excursion of a format edge (a V-shaped cut-out in the format mask)."""

    side: str
    #: column of the excursion's tip and its first and last column, raster px
    x: float
    x0: float
    x1: float
    #: how far the image reaches beyond the edge curve at the tip, px
    depth_px: float


def detect_edge_notches(
    prof: FilmProfiles,
    spec: PanoramicFilmSpec,
    pitch_um: float,
    edges: FormatEdges,
    ends: ExposureEnds | None = None,
    min_depth_mm: float = 0.6,
    max_width_mm: float = 8.0,
    merge_gap_mm: float = 2.0,
) -> list[EdgeNotch]:
    """Narrow outward excursions of the two format edges, from the 8 x 8 average image."""
    s = 8
    img = prof.dec8.astype(np.float32)
    hh, ww = img.shape
    reach = int(round(spec.px(2.0, pitch_um) / s))
    min_depth = spec.px(min_depth_mm, pitch_um) / s
    max_w = spec.px(max_width_mm, pitch_um) / s
    x_lo = (ends.left if ends is not None else float(np.nanmin(edges.xc[np.isfinite(edges.top)]))) / s
    x_hi = (ends.right if ends is not None else float(np.nanmax(edges.xc[np.isfinite(edges.top)]))) / s
    cols = np.arange(int(x_lo) + 2, int(x_hi) - 2)
    out: list[EdgeNotch] = []
    for side, inward, edge_row in (("top", +1, edges.top_row), ("bottom", -1, edges.bottom_row)):
        e = edge_row((cols + 0.5) * s) / s
        exc = np.zeros(len(cols))
        for n, cx in enumerate(cols):
            r = int(round(e[n]))
            far, near = r - inward * reach, r + inward * reach
            if min(far, near) < 0 or max(far, near) >= hh:
                continue
            lo = float(
                np.median(img[min(far, r - inward * (reach // 2)) : max(far, r - inward * (reach // 2)) + 1, cx])
            )
            hi = float(np.median(img[min(r + inward * 2, near) : max(r + inward * 2, near) + 1, cx]))
            if hi - lo < 10:
                continue
            mid = 0.5 * (lo + hi)
            k = 0
            while k < reach and img[r - inward * (k + 1), cx] > mid:
                k += 1
            exc[n] = k
        base = np.median(exc)
        hot = exc - base >= min_depth
        for r0, r1 in _runs(hot):
            # widen to where the excursion returns to the base
            a, bb = r0, r1
            while a > 0 and exc[a - 1] - base >= 1:
                a -= 1
            while bb < len(cols) - 1 and exc[bb + 1] - base >= 1:
                bb += 1
            if bb - a > max_w:
                continue
            j = a + int(np.argmax(exc[a : bb + 1]))
            tip = np.flatnonzero(exc[a : bb + 1] >= exc[j] - 0.5) + a
            out.append(
                EdgeNotch(
                    side=side,
                    x=float((cols[tip].mean() + 0.5) * s),
                    x0=float(cols[a] * s),
                    x1=float((cols[bb] + 1) * s),
                    depth_px=float((exc[j] - base) * s),
                )
            )
    # one entry per excursion: fragments closer than ``merge_gap_mm`` are one notch
    merge = spec.px(merge_gap_mm, pitch_um)
    uniq: list[EdgeNotch] = []
    for nt in sorted(out, key=lambda q: (q.side, q.x)):
        if uniq and uniq[-1].side == nt.side and nt.x0 <= uniq[-1].x1 + merge:
            prev = uniq[-1]
            deeper = nt if nt.depth_px > prev.depth_px else prev
            uniq[-1] = EdgeNotch(deeper.side, deeper.x, min(prev.x0, nt.x0), max(prev.x1, nt.x1), deeper.depth_px)
            continue
        uniq.append(nt)
    return uniq


# --------------------------------------------------------------------------- the frame record


@dataclass
class FrameMeasurement:
    """Everything measured on one frame, and the datum derived from it."""

    spec: PanoramicFilmSpec
    pitch_um: float
    height: int
    width: int
    edges: FormatEdges | None
    traces: dict[str, Trace | None]
    ends: ExposureEnds | None
    holes: dict[str, RailHoles | None]
    notches: list[EdgeNotch]
    #: across-film datum in use: "traces" or "format_edges"; None when neither was found
    datum: str | None = None
    #: column of scan angle zero and how it was found ("rail_holes", "edge_notch",
    #: "exposure_center")
    center_x: float = float("nan")
    center_source: str | None = None
    problems: list[str] = field(default_factory=list)

    # -- datum
    def datum_rows(self, x: FloatArray | float) -> tuple[FloatArray, FloatArray]:
        """Rows of the two datum curves (top, bottom) at columns ``x``."""
        if self.datum == "traces":
            t, b = self.traces["top"], self.traces["bottom"]
            assert t is not None and b is not None
            return t.row(x), b.row(x)
        assert self.edges is not None
        return self.edges.top_row(x), self.edges.bottom_row(x)

    def usable_columns(self) -> tuple[float, float]:
        """Columns of the usable format: the design sector about the scan-angle zero, at the
        along-film scale of the rail-hole ladder when there is one, else the scan pitch."""
        half = 0.5 * self.spec.px(self.spec.usable_length_mm, self.pitch_um) * self.along_scale()
        return self.center_x - half, self.center_x + half

    def along_scale(self) -> float:
        """Measured over design length along the film (1 when there is no ladder)."""
        p = [h.pitch_px for h in self.holes.values() if h is not None]
        if not p or self.spec.rail_hole_pitch_mm <= 0:
            return 1.0
        return float(np.mean(p)) / self.spec.px(self.spec.rail_hole_pitch_mm, self.pitch_um)

    def _span(self, x_mid: float, x_half: float, n: int) -> FloatArray:
        """Columns at which a curve is reported: the exposure when its ends are known (a fitted
        curve is not read beyond the frame it was fitted on), else the fitted range."""
        if self.ends is not None:
            return np.linspace(self.ends.left, self.ends.right, n)
        return np.linspace(x_mid - x_half, x_mid + x_half, n)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable record (the per-frame QC record)."""
        um = self.pitch_um
        rec: dict[str, Any] = dict(
            sensor=self.spec.name,
            pitch_um=um,
            raster_size=[self.width, self.height],
            datum=self.datum,
            center_x=_f(self.center_x),
            center_source=self.center_source,
            problems=list(self.problems),
        )
        e = self.edges
        if e is not None:
            xs = self._span(e.x_mid, e.x_half, 9)
            sep = e.bottom_row(e.xc) - e.top_row(e.xc)
            ok = np.isfinite(e.top) & np.isfinite(e.bottom) & (e.xc >= xs[0]) & (e.xc <= xs[-1])
            chord_t = np.interp(xs, [xs[0], xs[-1]], [float(e.top_row(xs[0])), float(e.top_row(xs[-1]))])
            rec["format_edges"] = dict(
                separation_px=_f(e.separation_px),
                separation_mm=_f(e.separation_px * um / 1000),
                separation_end_to_end_change_px=_f(float(np.ptp(sep[ok])) if ok.any() else np.nan),
                blocks_measured=[int(np.isfinite(e.top).sum()), int(np.isfinite(e.bottom).sum())],
                columns_at_9=[_f(v) for v in xs],
                top_row_at_9=[_f(v) for v in e.top_row(xs)],
                bottom_row_at_9=[_f(v) for v in e.bottom_row(xs)],
                tilt_deg=_f(np.degrees(np.arctan2(float(e.top_row(xs[-1]) - e.top_row(xs[0])), xs[-1] - xs[0]))),
                bow_px=_f(float(np.max(np.abs(e.top_row(xs) - chord_t)))),
                ramp_top=None if e.ramp_top is None else dict(foot_px=e.ramp_top.foot_px, full_px=e.ramp_top.full_px),
                ramp_bottom=None
                if e.ramp_bottom is None
                else dict(foot_px=e.ramp_bottom.foot_px, full_px=e.ramp_bottom.full_px),
            )
        tr: dict[str, Any] = {}
        for side, t in self.traces.items():
            if t is None:
                tr[side] = None
                continue
            xs = self._span(t.x_mid, t.x_half, 9)
            chord = np.interp(xs, [xs[0], xs[-1]], [float(t.row(xs[0])), float(t.row(xs[-1]))])
            tr[side] = dict(
                support=_f(t.support),
                offset_from_edge_px=_f(t.offset_px),
                offset_from_edge_mm=_f(t.offset_px * um / 1000),
                scatter_px=_f(t.scatter_px),
                contrast_dn=_f(t.contrast),
                row_at_9=[_f(v) for v in t.row(xs)],
                bow_px=_f(float(np.max(np.abs(t.row(xs) - chord)))),
            )
        rec["traces"] = tr
        if self.traces.get("top") is not None and self.traces.get("bottom") is not None:
            t, b = self.traces["top"], self.traces["bottom"]
            assert t is not None and b is not None
            xs = self._span(t.x_mid, t.x_half, 41)
            s = b.row(xs) - t.row(xs)
            # the same on the blocks where both traces were measured: the curves are not
            # supported where a trace is missing (end tabs, a cut margin)
            d = b.rows - t.rows
            d = d[np.isfinite(d)]
            lo, hi = np.percentile(d, [2, 98]) if d.size else (np.nan, np.nan)
            rec["trace_separation"] = dict(
                median_px=_f(float(np.median(s))),
                median_mm=_f(float(np.median(s)) * um / 1000),
                range_px=_f(float(np.ptp(s))),
                blocks_with_both=int(d.size),
                measured_median_px=_f(float(np.median(d)) if d.size else np.nan),
                measured_p02_p98_px=_f(float(hi - lo)),
            )
        if self.ends is not None:
            n = self.ends
            rec["exposure"] = dict(
                left=_f(n.left),
                right=_f(n.right),
                length_px=_f(n.length_px),
                length_mm=_f(n.length_px * um / 1000),
                length_deg=_f(n.length_px * self.spec.deg_per_px(um)),
                film_level_dn=_f(n.film_level),
                auxiliary=[[_f(a), _f(b), _f(c)] for a, b, c in n.auxiliary],
            )
        hl: dict[str, Any] = {}
        for side, hole in self.holes.items():
            hl[side] = (
                None
                if hole is None
                else dict(
                    n=int(len(hole.index)),
                    n_missing=hole.n_missing,
                    pitch_px=_f(hole.pitch_px),
                    pitch_mm=_f(hole.pitch_px * um / 1000),
                    scatter_px=_f(hole.scatter_px),
                    center_x=_f(hole.center_x),
                    center_index=hole.center_index,
                    first_x=_f(float(hole.xy[0, 0])),
                    last_x=_f(float(hole.xy[-1, 0])),
                    offset_from_edge_px=_f(hole.offset_px),
                )
            )
        rec["rail_holes"] = hl
        rec["edge_notches"] = [
            dict(side=q.side, x=_f(q.x), x0=_f(q.x0), x1=_f(q.x1), depth_px=_f(q.depth_px)) for q in self.notches
        ]
        if np.isfinite(self.center_x):
            u0, u1 = self.usable_columns()
            rec["usable_format"] = dict(left=_f(u0), right=_f(u1), along_scale=_f(self.along_scale()))
        return rec


def _f(v: float) -> float | None:
    v = float(v)
    return round(v, 3) if np.isfinite(v) else None


def measure_frame(prof: FilmProfiles, spec: PanoramicFilmSpec, pitch_um: float) -> FrameMeasurement:
    """Run every detector on the stored profiles of one frame and derive its datum.

    Nothing is dropped silently: what could not be measured is listed in ``problems``.
    """
    m = FrameMeasurement(
        spec=spec,
        pitch_um=pitch_um,
        height=prof.height,
        width=prof.width,
        edges=None,
        traces={"top": None, "bottom": None},
        ends=None,
        holes={"top": None, "bottom": None},
        notches=[],
    )
    m.edges = detect_format_edges(prof, spec, pitch_um)
    if m.edges is None:
        m.problems.append("no format edges: no top / bottom pair at the format height")
        return m
    m.traces = detect_traces(prof, spec, pitch_um, m.edges)
    m.ends = detect_exposure_ends(prof, spec, pitch_um, m.edges)
    if m.ends is None:
        m.problems.append("exposure ends not found")
    m.holes = detect_rail_holes(prof, spec, pitch_um, m.edges, m.ends)
    if spec.edge_notches:
        m.notches = detect_edge_notches(prof, spec, pitch_um, m.edges, m.ends)
    # across-film datum
    both = m.traces["top"] is not None and m.traces["bottom"] is not None
    if spec.datum == "traces" and both:
        m.datum = "traces"
    else:
        m.datum = "format_edges"
        if spec.datum == "traces":
            m.problems.append("trace datum wanted, traces not found on both edges: format edges used")
    # scan-angle zero
    cx = [h.center_x for h in m.holes.values() if h is not None and np.isfinite(h.center_x)]
    if cx:
        m.center_x, m.center_source = float(np.mean(cx)), "rail_holes"
        if len(cx) == 1 and spec.rail_hole_pitch_mm > 0:
            m.problems.append("center pair found on one rail only: the zero carries half the rail-to-rail skew")
    elif m.notches and m.ends is not None:
        mid = 0.5 * (m.ends.left + m.ends.right)
        near = [q for q in m.notches if abs(q.x - mid) < 0.01 * m.ends.length_px]
        sides = sorted({q.side for q in near})
        if len(sides) > 1:
            # the cut-outs come as a set on ONE format edge, with marks near both frame ends; an
            # excursion of the other edge is a mark that touches it (a time-mark dot)
            def at_ends(side: str, ends: ExposureEnds = m.ends) -> int:
                lim = 0.05 * ends.length_px
                return sum(1 for q in m.notches if q.side == side and min(q.x - ends.left, ends.right - q.x) < lim)

            keep = max(sides, key=at_ends)
            near = [q for q in near if q.side == keep]
            m.problems.append(
                f"center notch candidates on both format edges: the {keep} edge, which has notches near the frame "
                "ends, was taken"
            )
        if near:
            m.center_x, m.center_source = max(near, key=lambda t: t.depth_px).x, "edge_notch"
    if not np.isfinite(m.center_x) and m.ends is not None:
        m.center_x, m.center_source = 0.5 * (m.ends.left + m.ends.right), "exposure_center"
        m.problems.append("no center mark: scan-angle zero is the middle of the exposure")
    return m
