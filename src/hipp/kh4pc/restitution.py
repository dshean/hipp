"""
Copyright (c) 2026 HIPP developers
Description: restitution of a KH-4A / KH-4B panoramic frame: the measured frame is taken onto a
    straight canvas of one fixed size per film specification.

The steps are those of the KH-9 restitution, with the film specification as an argument:

1. Datum. Two smooth PARALLEL curves a constant distance apart (``fit_parallel_datum``): the two
   longitudinal traces where the film carries them (they are exposed through the lens and are
   parallel to a fraction of a pixel), else the two format edges. One shared shape is fitted to
   both curves, so a curve is supported along the whole frame even where one of the two is
   missing (end tabs, a damaged margin).
2. Across the film the canvas is centered on the fully exposed format: the middle of the two
   rows where the image reaches its plateau, measured as ONE offset per frame from the datum
   midline. The canvas height is the design value of the specification, inside both soft
   format edges, so no film margin, trace or mark is delivered.
3. Along the film the canvas is the usable sector of the specification about the scan-angle
   zero of the frame (center mark), so the out-of-focus ends and any auxiliary exposure beside
   the frame stay outside.
4. Warp. The control points of ``hipp.kh9pc.restitution.base.datum_control_points`` in "rotate"
   mode: every film cross-section (the normal of the datum) becomes one canvas column, columns
   are arc length along the datum, so the bow and tilt of the scanned film are removed by a
   local rotation and nothing is sheared. The scale is the scan pitch over the canvas pitch,
   the same along and across the film.

Nothing here reads an entity id, a file name or an environment variable.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hipp.image import remap_tif_blockwise
from hipp.kh4pc.frame_limits import FrameMeasurement, fit_parallel_curves
from hipp.kh9pc.restitution.base import Transformation, datum_control_points, tps_from_estimate

FloatArray = NDArray[np.floating]


def _mad_sigma(v: FloatArray) -> float:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


class _Curve:
    """A datum curve with the ``predict`` interface the control-point builder expects."""

    def __init__(self, coef: FloatArray, x_mid: float, x_half: float, shift: float) -> None:
        self.coef, self.x_mid, self.x_half, self.shift = np.asarray(coef, dtype=float), x_mid, x_half, shift

    def __call__(self, x: FloatArray | float) -> FloatArray:
        return np.polyval(self.coef, (np.asarray(x, dtype=float) - self.x_mid) / self.x_half) + self.shift

    def predict(self, x: FloatArray) -> FloatArray:
        return self(np.asarray(x, dtype=float).ravel())


@dataclass
class ParallelDatum:
    """Two parallel curves: one midline polynomial and a constant separation (rows)."""

    #: what the curves are: "traces" or "format_edges"
    source: str
    #: midline polynomial in u = (x - x_mid) / x_half, highest power first
    coef: FloatArray
    x_mid: float
    x_half: float
    separation_px: float
    #: columns the fit is supported on
    x_min: float
    x_max: float
    #: RMS and largest residual of the measured rows about each curve, inliers only, and counts
    rms_top_px: float
    rms_bottom_px: float
    max_top_px: float
    max_bottom_px: float
    n_top: int
    n_bottom: int
    n_rejected: int

    def mid_row(self, x: FloatArray | float) -> FloatArray:
        return np.polyval(self.coef, (np.asarray(x, dtype=float) - self.x_mid) / self.x_half)

    def top_row(self, x: FloatArray | float) -> FloatArray:
        return self.mid_row(x) - 0.5 * self.separation_px

    def bottom_row(self, x: FloatArray | float) -> FloatArray:
        return self.mid_row(x) + 0.5 * self.separation_px

    @property
    def top_model(self) -> _Curve:
        return _Curve(self.coef, self.x_mid, self.x_half, -0.5 * self.separation_px)

    @property
    def bottom_model(self) -> _Curve:
        return _Curve(self.coef, self.x_mid, self.x_half, +0.5 * self.separation_px)

    def film_coordinates(self, source_xy: FloatArray, x_origin: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Raster points in the coordinates of the film: for each point the column of the foot of
        its normal on the datum midline, the arc length along the midline from the midline point
        at column ``x_origin`` to that foot, and the signed distance from the midline (positive
        toward the bottom curve). All in raster px."""
        p = np.asarray(source_xy, dtype=float).reshape(-1, 2)
        # foot of the normal from each point on the midline: Newton steps on the column
        xf = p[:, 0].copy()
        h = 1.0
        for _ in range(6):
            y = self.mid_row(xf)
            s = (self.mid_row(xf + h) - self.mid_row(xf - h)) / (2 * h)
            xf = xf + ((p[:, 0] - xf) + s * (p[:, 1] - y)) / (1.0 + s * s)
        y = self.mid_row(xf)
        s = (self.mid_row(xf + h) - self.mid_row(xf - h)) / (2 * h)
        dist = ((p[:, 1] - y) - s * (p[:, 0] - xf)) / np.sqrt(1.0 + s * s)
        grid = np.linspace(min(self.x_min, xf.min(), x_origin), max(self.x_max, xf.max(), x_origin), 4001)
        sl = np.gradient(self.mid_row(grid), grid)
        seg = np.sqrt(1.0 + sl**2)
        arc = np.concatenate(([0.0], np.cumsum(0.5 * (seg[1:] + seg[:-1]) * np.diff(grid))))
        arc = arc - np.interp(x_origin, grid, arc)
        return xf, np.interp(xf, grid, arc), dist

    def bow_px(self) -> float:
        """Largest departure of the midline from its chord over the supported columns."""
        x = np.linspace(self.x_min, self.x_max, 201)
        y = self.mid_row(x)
        return float(np.max(np.abs(y - np.interp(x, [x[0], x[-1]], [y[0], y[-1]]))))

    def tilt_deg(self) -> float:
        y0, y1 = float(self.mid_row(self.x_min)), float(self.mid_row(self.x_max))
        return float(np.degrees(np.arctan2(y1 - y0, self.x_max - self.x_min)))


def fit_parallel_datum(
    x: FloatArray,
    top: FloatArray,
    bottom: FloatArray,
    source: str,
    degree: int = 6,
    min_tol_px: float = 3.0,
    tol_sigma: float = 4.0,
    x_range: tuple[float, float] | None = None,
) -> ParallelDatum | None:
    """One midline polynomial and one separation through measured top and bottom rows.

    ``top`` and ``bottom`` are rows at the columns ``x`` (nan where not measured). The model is
    ``top = mid(x) - sep / 2``, ``bottom = mid(x) + sep / 2``: the curves are a constant ROW
    distance apart, which differs from a constant normal distance by ``sep * slope**2 / 2``
    (0.1 px for an 8000 px separation at a slope of 0.005). Rows farther than ``tol_sigma``
    robust sigmas (at least ``min_tol_px``) from the fit are dropped and the fit repeated.
    The fit itself is ``frame_limits.fit_parallel_curves``. Returns None when fewer than
    ``3 * (degree + 1)`` rows support either curve.
    """
    x = np.asarray(x, dtype=float)
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    inside = np.ones(len(x), dtype=bool) if x_range is None else (x >= x_range[0]) & (x <= x_range[1])
    top, bottom = np.where(inside, top, np.nan), np.where(inside, bottom, np.nan)
    fin_t, fin_b = np.isfinite(top), np.isfinite(bottom)
    need = 3 * (degree + 1)
    if fin_t.sum() < need or fin_b.sum() < need:
        return None
    xs = x[fin_t | fin_b]
    x_mid, x_half = 0.5 * (xs.min() + xs.max()), max(0.5 * (xs.max() - xs.min()), 1.0)
    fit = fit_parallel_curves(x, top, x, bottom, x_mid, x_half, degree, min_tol_px, tol_sigma, min_rows=need)
    if fit is None:
        return None
    coef, sep, ok_t, ok_b, res_t, res_b = fit
    # the columns the datum is supported on: where a kept row of either curve lies
    xk = x[ok_t | ok_b]
    return ParallelDatum(
        source=source,
        coef=coef,
        x_mid=float(x_mid),
        x_half=float(x_half),
        separation_px=sep,
        x_min=float(xk.min()),
        x_max=float(xk.max()),
        rms_top_px=float(np.sqrt(np.mean(res_t[ok_t] ** 2))),
        rms_bottom_px=float(np.sqrt(np.mean(res_b[ok_b] ** 2))),
        max_top_px=float(np.max(np.abs(res_t[ok_t]))),
        max_bottom_px=float(np.max(np.abs(res_b[ok_b]))),
        n_top=int(ok_t.sum()),
        n_bottom=int(ok_b.sum()),
        n_rejected=int(fin_t.sum() + fin_b.sum() - ok_t.sum() - ok_b.sum()),
    )


def frame_datum(m: FrameMeasurement, degree_traces: int = 6, degree_edges: int = 3) -> ParallelDatum | None:
    """The parallel datum of a measured frame: its traces when both were found, else its edges.

    The trace rows scatter by a fraction of a pixel, so their shared curve can follow the film
    (degree 6); the format edges are soft and move with the scene by 10 to 20 px per block, so
    their shared curve is kept stiff (degree 3).
    """
    if m.edges is None:
        return None
    rng = None if m.ends is None else (m.ends.left, m.ends.right)
    t, b = m.traces.get("top"), m.traces.get("bottom")
    if m.datum == "traces" and t is not None and b is not None:
        d = fit_parallel_datum(t.xc, t.rows, b.rows, "traces", degree=degree_traces, x_range=rng)
        if d is not None:
            return d
    e = m.edges
    return fit_parallel_datum(e.xc, e.top, e.bottom, "format_edges", degree=degree_edges, min_tol_px=25.0, x_range=rng)


@dataclass
class FrameRestitution:
    """The canvas placement and the warp of one frame."""

    datum: ParallelDatum
    #: scan pitch and canvas pitch, um; scale = scan / canvas (source px -> canvas px)
    scan_pitch_um: float
    canvas_pitch_um: float
    #: canvas (width, height), px
    canvas_size: tuple[int, int]
    #: source column of scan angle zero and how it was found
    center_x: float
    center_source: str | None
    #: row offset of the center of the fully exposed format from the datum midline, source px
    #: (positive toward the bottom), with its robust scatter over the column blocks and the
    #: two parts it is made of: the half-height edge midline and half the ramp asymmetry
    format_center_offset_px: float
    format_center_scatter_px: float
    edge_mid_offset_px: float
    ramp_asymmetry_px: float
    #: rows between the two plateau (90 %) rows of the format, source px, and the canvas height
    #: in source px: their difference is what the canvas cuts (positive) or keeps beyond (negative)
    plateau_height_px: float
    canvas_height_src_px: float
    #: canvas columns left of / right of the exposure ends (negative: the canvas reaches beyond
    #: the exposure), source px; nan when the ends are unknown
    end_clearance_px: tuple[float, float]
    #: how far the measured datum reaches beyond the canvas at its less supported end, source
    #: px (negative: the datum is extrapolated over that many canvas columns)
    datum_support_px: float
    #: median departure of the format edges from the datum over the last 3 % of the canvas at
    #: each end, against the same over the whole frame, source px: a check of the datum where
    #: it is extrapolated (the edges scatter by several px per block); nan when not measured
    end_edge_deviation_px: tuple[float, float]
    transformation: Transformation
    #: largest distance between the datum curves and where the warp puts them, source px
    warp_residual_px: float
    problems: list[str] = field(default_factory=list)

    @property
    def scale(self) -> float:
        return self.scan_pitch_um / self.canvas_pitch_um

    def source_points(self, canvas_xy: FloatArray) -> FloatArray:
        """Source raster coordinates of canvas pixel coordinates, shape (n, 2)."""
        return np.asarray(self.transformation.inverse_remap(np.asarray(canvas_xy, dtype=np.float64)), dtype=float)

    def canvas_points(self, source_xy: FloatArray) -> FloatArray:
        """Canvas pixel coordinates of source raster coordinates, shape (n, 2).

        Closed form of the warp (arc length along the datum midline, signed distance from it),
        exact on the datum; used for marks, which lie within a few hundred px of the frame.
        """
        xf, arc, dist = self.datum.film_coordinates(source_xy, self.center_x)
        w, hgt = self.canvas_size
        cx = (w - 1) / 2.0 + self.scale * arc
        cy = (hgt - 1) / 2.0 + self.scale * (dist - self.format_center_offset_px)
        return np.column_stack([cx, cy])

    def to_dict(self) -> dict[str, Any]:
        d = self.datum
        r = lambda v: None if not np.isfinite(v) else round(float(v), 3)  # noqa: E731
        return dict(
            warp_mode=self.transformation.warp_mode,
            datum=dict(
                source=d.source,
                degree=len(d.coef) - 1,
                separation_px=r(d.separation_px),
                separation_mm=r(d.separation_px * self.scan_pitch_um / 1000),
                rms_px=[r(d.rms_top_px), r(d.rms_bottom_px)],
                max_px=[r(d.max_top_px), r(d.max_bottom_px)],
                rows_used=[d.n_top, d.n_bottom],
                rows_rejected=d.n_rejected,
                bow_px=r(d.bow_px()),
                tilt_deg=r(d.tilt_deg()),
                columns=[r(d.x_min), r(d.x_max)],
            ),
            scan_pitch_um=r(self.scan_pitch_um),
            canvas_pitch_um=r(self.canvas_pitch_um),
            scale=round(self.scale, 6),
            canvas_size=list(self.canvas_size),
            canvas_center_px=[(self.canvas_size[0] - 1) / 2.0, (self.canvas_size[1] - 1) / 2.0],
            center_x=r(self.center_x),
            center_source=self.center_source,
            format_center_offset_px=r(self.format_center_offset_px),
            format_center_scatter_px=r(self.format_center_scatter_px),
            edge_mid_offset_px=r(self.edge_mid_offset_px),
            ramp_asymmetry_px=r(self.ramp_asymmetry_px),
            plateau_height_px=r(self.plateau_height_px),
            canvas_height_src_px=r(self.canvas_height_src_px),
            plateau_rows_cut_px=r(self.plateau_height_px - self.canvas_height_src_px),
            end_clearance_px=[r(self.end_clearance_px[0]), r(self.end_clearance_px[1])],
            datum_support_px=r(self.datum_support_px),
            end_edge_deviation_px=[r(self.end_edge_deviation_px[0]), r(self.end_edge_deviation_px[1])],
            warp_residual_px=r(self.warp_residual_px),
            crop_offset=[float(self.transformation.crop_offset[0]), float(self.transformation.crop_offset[1])],
            source_raster=str(self.transformation.raster_filepath),
            problems=list(self.problems),
        )


def frame_restitution(
    m: FrameMeasurement,
    raster_filepath: str | Path,
    datum: ParallelDatum | None = None,
    n_sections: int = 97,
    warp_mode: str = "rotate",
    center_x: float | None = None,
) -> FrameRestitution:
    """Canvas placement and warp of a measured frame (nothing is read or written).

    ``center_x`` is the midline column of scan angle zero when the caller has a better one than
    the frame's own (``hipp.kh4pc.scan_angle.scan_angle_zero``: a mark carried onto the midline,
    a one-rail frame corrected with its camera's rail difference).

    Raises ``ValueError`` when the frame has no datum or no scan-angle zero: a frame is never
    delivered on a guessed geometry.
    """
    spec = m.spec
    if center_x is not None:
        m = dataclasses.replace(m, center_x=float(center_x))
    if m.edges is None:
        raise ValueError("no format edges: the frame cannot be placed")
    datum = datum if datum is not None else frame_datum(m)
    if datum is None:
        raise ValueError("no datum: neither the traces nor the format edges support a parallel pair of curves")
    if not np.isfinite(m.center_x):
        raise ValueError("no scan-angle zero: the frame cannot be placed along the film")
    problems: list[str] = []
    if spec.datum == "traces" and datum.source != "traces":
        problems.append("trace datum wanted, format edges used")
    scale = m.pitch_um / spec.canvas_pitch_um
    w, hgt = spec.canvas_size()
    e = m.edges
    # center of the fully exposed format against the datum midline, one number per frame
    inside = np.ones(len(e.xc), dtype=bool) if m.ends is None else (e.xc >= m.ends.left) & (e.xc <= m.ends.right)
    off_blocks = 0.5 * (e.top + e.bottom) - datum.mid_row(e.xc)
    off_blocks = off_blocks[np.isfinite(off_blocks) & inside]
    if off_blocks.size < 10:
        raise ValueError("format edges measured on fewer than 10 column blocks: the frame cannot be centered")
    edge_mid = float(np.median(off_blocks))
    full_t = e.ramp_top.full_px if e.ramp_top is not None else float("nan")
    full_b = e.ramp_bottom.full_px if e.ramp_bottom is not None else float("nan")
    if np.isfinite(full_t) and np.isfinite(full_b):
        asym = 0.5 * (full_t - full_b)
        plateau = float(np.nanmedian((e.bottom - e.top)[inside])) - full_t - full_b
    else:
        asym, plateau = 0.0, float("nan")
        problems.append("edge ramps not measured: the canvas is centered on the half-height edges")
    off = edge_mid + asym
    # control points: sections of the datum about the scan-angle zero, a little beyond the canvas
    half = 0.5 * w / scale
    # ... as far beyond it as the datum was measured, at most 2 % of the half width
    avail = min(m.center_x - half - datum.x_min, datum.x_max - (m.center_x + half))
    reach = half + float(np.clip(avail, 0.0, 0.02 * half))
    x = np.linspace(m.center_x - reach, m.center_x + reach, n_sections)
    cy = (hgt - 1) / 2.0
    top_dst = cy + scale * (-0.5 * datum.separation_px - off)
    bot_dst = cy + scale * (+0.5 * datum.separation_px - off)
    src, dst = datum_control_points(x, datum.top_model, datum.bottom_model, scale, top_dst, bot_dst, mode=warp_mode)
    if warp_mode == "rotate":
        # more control points on each straight cross-section (the chord between its two datum
        # points): between the datum curves the spline then follows the film cross-section
        # instead of its own minimum-bending path (1 px at the quarter heights otherwise)
        n = len(x)
        extra_src, extra_dst = [], []
        for t in (0.25, 0.5, 0.75):
            extra_src.append(src[:n] + t * (src[n:] - src[:n]))
            extra_dst.append(dst[:n] + t * (dst[n:] - dst[:n]))
        src, dst = np.vstack([src, *extra_src]), np.vstack([dst, *extra_dst])
    deformation = tps_from_estimate(dst, src)
    tf = Transformation(
        raster_filepath=Path(raster_filepath),
        deformation=deformation,
        crop_offset=(float(m.center_x * scale - (w - 1) / 2.0), 0.0),
        output_size=(w, hgt),
        warp_mode=warp_mode,
    )
    # the warp against the datum between the control sections
    xs = np.linspace(m.center_x - half, m.center_x + half, 4 * n_sections + 1)
    chk_src, chk_dst = datum_control_points(
        xs, datum.top_model, datum.bottom_model, scale, top_dst, bot_dst, mode=warp_mode
    )
    got = np.asarray(deformation(chk_dst), dtype=float)
    resid = float(np.max(np.hypot(got[:, 0] - chk_src[:, 0], got[:, 1] - chk_src[:, 1])))
    if m.ends is not None:
        clear = (m.center_x - half - m.ends.left, m.ends.right - (m.center_x + half))
        if min(clear) < 0:
            problems.append("the usable sector about the scan-angle zero reaches beyond the exposure")
    else:
        clear = (float("nan"), float("nan"))
    if avail < 0:
        problems.append(f"the canvas reaches {-avail:.0f} px beyond the columns the datum was measured on")
    # the datum against the format edges in the last 3 % of the canvas at each end: where the
    # datum is extrapolated (traces hidden under the end tabs) the edges still follow the film
    dev_t = e.top - datum.top_row(e.xc)
    dev_b = e.bottom - datum.bottom_row(e.xc)
    dev = np.concatenate([dev_t - np.nanmedian(dev_t[inside]), dev_b - np.nanmedian(dev_b[inside])])
    xx = np.concatenate([e.xc, e.xc])
    zone = 0.06 * half
    end_dev = []
    for lo, hi in ((m.center_x - half, m.center_x - half + zone), (m.center_x + half - zone, m.center_x + half)):
        v = dev[(xx >= lo) & (xx <= hi) & np.isfinite(dev)]
        end_dev.append(float(np.median(v)) if v.size >= 5 else float("nan"))
    return FrameRestitution(
        datum=datum,
        scan_pitch_um=m.pitch_um,
        canvas_pitch_um=spec.canvas_pitch_um,
        canvas_size=(w, hgt),
        center_x=float(m.center_x),
        center_source=m.center_source,
        format_center_offset_px=float(off),
        format_center_scatter_px=_mad_sigma(off_blocks),
        edge_mid_offset_px=edge_mid,
        ramp_asymmetry_px=float(asym),
        plateau_height_px=plateau,
        canvas_height_src_px=float(hgt / scale),
        end_clearance_px=(float(clear[0]), float(clear[1])),
        datum_support_px=float(avail),
        end_edge_deviation_px=(end_dev[0], end_dev[1]),
        transformation=tf,
        warp_residual_px=resid,
        problems=problems,
    )


def restitute_frame(fr: FrameRestitution, output_path: str | Path, block_size: int = 2**13, lowres_step: int = 100) -> None:
    """Write the restituted frame (the output appears under its name only when complete)."""
    tf = fr.transformation
    remap_tif_blockwise(
        tf.raster_filepath,
        output_path,
        tf.inverse_remap,
        tf.output_size,
        block_size=block_size,
        lowres_step=lowres_step,
    )
