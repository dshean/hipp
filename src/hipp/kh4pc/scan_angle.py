"""
Copyright (c) 2026 HIPP developers
Description: scan-angle zero and column scale of a KH-4A / KH-4B panoramic frame from the marks
    the camera prints on the film.

The rail holes of the constant-rotator camera are fixed to the camera: one ladder in each film
margin, one pitch apart, with one extra hole that marks the center of format. They give, per
frame and without any assumption about the exposure:

- the column of scan angle zero: the center pair of each rail, carried along the film
  cross-section (the normal of the datum midline) onto the midline. The two rails do not mark
  the same column: their difference is a constant of the camera (a print offset between the two
  rails), so the zero is the mean of the two, and a frame with one pair only needs that constant
  from the other frames of its camera (``rail_difference_px``);
- the scale along the film: the ladder pitch in scan px over the pitch of the specification.
  It is repeatable from frame to frame far better than its absolute value is known (the film
  drawing gives the pitch as a typical value): on 19 frames of two passes the scale of the
  frames of one camera and pass agrees to 0.004 to 0.03 %, while the four camera and pass
  groups sit 0.03 % below to 0.12 % above the nominal scale. So it is returned beside the
  nominal scale of the focal length and the scan pitch and never silently replaces it.

A camera without rail holes has its center notch, else the middle of the exposure; both are
returned with their source named and no uncertainty, because one frame cannot give one.

All positions are raster columns of the point ON THE DATUM MIDLINE; nothing here reads an
entity id, a file name or an environment variable.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hipp.kh4pc.frame_limits import FrameMeasurement
from hipp.kh4pc.restitution import ParallelDatum, frame_datum

FloatArray = NDArray[np.floating]


@dataclass
class RailLadder:
    """One rail of holes in film coordinates."""

    side: str
    n_holes: int
    #: straight ladder through the holes: pitch (arc px per index), its standard error, and the
    #: scatter of one hole about the ladder
    pitch_px: float
    pitch_sigma_px: float
    rms_px: float
    #: midline column of the center pair (nan when the rail has none) and of the ladder at the
    #: index of the pair
    pair_x: float
    ladder_x: float


@dataclass
class ScanAngleZero:
    """Scan-angle zero and column scale of one frame."""

    #: raster column, on the datum midline, of scan angle zero, and its 1-sigma (nan = unknown)
    x00: float
    sigma_x00_px: float
    #: "center_pairs" | "center_pair_one_rail" | "edge_notch" | "exposure_center"
    source: str
    #: scale along the film from the marks, scan px per degree of scan angle, and its 1-sigma
    #: (the ladder pitch only; the pitch of the specification is taken as exact); nan without a ladder
    px_per_degree: float
    sigma_px_per_degree: float
    #: scale from the focal length and the scan pitch, and marks over nominal
    nominal_px_per_degree: float
    scale_ratio: float
    #: top-rail minus bottom-rail zero, px along the midline (nan with fewer than two pairs)
    rail_difference_px: float
    #: middle of the exposure minus x00, px (a check, never the zero when a mark exists)
    exposure_mid_offset_px: float
    #: exposure to the left and to the right of the zero, degrees at the nominal scale
    extent_left_deg: float
    extent_right_deg: float
    rails: dict[str, RailLadder] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        def f(v: float, n: int = 3) -> float | None:
            return round(float(v), n) if np.isfinite(v) else None

        return dict(
            x00=f(self.x00, 2),
            sigma_x00_px=f(self.sigma_x00_px, 2),
            source=self.source,
            px_per_degree=f(self.px_per_degree, 4),
            sigma_px_per_degree=f(self.sigma_px_per_degree, 4),
            nominal_px_per_degree=f(self.nominal_px_per_degree, 4),
            scale_ratio=f(self.scale_ratio, 6),
            rail_difference_px=f(self.rail_difference_px, 2),
            exposure_mid_offset_px=f(self.exposure_mid_offset_px, 1),
            extent_left_deg=f(self.extent_left_deg, 4),
            extent_right_deg=f(self.extent_right_deg, 4),
            rails={
                k: dict(
                    n_holes=r.n_holes,
                    pitch_px=f(r.pitch_px, 4),
                    pitch_sigma_px=f(r.pitch_sigma_px, 4),
                    rms_px=f(r.rms_px, 2),
                    pair_x=f(r.pair_x, 2),
                    ladder_x=f(r.ladder_x, 2),
                )
                for k, r in self.rails.items()
            },
            flags=list(self.flags),
        )


def _column_at_arc(datum: ParallelDatum, x_origin: float, arc: float) -> float:
    """Midline column at a signed arc length from the midline point at ``x_origin``."""
    x = x_origin + arc  # the midline is within a degree of the raster rows
    for _ in range(4):
        _, a, _ = datum.film_coordinates(np.array([[x, float(datum.mid_row(x))]]), x_origin)
        x += arc - float(a[0])
    return float(x)


def scan_angle_zero(
    m: FrameMeasurement,
    datum: ParallelDatum | None = None,
    rail_difference_px: float | None = None,
    min_holes: int = 8,
) -> ScanAngleZero:
    """Scan-angle zero and column scale of a measured frame.

    ``rail_difference_px`` is the camera's top-rail minus bottom-rail zero (the median over the
    frames of the camera that have both pairs). It is used only for a frame with one pair, whose
    zero is then that pair moved by half the difference.

    Raises ``ValueError`` when the frame has no datum or nothing that marks or bounds the zero.
    """
    spec = m.spec
    datum = datum if datum is not None else frame_datum(m)
    if datum is None:
        raise ValueError("no datum: the marks cannot be carried onto the film midline")
    nominal = math.radians(1.0) * spec.focal_length_mm * 1000.0 / m.pitch_um
    flags: list[str] = []
    x_ref = 0.5 * (datum.x_min + datum.x_max)
    rails: dict[str, RailLadder] = {}
    for side, h in m.holes.items():
        if h is None or len(h.xy) < min_holes:
            continue
        xf, arc, _ = datum.film_coordinates(h.xy, x_ref)
        k = np.asarray(h.index, dtype=float)
        ok = np.ones(len(k), dtype=bool)
        for _ in range(3):
            c = np.polyfit(k[ok], arc[ok], 1)
            res = arc - np.polyval(c, k)
            sig = 1.4826 * float(np.median(np.abs(res[ok] - np.median(res[ok]))))
            ok = np.abs(res - np.median(res[ok])) <= 4.0 * sig + 1.0
        res = (arc - np.polyval(c, k))[ok]
        rms = float(np.sqrt(np.mean(res**2)))
        sxx = float(np.sum((k[ok] - k[ok].mean()) ** 2))
        pair_x = ladder_x = float("nan")
        if np.isfinite(h.center_x) and h.center_index >= 0:
            # the pair is given as a column at the row of the holes: carry it onto the midline
            row = float(np.median(h.xy[:, 1]))
            pair_x = float(datum.film_coordinates(np.array([[h.center_x, row]]), x_ref)[0][0])
            ladder_x = _column_at_arc(datum, x_ref, float(np.polyval(c, h.center_index)))
        rails[side] = RailLadder(side, int(ok.sum()), float(c[0]), rms / math.sqrt(sxx), rms, pair_x, ladder_x)

    pairs = {s: r for s, r in rails.items() if np.isfinite(r.pair_x)}
    rail_diff = float("nan")
    if len(pairs) == 2:
        x00 = 0.5 * (pairs["top"].pair_x + pairs["bottom"].pair_x)
        rail_diff = pairs["top"].pair_x - pairs["bottom"].pair_x
        # one hole is placed no better than the holes scatter about their ladder
        sigma = 0.5 * math.hypot(pairs["top"].rms_px, pairs["bottom"].rms_px)
        source = "center_pairs"
        if rail_difference_px is not None and abs(rail_diff - rail_difference_px) > 3.0 * max(sigma, 1.0):
            flags.append(
                f"rail difference {rail_diff:.1f} px against {rail_difference_px:.1f} px for the camera: "
                "one of the two pairs is not the center pair"
            )
    elif len(pairs) == 1:
        (side, r), = pairs.items()
        source = "center_pair_one_rail"
        if rail_difference_px is not None:
            x00 = r.pair_x - (0.5 if side == "top" else -0.5) * rail_difference_px
            sigma = r.rms_px
            flags.append(f"center pair on the {side} rail only: moved by half the camera's rail difference")
        else:
            x00, sigma = r.pair_x, float("nan")
            flags.append(
                f"center pair on the {side} rail only and no rail difference given: "
                "the zero is off by half the camera's rail difference"
            )
    else:
        x00, sigma = float("nan"), float("nan")
        source = m.center_source or "none"
        if np.isfinite(m.center_x):
            # a notch is cut in one format edge: carry it onto the midline like a rail mark
            row = float(datum.mid_row(m.center_x))
            if source == "edge_notch":
                side = next((q.side for q in m.notches if q.x == m.center_x), "top")
                row = float(datum.top_row(m.center_x) if side == "top" else datum.bottom_row(m.center_x))
            x00 = float(datum.film_coordinates(np.array([[m.center_x, row]]), x_ref)[0][0])
        if source == "exposure_center":
            flags.append("no center mark: the zero is the middle of the exposure")
    if not np.isfinite(x00):
        raise ValueError("no center mark and no exposure ends: the scan-angle zero is not defined")

    # scale: the ladders, weighted by their standard errors
    px_deg = sig_deg = ratio = float("nan")
    if rails and spec.rail_hole_pitch_mm > 0:
        p = np.array([r.pitch_px for r in rails.values()])
        s = np.array([max(r.pitch_sigma_px, 1e-6) for r in rails.values()])
        wgt = 1.0 / s**2
        pitch = float(np.sum(wgt * p) / np.sum(wgt))
        pitch_sigma = float(math.sqrt(1.0 / np.sum(wgt)))
        if len(p) == 2:
            pitch_sigma = max(pitch_sigma, 0.5 * abs(float(p[0] - p[1])))
        per_mm = pitch / spec.rail_hole_pitch_mm
        mm_per_deg = math.radians(1.0) * spec.focal_length_mm
        px_deg, sig_deg = per_mm * mm_per_deg, pitch_sigma / spec.rail_hole_pitch_mm * mm_per_deg
        ratio = px_deg / nominal

    mid_off = left = right = float("nan")
    if m.ends is not None:
        xe, arc_e, _ = datum.film_coordinates(
            np.array([[m.ends.left, float(datum.mid_row(m.ends.left))], [m.ends.right, float(datum.mid_row(m.ends.right))]]),
            x00,
        )
        mid_off = float(0.5 * (arc_e[0] + arc_e[1]))
        left, right = float(-arc_e[0] / nominal), float(arc_e[1] / nominal)
    return ScanAngleZero(
        x00=x00,
        sigma_x00_px=sigma,
        source=source,
        px_per_degree=px_deg,
        sigma_px_per_degree=sig_deg,
        nominal_px_per_degree=nominal,
        scale_ratio=ratio,
        rail_difference_px=rail_diff,
        exposure_mid_offset_px=mid_off,
        extent_left_deg=left,
        extent_right_deg=right,
        rails=rails,
        flags=flags,
    )
