"""
Copyright (c) 2026 HIPP developers
Description: Along-scan column remap for KH-9 PC restitution -- a fixed, per-sensor
    1D correction of the film column, composed INTO an existing restitution warp.

    WHAT IT CORRECTS
    ----------------
    A restituted panoramic frame is handed to a camera model in which the scan
    angle is LINEAR in the column (``column = x00 + px_per_deg * alpha``) and the
    exposure time is linear in the column too.  The film is not like that: the
    cross-track image-motion compensation modulates the film speed, so a ray at
    scan angle ``alpha`` (degrees, IMAGE frame: positive toward larger columns)
    lands at

        film_column(alpha) = x00 + px_per_deg * (1 + scale) * alpha + shape(alpha)

    where ``shape`` is a smooth per-sensor curve (about 150 px peak to peak over a
    90 deg sweep at 7 um) and ``scale`` is a small per-frame or per-sensor factor.
    This module maps between that FILM column and the IDEAL column

        ideal_column(alpha) = x00_out + px_per_deg * alpha

    and composes the map into a ``Transformation`` so that the correction costs no
    extra resampling.

    CONVENTIONS
    -----------
    * Columns are pixel INDICES as ``remap_tif_blockwise`` / ``cv2.remap`` use them:
      the centre of pixel ``i`` is at ``i``.  ``x00`` is the scan-angle-00 column in
      that convention, in the OUTPUT columns of the base product (crop applied).
    * ``alpha`` is the IMAGE-frame angle.  The camera-frame angle is
      ``sign * alpha`` with ``sign = +1`` when the scan angle increases with the
      column and ``-1`` when the image is stored 180 deg rotated.  In the image
      frame the even orders of the shape carry the sign and the cubic does not
      (both the angle and the displacement are mirrored), the convention of
      ``mark_geometry.MarkWarpModel.shape_px``.
    * The shape has no constant and no linear term: those are the phase (``x00``)
      and the scale.

    WHAT IT DOES NOT CORRECT
    ------------------------
    A function of the column alone cannot remove section seam steps, a
    row-dependent x shear between the two rails, or anything in y.  The base
    transformation's row mapping is kept exactly: the composed warp samples the
    base at the film column, same row.

    Nothing here reads a raster, an environment variable or a path.
"""

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hipp.kh9pc.kh9_image_spec import CANVAS_PITCH_UM
from hipp.kh9pc.restitution.base import Transformation
from hipp.kh9pc.restitution.mark_geometry import (
    CAMERA_SIGN,
    DISTORTION_SHAPE,
    film_modulation_sin2_px,
    nominal_px_per_deg,
)

logger = logging.getLogger(__name__)

#: Names accepted by :func:`kh9_column_remap`.
SHAPE_FORMS: tuple[str, ...] = ("fleet", "physical", "physical+cubic", "none")


@dataclass(frozen=True)
class ColumnRemap:
    """Monotonic map between the FILM column and the IDEAL (angle-linear) column.

    Attributes
    ----------
    x00:
        Column of scan angle 0 on the film (input) canvas.
    px_per_deg:
        Ideal columns per degree of scan angle (``f / pitch * pi / 180``).
    sign:
        +1 when the scan angle increases with the column, -1 when it decreases.
    shape:
        ``(a2, a3, a4)`` of the CAMERA-frame curve ``a2 A^2 + a3 A^3 + a4 A^4``
        in px, ``A`` in degrees.
    sin2_px:
        Coefficient of an additional camera-frame term ``sin2_px * sin^2(A)`` (the
        physical film-speed modulation; negative for KH-9).
    scale:
        Fractional excess of the film's px/deg over ``px_per_deg``.
    shape_gain:
        Multiplier on the whole curve.  Use it to carry a shape measured in source
        px onto a canvas at another pitch (the scan scale ``sx``); 1 otherwise.
    x00_out:
        Column of scan angle 0 on the ideal (output) canvas.  ``None`` keeps it at
        ``x00``, so a placement about the 00 column stays valid unchanged.
    label:
        Free text for provenance (sensor, shape source).
    """

    x00: float
    px_per_deg: float
    sign: float = 1.0
    shape: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sin2_px: float = 0.0
    scale: float = 0.0
    shape_gain: float = 1.0
    x00_out: float | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if self.sign not in (1.0, -1.0):
            raise ValueError(f"sign must be +1 or -1, got {self.sign!r}")
        if not (np.isfinite(self.px_per_deg) and self.px_per_deg > 0):
            raise ValueError(f"px_per_deg must be positive, got {self.px_per_deg!r}")
        if len(self.shape) != 3:
            raise ValueError(f"shape must be (a2, a3, a4), got {self.shape!r}")
        if not np.isfinite(self.x00):
            raise ValueError(f"x00 must be finite, got {self.x00!r}")

    # ---- the model ----------------------------------------------------------------
    @property
    def x00_ideal(self) -> float:
        """Column of scan angle 0 on the ideal canvas."""
        return float(self.x00 if self.x00_out is None else self.x00_out)

    @property
    def is_identity(self) -> bool:
        """True when the map changes no column (no curve, no scale, no shift)."""
        curve = self.shape_gain != 0.0 and (any(v != 0.0 for v in self.shape) or self.sin2_px != 0.0)
        return not curve and self.scale == 0.0 and self.x00_ideal == float(self.x00)

    def shape_px(self, alpha_deg: Any) -> NDArray[np.float64]:
        """The curve at an IMAGE-frame angle, in px (no phase, no scale)."""
        a = np.asarray(alpha_deg, dtype=np.float64)
        a2, a3, a4 = self.shape
        even = a2 * a**2 + a4 * a**4
        if self.sin2_px != 0.0:
            even = even + self.sin2_px * np.sin(np.deg2rad(a)) ** 2
        return np.asarray(self.shape_gain * (self.sign * even + a3 * a**3), dtype=np.float64)

    def _shape_slope(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        a2, a3, a4 = self.shape
        even = 2.0 * a2 * a + 4.0 * a4 * a**3
        if self.sin2_px != 0.0:
            even = even + self.sin2_px * np.sin(2.0 * np.deg2rad(a)) * (np.pi / 180.0)
        return np.asarray(self.shape_gain * (self.sign * even + 3.0 * a3 * a**2), dtype=np.float64)

    def film_offset(self, alpha_deg: Any) -> NDArray[np.float64]:
        """Film column minus ``x00`` at an image-frame angle."""
        a = np.asarray(alpha_deg, dtype=np.float64)
        return np.asarray(self.px_per_deg * (1.0 + self.scale) * a + self.shape_px(a), dtype=np.float64)

    def alpha_of_ideal(self, ideal_column: Any) -> NDArray[np.float64]:
        """Image-frame scan angle (deg) of an ideal column -- linear by definition."""
        return np.asarray((np.asarray(ideal_column, dtype=np.float64) - self.x00_ideal) / self.px_per_deg)

    # ---- the two directions -------------------------------------------------------
    def film_from_ideal(self, ideal_column: Any) -> NDArray[np.float64]:
        """Film column that holds the content of an ideal column (closed form).

        This is the direction an inverse warp needs: output (ideal) -> input (film).
        """
        return np.asarray(self.x00 + self.film_offset(self.alpha_of_ideal(ideal_column)), dtype=np.float64)

    def alpha_of_film(self, film_column: Any, tol_px: float = 1e-6, max_iter: int = 30) -> NDArray[np.float64]:
        """Image-frame scan angle (deg) of a film column, by Newton iteration.

        Converges to ``tol_px`` in the film column (default 1e-6 px, far inside the
        0.01 px the composition needs); raises if it does not, or if the map is not
        increasing where it is evaluated.
        """
        u = np.asarray(film_column, dtype=np.float64) - self.x00
        lin = self.px_per_deg * (1.0 + self.scale)
        a = np.asarray(u / lin, dtype=np.float64)
        err = np.full_like(a, np.inf)
        for _ in range(max(1, max_iter)):
            slope = lin + self._shape_slope(a)
            if not np.all(slope > 0):
                raise ValueError("the column remap is not monotonic over the requested columns")
            g = lin * a + self.shape_px(a) - u
            a = a - g / slope
            err = np.abs(g)
            if float(np.max(err, initial=0.0)) <= tol_px:
                break
        g = lin * a + self.shape_px(a) - u
        if float(np.max(np.abs(g), initial=0.0)) > tol_px:
            raise ValueError(f"column remap inverse did not converge to {tol_px} px "
                             f"(worst {float(np.max(np.abs(g))):.3g} px)")
        return a

    def ideal_from_film(self, film_column: Any, tol_px: float = 1e-6) -> NDArray[np.float64]:
        """Ideal column of the content at a film column (Newton, ``tol_px``)."""
        return np.asarray(self.x00_ideal + self.px_per_deg * self.alpha_of_film(film_column, tol_px))

    def correction_px(self, alpha_deg: Any) -> NDArray[np.float64]:
        """Ideal minus film column at an image-frame angle, for ``x00_out = x00``."""
        return np.asarray(self.px_per_deg * np.asarray(alpha_deg, dtype=np.float64) - self.film_offset(alpha_deg))

    def is_monotonic(self, ideal_lo: float, ideal_hi: float, samples: int = 4097) -> bool:
        """True when the film column strictly increases over ``[ideal_lo, ideal_hi]``."""
        a = self.alpha_of_ideal(np.linspace(float(ideal_lo), float(ideal_hi), int(samples)))
        return bool(np.all(self.px_per_deg * (1.0 + self.scale) + self._shape_slope(a) > 0))

    # ---- canvas bookkeeping -------------------------------------------------------
    def shifted(self, pad_left: float) -> "ColumnRemap":
        """The same map with the ideal canvas shifted ``pad_left`` columns right."""
        return dataclasses.replace(self, x00_out=self.x00_ideal + float(pad_left))

    def ideal_span(self, film_lo: float, film_hi: float) -> tuple[float, float]:
        """Ideal columns of the film columns ``film_lo`` and ``film_hi``."""
        lo, hi = self.ideal_from_film(np.array([film_lo, film_hi], dtype=np.float64))
        return float(lo), float(hi)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe record for the product's provenance."""
        return {
            "x00": float(self.x00), "x00_out": self.x00_ideal, "px_per_deg": float(self.px_per_deg),
            "sign": float(self.sign), "shape_a2_a3_a4": [float(v) for v in self.shape],
            "sin2_px": float(self.sin2_px), "scale": float(self.scale),
            "shape_gain": float(self.shape_gain), "label": self.label,
        }


def kh9_column_remap(
    sensor: str,
    x00: float,
    *,
    form: str = "fleet",
    scale: float = 0.0,
    px_per_deg: float | None = None,
    pitch_um: float = CANVAS_PITCH_UM,
    shape: dict[str, tuple[float, float, float]] | None = None,
    shape_gain: float = 1.0,
    x00_out: float | None = None,
    max_abs_scale: float = 0.01,
) -> ColumnRemap:
    """The KH-9 PC column remap for one sensor (``"F"`` forward, ``"A"`` aft).

    ``form``:
      ``"fleet"``           the calibrated per-sensor quartic ``DISTORTION_SHAPE`` (or ``shape``);
      ``"physical"``        ``-K sin^2(A)`` from the design constants alone, same for both sensors;
      ``"physical+cubic"``  the physical term plus the calibrated cubic (the Vy/h part);
      ``"none"``            no curve -- a scale-only (or identity) map, for A/B arms.

    ``scale`` is the fractional excess of the measured px/deg over the nominal one;
    0 leaves the scale to the camera model; a value beyond ``max_abs_scale`` (measured
    block values are within +-0.3 %) is refused as a unit or sign mistake.
    ``px_per_deg`` defaults to the nominal
    ``f / pitch_um`` value (3799.83 at 7 um).
    """
    if sensor not in CAMERA_SIGN:
        raise ValueError(f"unknown sensor {sensor!r} (expected one of {sorted(CAMERA_SIGN)})")
    if form not in SHAPE_FORMS:
        raise ValueError(f"unknown shape form {form!r} (expected one of {SHAPE_FORMS})")
    if not np.isfinite(scale) or abs(float(scale)) > float(max_abs_scale):
        raise ValueError(f"scale {scale!r} is outside +-{max_abs_scale} -- it is a FRACTION "
                         "(measured px/deg over nominal, minus 1), not a ratio or a percentage")
    table = DISTORTION_SHAPE if shape is None else shape
    if form in ("fleet", "physical+cubic") and sensor not in table:
        raise ValueError(f"no calibrated shape for sensor {sensor!r}")
    coeffs: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sin2 = 0.0
    if form == "fleet":
        a2, a3, a4 = (float(v) for v in table[sensor])
        coeffs = (a2, a3, a4)
    elif form in ("physical", "physical+cubic"):
        sin2 = -film_modulation_sin2_px(pitch_um)
        if form == "physical+cubic":
            coeffs = (0.0, float(table[sensor][1]), 0.0)
    return ColumnRemap(
        x00=float(x00),
        px_per_deg=float(px_per_deg) if px_per_deg else nominal_px_per_deg(pitch_um),
        sign=float(CAMERA_SIGN[sensor]),
        shape=coeffs, sin2_px=sin2, scale=float(scale), shape_gain=float(shape_gain),
        x00_out=x00_out, label=f"kh9pc {sensor} {form}",
    )


def full_content_canvas(remap: ColumnRemap, film_width: int) -> tuple[ColumnRemap, int]:
    """Shift and size the ideal canvas so every film column ``[0, film_width)`` is kept.

    Returns ``(remap, output_width)``: the remap moved right by a whole number of
    columns (never left) so the content of film column 0 lands at a column >= 0,
    and the width that holds the content of the last film column.  The 00 column
    of the result is ``remap.x00_ideal``; it differs from the input ``x00`` by the
    integer pad, which the caller must carry into its placement.
    """
    lo, hi = remap.ideal_span(0.0, float(film_width) - 1.0)
    pad = int(np.ceil(max(0.0, -lo)))
    out = remap.shifted(pad) if pad else remap
    return out, int(np.ceil(hi + pad)) + 1


def compose_column_remap(
    base: Transformation | None,
    remap: ColumnRemap | None,
    *,
    output_width: int | None = None,
) -> Transformation:
    """Compose a column remap into a restitution ``Transformation`` -- one resampling.

    ``remap`` is expressed in the OUTPUT columns of ``base`` (crop applied): film
    column = a column of the product ``base`` would write, ideal column = a column
    of the product the returned transformation writes.  For an output pixel
    ``(c, r)`` the result samples the source where ``base`` samples it for
    ``(remap.film_from_ideal(c), r)``, so the row mapping of ``base`` is kept and
    only the column is re-read.

    ``remap=None`` or an identity remap returns ``base`` ITSELF (bit-identical
    products).  The crop offset is unchanged; the output width is ``output_width``
    when given, else the base width.  Content the remap moves past either edge of
    that width is not written: use :func:`full_content_canvas`, or size the canvas
    from ``remap.ideal_span`` of the exposed columns.

    Raises ``ValueError`` when ``base`` already carries a column remap (a double
    correction) or when the remap is not increasing across the output width.
    """
    if base is None:
        raise ValueError("no base transformation to compose with")
    width = int(base.output_size[0] if output_width is None else output_width)
    if width <= 0:
        raise ValueError(f"output width must be positive, got {width}")
    if remap is None or remap.is_identity:
        if width == int(base.output_size[0]):
            return base
        return dataclasses.replace(base, output_size=(width, base.output_size[1]))
    if getattr(base.deformation, "column_remap", None) is not None:
        raise ValueError("the base transformation already carries a column remap -- refusing to "
                         "correct the along-scan curve twice")
    if not remap.is_monotonic(0.0, float(width - 1)):
        raise ValueError("the column remap is not monotonic across the output width -- refusing "
                         "(a folded x mapping would duplicate terrain)")

    crop_x = float(base.crop_offset[0])
    base_def = base.deformation

    def deformation(coords: NDArray[np.float32]) -> NDArray[np.float32]:
        # coords arrive with crop_offset already added: (ideal column + crop_x, canvas row).
        # float64 inside: a float32 column past 2**18 only resolves 1/32 px.
        c = np.asarray(coords)
        x_film = remap.film_from_ideal(c[:, 0].astype(np.float64) - crop_x) + crop_x
        probe = np.column_stack([x_film, c[:, 1].astype(np.float64)])
        return base_def(probe)  # type: ignore[arg-type]

    deformation.column_remap = remap  # type: ignore[attr-defined]
    logger.info("column remap composed: %s", remap.to_dict())
    return Transformation(base.raster_filepath, deformation,
                          crop_offset=base.crop_offset,
                          output_size=(width, base.output_size[1]))
