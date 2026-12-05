"""
Copyright (c) 2026 HIPP developers
Description: film-format specification of the KH-4A / KH-4B (CORONA J-1 / J-3) panoramic
    cameras, as one object that the detectors take as an argument.

Nothing in this package reads an entity id, a file name or an environment variable to
decide what a frame is: the caller passes a ``PanoramicFilmSpec`` (one of the two below, or
its own) and the scan pitch.

Where each number comes from is stated on the field. "drawing" is the J-3 film-format
drawing (CORONA J-3 system description, figure "Film format"); "measured" is a measurement
on 7 um scans, with the number of frames; "literature" is Ghuffar et al. 2022
(arXiv:2201.07756). A value with no primary source is marked as such: treat it as a
starting value and score it on your own frames.
"""

from dataclasses import dataclass, field
from typing import Literal

INCH_MM: float = 25.4


@dataclass(frozen=True)
class TraceSpec:
    """One longitudinal trace printed beside the format ("panoramic geometry" trace)."""

    #: distance from the format edge OUTWARD to the trace center, mm
    offset_mm: float
    #: trace width, mm
    width_mm: float = 0.050


@dataclass(frozen=True)
class PanoramicFilmSpec:
    """Film format of one panoramic camera series. Lengths in mm on the film."""

    name: str
    #: lens focal length; the along-scan film coordinate divided by it is the scan angle
    focal_length_mm: float
    #: scan sector of the usable (in-focus) format, degrees
    usable_sector_deg: float
    #: image format across the film (top to bottom format edge)
    format_height_mm: float
    #: a top / bottom transition pair is taken as the format when its separation is within
    #: this fraction of ``format_height_mm`` (the film edges are about 27 % farther apart)
    format_height_tol: float
    #: exposed but out-of-focus length at EACH end of the usable format
    out_of_focus_end_mm: float
    #: clear film between the end of the panoramic exposure and an auxiliary (horizon)
    #: exposure beside it; exposure separated from the frame by a gap is never joined to it
    #: when the gap is wider than half of this
    auxiliary_clearance_mm: float
    #: auxiliary (horizon camera) format along the film
    auxiliary_format_mm: float
    #: film width
    film_width_mm: float = 70.0
    #: longitudinal traces, one entry per format edge that carries one (order is not a side:
    #: the detector finds which edge of the scan carries which)
    traces: tuple[TraceSpec, ...] = ()
    #: pitch of the rail-hole images along the film, 0 = none
    rail_hole_pitch_mm: float = 0.0
    #: diameter of a rail-hole image
    rail_hole_diameter_mm: float = 0.0
    #: the center of format carries a second hole at this distance across the film, 0 = none
    center_pair_gap_mm: float = 0.0
    #: the format edge carries V-shaped cut-outs (center of format and shrinkage marks)
    edge_notches: bool = False
    #: letters of the scan sections from the left to the right of the frame
    section_order: str = "dcba"
    #: which feature defines the across-film datum of a restituted frame
    datum: Literal["traces", "format_edges"] = "format_edges"
    #: height of the delivered image across the film: the fully exposed format, inside both
    #: soft format edges (the rows where the image level reaches its plateau)
    image_height_mm: float = 0.0
    #: pixel pitch of the restituted canvas
    canvas_pitch_um: float = 7.0
    #: free-text provenance of the numbers above
    sources: dict[str, str] = field(default_factory=dict)

    @property
    def usable_length_mm(self) -> float:
        """Length of the usable format along the film (focal length x sector)."""
        import math

        return self.focal_length_mm * math.radians(self.usable_sector_deg)

    @property
    def exposed_length_mm(self) -> float:
        """Length of the whole panoramic exposure, out-of-focus ends included."""
        return self.usable_length_mm + 2.0 * self.out_of_focus_end_mm

    def canvas_size(self) -> tuple[int, int]:
        """(width, height) of the restituted canvas, px: the usable sector along the film and
        ``image_height_mm`` across it at ``canvas_pitch_um``, both rounded to an even number."""
        if self.image_height_mm <= 0:
            raise ValueError(f"{self.name}: no image_height_mm, the canvas height is not defined")
        w = 2 * int(round(0.5 * self.usable_length_mm * 1000.0 / self.canvas_pitch_um))
        h = 2 * int(round(0.5 * self.image_height_mm * 1000.0 / self.canvas_pitch_um))
        return w, h

    def px(self, mm: float, pitch_um: float) -> float:
        """A film length in scan pixels at ``pitch_um``."""
        return mm * 1000.0 / pitch_um

    def deg_per_px(self, pitch_um: float) -> float:
        """Scan angle per pixel along the film."""
        import math

        return math.degrees(pitch_um / 1000.0 / self.focal_length_mm)


#: KH-4B (J-3 camera, missions 1101 to 1117).
KH4B = PanoramicFilmSpec(
    name="KH-4B",
    focal_length_mm=609.6,
    usable_sector_deg=70.0,
    format_height_mm=2.147 * INCH_MM,
    format_height_tol=0.03,
    out_of_focus_end_mm=0.209 * INCH_MM,
    auxiliary_clearance_mm=4.0,
    auxiliary_format_mm=0.900 * INCH_MM,
    film_width_mm=2.754 * INCH_MM,
    traces=(TraceSpec(offset_mm=0.010 * INCH_MM), TraceSpec(offset_mm=0.040 * INCH_MM)),
    rail_hole_pitch_mm=10.0,
    rail_hole_diameter_mm=0.075,
    center_pair_gap_mm=0.015 * INCH_MM,
    edge_notches=False,
    datum="traces",
    image_height_mm=54.20,
    sources={
        "image_height": "measured: the rows where the image reaches 90 % of its plateau are 54.23 to "
        "54.28 mm apart on 19 frames of two missions (the half-height edges 54.6 to 54.7 mm, the "
        "drawing 54.53 mm)",
        "format": "drawing: usable format 29.323 x 2.147 in (29.323 in is 70.00 deg at 24 in); "
        "0.209 in exposed but out of focus at each end; film 2.754 in",
        "traces": "drawing: 50 um trace 0.010 in outside one format edge and 0.040 in outside the "
        "other (the edge that also carries the 200 Hz marks)",
        "rail_holes": "drawing: 75 um holes, 'one centimeter typ', two holes 0.015 in apart at the center of format",
        "auxiliary": "drawing: horizon format 0.900 in, 0.815 in from the usable format end (0.606 in "
        "of clear film beyond the out-of-focus end); measured: 4.7 mm of clear film on the one "
        "frame where it was measured, so the clearance used to keep the two apart is 4.0 mm",
    },
)

#: KH-4A (J-1 camera, missions 1001 to 1052). No primary drawing was read: the lengths along
#: the film are carried over from KH-4B and must be scored on the frames at hand.
KH4A = PanoramicFilmSpec(
    name="KH-4A",
    focal_length_mm=609.6,
    usable_sector_deg=70.0,
    format_height_mm=55.4,
    format_height_tol=0.06,
    out_of_focus_end_mm=0.209 * INCH_MM,
    auxiliary_clearance_mm=4.0,
    auxiliary_format_mm=0.900 * INCH_MM,
    film_width_mm=2.754 * INCH_MM,
    traces=(),
    rail_hole_pitch_mm=0.0,
    edge_notches=True,
    datum="format_edges",
    image_height_mm=54.85,
    sources={
        "image_height": "measured: the rows where the image reaches 90 % of its plateau are 54.91 to "
        "54.96 mm apart on 12 frames of one mission (the half-height edges 55.3 to 55.5 mm)",
        "format": "NO PRIMARY SOURCE for the lengths along the film: KH-4B drawing values. Format "
        "height measured: 55.3 to 55.5 mm between the half-height edges on 12 frames of one "
        "mission (KH-4B frames measure 54.6 mm against 54.53 mm on the drawing)",
        "marks": "literature: V-shaped marks on the format edge, no rail holes, no traces",
    },
)
