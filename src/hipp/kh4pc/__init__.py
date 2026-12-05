"""
Copyright (c) 2026 HIPP developers
Description: KH-4A / KH-4B (CORONA) panoramic camera preprocessing: film-format
    specification, stored film profiles, frame limits and film marks.
"""

from .film_profiles import FilmProfileParams, FilmProfiles, compute_film_profiles
from .film_spec import KH4A, KH4B, PanoramicFilmSpec, TraceSpec
from .frame_limits import FrameMeasurement, measure_frame
from .restitution import (
    FrameRestitution,
    ParallelDatum,
    fit_parallel_datum,
    frame_datum,
    frame_restitution,
    restitute_frame,
)

__all__ = [
    "KH4A",
    "KH4B",
    "FilmProfileParams",
    "FilmProfiles",
    "FrameMeasurement",
    "FrameRestitution",
    "ParallelDatum",
    "PanoramicFilmSpec",
    "TraceSpec",
    "compute_film_profiles",
    "fit_parallel_datum",
    "frame_datum",
    "frame_restitution",
    "measure_frame",
    "restitute_frame",
]
