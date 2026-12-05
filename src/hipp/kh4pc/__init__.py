"""
Copyright (c) 2026 HIPP developers
Description: KH-4A / KH-4B (CORONA) panoramic camera preprocessing: film-format
    specification, stored film profiles, frame limits and film marks.
"""

from .film_profiles import FilmProfileParams, FilmProfiles, compute_film_profiles
from .film_spec import KH4A, KH4B, PanoramicFilmSpec, TraceSpec
from .frame_limits import FrameMeasurement, measure_frame

__all__ = [
    "KH4A",
    "KH4B",
    "FilmProfileParams",
    "FilmProfiles",
    "FrameMeasurement",
    "PanoramicFilmSpec",
    "TraceSpec",
    "compute_film_profiles",
    "measure_frame",
]
