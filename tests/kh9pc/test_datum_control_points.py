"""Control points of the restitution warp (``hipp.kh9pc.restitution.base.datum_control_points``).

A scanned film strip lying at an angle on the scanner is a rigid rotation of the film. Marks
printed at the same position along the film on its two edges must land in the same canvas column
after restitution. Moving rows only (the rule until 2026-11-29) leaves them apart by the tilt
times their distance; pairing the datum points along the normal of the datum removes it.
"""

import numpy as np
import pytest

from hipp.kh9pc.restitution.base import datum_control_points, tps_from_estimate, warp_mode_of
from hipp.kh9pc.restitution.collimation_strategy import CollimationStrategy
from hipp.kh9pc.restitution.poly_strategy import PolyStrategy

# scikit-image's thin-plate spline calls a SciPy function deprecated in SciPy 1.18
pytestmark = pytest.mark.filterwarnings("ignore:.*is deprecated in favor of.*scipy.spatial.distance.*:DeprecationWarning")

W, H = 340_000.0, 21_770.0          # film length and datum separation, px
RAIL = 1_000.0                      # printed marks this far outside each datum line


class _Curve:
    """Stands in for a fitted model: ``predict`` of an (N, 1) column array."""

    def __init__(self, f):
        self.f = f

    def predict(self, x):
        return self.f(np.asarray(x, float).ravel())


def _scan_of_film(u, v, kappa, x0=5_000.0, y0=2_000.0):
    """Scan coordinates of the film point (u along the film, v across it) for a strip rotated by kappa."""
    c, s = np.cos(kappa), np.sin(kappa)
    return x0 + c * u - s * v, y0 + s * u + c * v


def _line_models(kappa):
    """The two datum lines (film v = 0 and v = H) as functions of the scan column."""
    def line(v):
        def f(x):
            # invert x = x0 + c u - s v for u, then y
            c, s = np.cos(kappa), np.sin(kappa)
            u = (x - 5_000.0 + s * v) / c
            return 2_000.0 + s * u + c * v
        return _Curve(f)
    return line(0.0), line(H)


def _canvas_columns_of_marks(kappa, mode):
    top, bot = _line_models(kappa)
    x = np.linspace(8_000.0, 8_000.0 + W, 100)
    src, dst = datum_control_points(x, top, bot, 1.0, 1_000.0, 1_000.0 + H, mode=mode)
    fwd = tps_from_estimate(src, dst)                       # scan -> canvas
    u = np.linspace(20_000.0, W - 20_000.0, 9)
    top_marks = np.column_stack(_scan_of_film(u, np.full_like(u, -RAIL), kappa))
    bot_marks = np.column_stack(_scan_of_film(u, np.full_like(u, H + RAIL), kappa))
    return fwd(top_marks)[:, 0], fwd(bot_marks)[:, 0]


@pytest.mark.parametrize("kappa", [3.5e-3, -2.0e-3])
def test_marks_on_both_film_edges_share_a_canvas_column_when_rotated(kappa: float) -> None:
    xt, xb = _canvas_columns_of_marks(kappa, "rotate")
    assert np.abs(xb - xt).max() < 0.5


@pytest.mark.parametrize("kappa", [3.5e-3, -2.0e-3])
def test_row_only_straightening_leaves_the_tilt_times_the_height(kappa: float) -> None:
    xt, xb = _canvas_columns_of_marks(kappa, "shear")
    expect = -np.tan(kappa) * (H + 2 * RAIL)                # bottom minus top
    assert np.abs((xb - xt) - expect).max() < 1.0
    assert abs(expect) > 40                                 # the case is not trivially small


def test_untilted_datum_gives_the_same_control_points_in_both_modes() -> None:
    top, bot = _line_models(0.0)
    x = np.linspace(8_000.0, 8_000.0 + W, 50)
    a = datum_control_points(x, top, bot, 0.998, 1_000.0, 22_770.0, mode="rotate")
    b = datum_control_points(x, top, bot, 0.998, 1_000.0, 22_770.0, mode="shear")
    assert np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], atol=1e-6)


def test_rotation_keeps_lengths_along_the_film() -> None:
    kappa = 3.5e-3
    top, bot = _line_models(kappa)
    x = np.linspace(8_000.0, 8_000.0 + W, 100)
    _, dst = datum_control_points(x, top, bot, 1.0, 0.0, H, mode="rotate")
    film_length = (x[-1] - x[0]) / np.cos(kappa)            # the scan columns span this much film
    assert abs((dst[:100, 0].max() - dst[:100, 0].min()) - film_length) < 0.05


def test_unknown_mode_is_refused() -> None:
    top, bot = _line_models(0.0)
    with pytest.raises(ValueError):
        datum_control_points(np.linspace(0, 1000, 5), top, bot, 1.0, 0.0, H, mode="rigid")


@pytest.mark.parametrize("cls", [PolyStrategy, CollimationStrategy])
def test_a_strategy_pickled_before_the_field_existed_is_read_as_shear(cls) -> None:
    """The default of a dataclass field lives on the CLASS. A strategy fitted before ``warp_mode``
    existed has no such instance attribute, and ``getattr`` would answer with the class default
    ("rotate") for a frame that was delivered with the row-only warp."""
    import pickle

    new = cls()
    assert warp_mode_of(new) == "rotate"
    old = pickle.loads(pickle.dumps(new))
    del old.__dict__["warp_mode"]                       # what an older pickle looks like
    assert getattr(old, "warp_mode") == "rotate"        # the trap
    assert warp_mode_of(old) == "shear"
    new.warp_mode = "shear"
    assert warp_mode_of(pickle.loads(pickle.dumps(new))) == "shear"
