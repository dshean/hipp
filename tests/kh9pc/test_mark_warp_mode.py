"""The mark strategies keep the column (shear) datum warp.

``MarkStrategy`` and ``MarkPolyStrategy`` replace their parent's x mapping with the mark warp and keep
its y mapping, which is only valid when the parent warp is a pure scale in x
(``_check_base_is_x_separable``, 2 px). The rotate datum warp moves x by about half the frame height
times the datum slope, so with it every tilted frame was refused. The two classes therefore pin
``warp_mode = "shear"``, the mode they were built and tested with.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("cv2")

from hipp.kh9pc.restitution.base import (  # noqa: E402
    Transformation,
    datum_control_points,
    tps_from_estimate,
    warp_mode_of,
)
from hipp.kh9pc.restitution.mark_strategy import MarkPolyStrategy, MarkStrategy  # noqa: E402

# skimage's thin-plate spline calls a scipy function deprecated in newer scipy (as in test_datum_control_points)
pytestmark = pytest.mark.filterwarnings("ignore:.*is deprecated in favor of.*scipy.spatial.distance.*:DeprecationWarning")


class _Tilted:
    """sklearn-like straight datum curve with a 1.4 mrad tilt."""

    def __init__(self, row0: float, slope: float = 1.4e-3):
        self.row0, self.slope = row0, slope

    def predict(self, X):
        return self.row0 + self.slope * np.asarray(X, dtype=float).ravel()


@pytest.mark.parametrize("cls", [MarkStrategy, MarkPolyStrategy])
def test_mark_strategy_accepts_a_tilted_frame(cls) -> None:
    strat = cls()
    mode = warp_mode_of(strat)
    top0, sep, width = 1000.0, 21771.0, 20000.0
    x = np.linspace(0.0, width, 100)
    # the parent warp exactly as the parent strategies build it: datum_control_points with the
    # instance's own warp mode, inverted by a thin-plate spline
    src, dst = datum_control_points(x, _Tilted(top0), _Tilted(top0 + sep), 1.0, top0, top0 + sep, mode=mode)
    base = Transformation(Path("frame.tif"), tps_from_estimate(dst, src), crop_offset=(0.0, 0.0),
                          output_size=(int(width), int(sep + 2 * top0)))
    strat._check_base_is_x_separable(base, 1.0)   # raises LadderError when the parent warp moves x
    assert mode == "shear"
