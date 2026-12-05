"""
Copyright (c) 2026 HIPP developers
Description: per-frame review sheet of the KH-4A / KH-4B frame limits and film marks.

One figure per frame: the whole scan (8 x 8 average, in two halves) with every detected
limit and mark drawn on it, six windows at scan resolution (the four corners of the
exposure and the two edges at the center of format), the mean ramp of each format edge with
the trace beside it, and the shape of the edges and traces along the film. The windows are
read from the raster; everything else comes from the stored profiles and the measurement.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402
from rasterio.windows import Window  # noqa: E402

from hipp.kh4pc.film_profiles import FilmProfiles  # noqa: E402
from hipp.kh4pc.frame_limits import FrameMeasurement  # noqa: E402

C_EDGE, C_TRACE, C_END, C_USE, C_CENTER, C_HOLE, C_AUX, C_NOTCH = (
    "#ffd400",
    "#00e5ff",
    "#ff3b30",
    "#34c759",
    "#ff2dfa",
    "#ff9500",
    "#ff9500",
    "#b388ff",
)


def _draw(ax: plt.Axes, m: FrameMeasurement, x0: float, x1: float, y0: float, sx: float, sy: float, lw: float) -> None:
    """Draw the measurement on ``ax`` whose pixel (0, 0) is raster (x0, y0), scaled by sx, sy."""
    xs = np.linspace(x0, x1, 200)
    e = m.edges
    if e is not None:
        ax.plot((xs - x0) / sx, (e.top_row(xs) - y0) / sy, color=C_EDGE, lw=lw)
        ax.plot((xs - x0) / sx, (e.bottom_row(xs) - y0) / sy, color=C_EDGE, lw=lw)
    for t in m.traces.values():
        if t is not None:
            ax.plot((xs - x0) / sx, (t.row(xs) - y0) / sy, color=C_TRACE, lw=lw, ls=(0, (6, 4)))
    if m.ends is not None:
        for v in (m.ends.left, m.ends.right):
            if x0 <= v <= x1:
                ax.axvline((v - x0) / sx, color=C_END, lw=lw)
        for a, b, _ in m.ends.auxiliary:
            if b >= x0 and a <= x1:
                ax.axvspan((max(a, x0) - x0) / sx, (min(b, x1) - x0) / sx, color=C_AUX, alpha=0.18, lw=0)
    if np.isfinite(m.center_x):
        u0, u1 = m.usable_columns()
        for v, c, ls in ((u0, C_USE, "-"), (u1, C_USE, "-"), (m.center_x, C_CENTER, ":")):
            if x0 <= v <= x1:
                ax.axvline((v - x0) / sx, color=c, lw=lw, ls=ls)
    for h in m.holes.values():
        if h is not None:
            k = (h.xy[:, 0] >= x0) & (h.xy[:, 0] <= x1)
            ax.plot(
                (h.xy[k, 0] - x0) / sx,
                (h.xy[k, 1] - y0) / sy,
                "o",
                mfc="none",
                mec=C_HOLE,
                ms=7 if sx <= 2 else 3,
                mew=0.8,
            )
    for q in m.notches:
        if x0 <= q.x <= x1 and e is not None:
            row = e.top_row(q.x) if q.side == "top" else e.bottom_row(q.x)
            ax.plot((q.x - x0) / sx, (float(row) - y0) / sy, "v" if q.side == "top" else "^", color=C_NOTCH, ms=6)


def _window(
    src: rasterio.DatasetReader, cx: float, cy: float, w: int, h: int, dec: int
) -> tuple[NDArray[np.uint8], int, int]:
    x0 = int(np.clip(cx - w / 2, 0, max(src.width - w, 0)))
    y0 = int(np.clip(cy - h / 2, 0, max(src.height - h, 0)))
    w, h = min(w, src.width - x0), min(h, src.height - y0)
    a = src.read(1, window=Window(x0, y0, w, h), out_shape=(h // dec, w // dec), resampling=Resampling.average)
    return a, x0, y0


def plot_frame_sheet(
    raster_filepath: str | Path,
    prof: FilmProfiles,
    m: FrameMeasurement,
    out_path: str | Path,
    title: str = "",
    window_px: tuple[int, int] = (2400, 1800),
    window_dec: int = 3,
    dpi: int = 100,
) -> None:
    """Write the review sheet of one frame (a JPEG or PNG at most 1900 px wide)."""
    fig = plt.figure(figsize=(19, 13.2), dpi=dpi, facecolor="white")
    gs = fig.add_gridspec(5, 6, height_ratios=[1.05, 1.05, 2.0, 2.0, 1.7], hspace=0.26, wspace=0.05)
    img = prof.dec8
    hh, ww = img.shape
    for k in range(2):  # the whole scan in two halves
        ax = fig.add_subplot(gs[k, :])
        c0, c1 = (0, ww // 2) if k == 0 else (ww // 2, ww)
        ax.imshow(img[:, c0:c1], cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="bilinear")
        _draw(ax, m, c0 * 8, c1 * 8, 0, 8, 8, 0.9)
        ax.set_xlim(0, c1 - c0)
        ax.set_ylim(hh, 0)
        ax.set_xticks(np.arange(0, c1 - c0, 1250))
        ax.set_xticklabels([f"{int((c0 + t) * 8)}" for t in np.arange(0, c1 - c0, 1250)], fontsize=7)
        ax.tick_params(axis="x", pad=1, length=2)
        ax.set_yticks([])
        if k == 0:
            ax.set_title(title, fontsize=11, loc="left")
    # six windows at scan resolution
    e = m.edges
    if e is not None and m.ends is not None:
        xl, xr, xc = (
            m.ends.left,
            m.ends.right,
            m.center_x if np.isfinite(m.center_x) else 0.5 * (m.ends.left + m.ends.right),
        )
        spots = [
            ("top, left end", xl + 0.3 * window_px[0], float(e.top_row(xl))),
            ("top, center of format", xc, float(e.top_row(xc))),
            ("top, right end", xr - 0.3 * window_px[0], float(e.top_row(xr))),
            ("bottom, left end", xl + 0.3 * window_px[0], float(e.bottom_row(xl))),
            ("bottom, center of format", xc, float(e.bottom_row(xc))),
            ("bottom, right end", xr - 0.3 * window_px[0], float(e.bottom_row(xr))),
        ]
        with rasterio.open(raster_filepath) as src:
            for n, (name, cx, cy) in enumerate(spots):
                ax = fig.add_subplot(gs[2 + n // 3, 2 * (n % 3) : 2 * (n % 3) + 2])
                up = n < 3
                a, x0, y0 = _window(
                    src, cx, cy + (0.12 if up else -0.12) * window_px[1], window_px[0], window_px[1], window_dec
                )
                lo, hi = np.percentile(a, [0.5, 99.5])
                # a gamma that opens the dark film margin without washing out the image
                v = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) ** 0.5
                ax.imshow(v, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
                _draw(ax, m, x0, x0 + a.shape[1] * window_dec, y0, window_dec, window_dec, 0.8)
                ax.set_xlim(0, a.shape[1])
                ax.set_ylim(a.shape[0], 0)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{name}  (x {x0}..{x0 + a.shape[1] * window_dec}, y {y0}.., 1/{window_dec})", fontsize=8)
    # edge ramps
    ax = fig.add_subplot(gs[4, 0:2])
    if e is not None:
        for ramp, name, c in ((e.ramp_top, "top", "#1f77b4"), (e.ramp_bottom, "bottom", "#d62728")):
            if ramp is not None:
                ax.plot(
                    ramp.offsets,
                    ramp.level,
                    color=c,
                    lw=1.2,
                    label=f"{name} edge: 10 % at {ramp.foot_px:+.0f}, 90 % at {ramp.full_px:+.0f} px",
                )
        for side, c in (("top", "#1f77b4"), ("bottom", "#d62728")):
            t = m.traces.get(side)
            if t is not None:
                ax.axvline(-t.offset_px, color=c, ls=":", lw=1)
        ax.axvline(0, color="k", lw=0.6)
        ax.axhline(0.5, color="k", lw=0.4)
        ax.set_ylim(-0.2, 1.4)
        ax.set_xlabel("px into the image from the half-height edge (dotted: trace)", fontsize=8)
        ax.set_ylabel("level (0 film, 1 image)", fontsize=8)
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=7)
    # shapes along the film
    ax = fig.add_subplot(gs[4, 2:4])
    if e is not None:
        xs = np.linspace(e.x_mid - e.x_half, e.x_mid + e.x_half, 300)
        ref = np.polyval(np.polyfit(xs, 0.5 * (e.top_row(xs) + e.bottom_row(xs)), 1), xs)
        mid = 0.5 * (float(np.mean(e.top_row(xs))) + float(np.mean(e.bottom_row(xs))))
        half = 0.5 * e.separation_px
        ax.plot(xs, e.top_row(xs) - ref + half, color=C_EDGE, lw=1.2, label="top edge")
        ax.plot(xs, e.bottom_row(xs) - ref - half, color="#b8860b", lw=1.2, label="bottom edge")
        ax.plot(e.xc, e.top - np.interp(e.xc, xs, ref) + half, ".", color=C_EDGE, ms=2)
        ax.plot(e.xc, e.bottom - np.interp(e.xc, xs, ref) - half, ".", color="#b8860b", ms=2)
        for side, c in (("top", "#00a0b0"), ("bottom", "#005f6b")):
            t = m.traces.get(side)
            if t is not None:
                s = half + t.offset_px if side == "top" else -half - t.offset_px
                ax.plot(xs, t.row(xs) - ref + s, color=c, lw=1.2, ls="--", label=f"{side} trace")
        ax.set_xlabel("column; rows after removing the tilt and each curve's own offset", fontsize=8)
        ax.set_ylabel("px (down is +)", fontsize=8)
        ax.invert_yaxis()
        ax.legend(fontsize=7, ncol=2)
        ax.tick_params(labelsize=7)
        _ = mid
    # the record, as text
    ax = fig.add_subplot(gs[4, 4:6])
    ax.axis("off")
    ax.text(0, 1, _summary(m), fontsize=7.6, va="top", family="monospace", transform=ax.transAxes)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _summary(m: FrameMeasurement) -> str:
    r = m.to_dict()
    um = m.pitch_um
    L = [f"{r['sensor']}  pitch {um:.4f} um  raster {m.width} x {m.height}"]
    fe = r.get("format_edges")
    if fe:
        L.append(f"format edges: {fe['separation_px']:.1f} px = {fe['separation_mm']:.3f} mm apart")
        change = fe["separation_end_to_end_change_px"]
        L.append(f"  tilt {fe['tilt_deg']:+.3f} deg, bow {fe['bow_px']:.1f} px, separation change {change:.1f} px")
        for s in ("top", "bottom"):
            q = fe.get(f"ramp_{s}")
            if q:
                L.append(f"  {s} ramp 10 % {q['foot_px']:+.0f} px .. 90 % {q['full_px']:+.0f} px")
    for s in ("top", "bottom"):
        t = (r.get("traces") or {}).get(s)
        if t:
            off, sup = t["offset_from_edge_px"], 100 * t["support"]
            L.append(f"{s} trace: {off:.1f} px outside the edge, on {sup:.0f} % of blocks,")
            L.append(f"  scatter {t['scatter_px']:.2f} px, bow {t['bow_px']:.1f} px")
        elif m.spec.traces:
            L.append(f"{s} trace: NOT FOUND")
    ts = r.get("trace_separation")
    if ts:
        L.append(
            f"trace separation {ts['median_px']:.1f} px = {ts['median_mm']:.3f} mm (range {ts['range_px']:.1f} px)"
        )
    ex = r.get("exposure")
    if ex:
        L.append(
            f"exposure {ex['left']:.0f} .. {ex['right']:.0f} = {ex['length_px']:.0f} px = {ex['length_deg']:.2f} deg"
        )
        L.append(f"  other exposed runs: {len(ex['auxiliary'])}")
    for s in ("top", "bottom"):
        h = (r.get("rail_holes") or {}).get(s)
        if h:
            cx = "none" if h["center_x"] is None else f"{h['center_x']:.1f}"
            pitch = f"pitch {h['pitch_px']:.2f} px = {h['pitch_mm']:.4f} mm"
            L.append(f"{s} rail holes: {h['n']} (+{h['n_missing']} missing), {pitch},")
            L.append(f"  scatter {h['scatter_px']:.2f} px, center pair at x {cx}")
        elif m.spec.rail_hole_pitch_mm > 0:
            L.append(f"{s} rail holes: NOT FOUND")
    if r["edge_notches"]:
        L.append("edge notches: " + ", ".join(f"{q['side']} x {q['x']:.0f}" for q in r["edge_notches"][:6]))
    L.append(f"datum: {r['datum']};  scan-angle zero: {r['center_source']} at x {r['center_x']}")
    uf = r.get("usable_format")
    if uf:
        L.append(f"usable format {uf['left']:.0f} .. {uf['right']:.0f} (along-film scale {uf['along_scale']:.5f})")
    for p in r["problems"]:
        L.append("PROBLEM: " + p)
    return "\n".join(L)
