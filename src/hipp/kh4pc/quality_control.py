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
from hipp.kh4pc.restitution import FrameRestitution  # noqa: E402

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


# --------------------------------------------------------------------------- restitution sheet

C_CANVAS = "#39ff14"


def _canvas_outline_source(fr: FrameRestitution, n: int = 400) -> NDArray[np.floating]:
    """Source raster coordinates of the canvas border (closed polyline)."""
    w, h = fr.canvas_size
    xs = np.linspace(0, w - 1, n)
    ys = np.linspace(0, h - 1, max(n // 12, 8))
    border = np.vstack(
        [
            np.column_stack([xs, np.zeros(n)]),
            np.column_stack([np.full(len(ys), w - 1.0), ys]),
            np.column_stack([xs[::-1], np.full(n, h - 1.0)]),
            np.column_stack([np.zeros(len(ys)), ys[::-1]]),
        ]
    )
    return fr.source_points(border)


def straightened_overview(
    prof: FilmProfiles, fr: FrameRestitution, margin_px: int = 1300, step: int = 8, node: int = 64
) -> tuple[NDArray[np.uint8], float, float]:
    """The warp applied to the stored 8 x 8 average image, with ``margin_px`` canvas px of film
    kept around the canvas: (image, canvas column of its first pixel, canvas row of its first
    pixel), one pixel per ``step`` canvas px. For review only."""
    import cv2

    w, h = fr.canvas_size
    x0, y0 = -float(margin_px), -float(margin_px)
    nx, ny = int((w + 2 * margin_px) // step), int((h + 2 * margin_px) // step)
    gx = np.linspace(x0, x0 + (nx - 1) * step, max(nx * step // node, 4))
    gy = np.linspace(y0, y0 + (ny - 1) * step, max(ny * step // node, 4))
    mx, my = np.meshgrid(gx, gy)
    src = fr.source_points(np.column_stack([mx.ravel(), my.ravel()]))
    sx = cv2.resize(src[:, 0].reshape(mx.shape).astype(np.float32), (nx, ny), interpolation=cv2.INTER_LINEAR)
    sy = cv2.resize(src[:, 1].reshape(mx.shape).astype(np.float32), (nx, ny), interpolation=cv2.INTER_LINEAR)
    out = cv2.remap(
        prof.dec8, (sx - 3.5) / 8.0, (sy - 3.5) / 8.0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return out, x0, y0


def plot_restitution_sheet(
    raster_filepath: str | Path,
    prof: FilmProfiles,
    m: FrameMeasurement,
    fr: FrameRestitution,
    out_path: str | Path,
    restituted_filepath: str | Path | None = None,
    title: str = "",
    window_px: tuple[int, int] = (2400, 1500),
    window_dec: int = 3,
    dpi: int = 100,
) -> None:
    """Write the restitution review sheet of one frame (at most 1900 px wide).

    Top: the straightened scan (8 x 8 average, film margins kept) in two halves with the canvas
    drawn on it: the traces, rails and format edges must be straight and the canvas inside the
    format. Middle: six windows of the SOURCE scan at the canvas corners and the center of
    format, with the datum, the canvas border and the measured marks. Bottom: six windows of the
    DELIVERED image at the same places (when it exists): no margin, trace or mark may show.
    """
    fig = plt.figure(figsize=(19, 14.4), dpi=dpi, facecolor="white")
    gs = fig.add_gridspec(6, 6, height_ratios=[1.15, 1.15, 1.9, 1.9, 1.25, 1.25], hspace=0.24, wspace=0.05)
    w, h = fr.canvas_size
    s = fr.scale
    over, ox, oy = straightened_overview(prof, fr)
    step = 8
    ny, nx = over.shape
    holes_c = [fr.canvas_points(q.xy) for q in m.holes.values() if q is not None]
    for k in range(2):
        ax = fig.add_subplot(gs[k, :])
        c0, c1 = (0, nx // 2) if k == 0 else (nx // 2, nx)
        ax.imshow(over[:, c0:c1], cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="bilinear")
        rect_x = (np.array([0, w, w, 0, 0]) - ox) / step - c0
        rect_y = (np.array([0, 0, h, h, 0]) - oy) / step
        ax.plot(rect_x, rect_y, color=C_CANVAS, lw=1.0)
        ax.axvline(((w - 1) / 2.0 - ox) / step - c0, color=C_CENTER, lw=0.9, ls=":")
        for dy in (-0.5 * fr.datum.separation_px - fr.format_center_offset_px, 0.5 * fr.datum.separation_px - fr.format_center_offset_px):
            ax.axhline(((h - 1) / 2.0 + s * dy - oy) / step, color=C_TRACE, lw=0.5, ls=(0, (6, 6)))
        for hc in holes_c:
            ax.plot((hc[:, 0] - ox) / step - c0, (hc[:, 1] - oy) / step, "o", mfc="none", mec=C_HOLE, ms=3, mew=0.6)
        ax.set_xlim(0, c1 - c0)
        ax.set_ylim(ny, 0)
        ticks = np.arange(0, c1 - c0, 1250)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int((c0 + t) * step + ox)}" for t in ticks], fontsize=7)
        ax.tick_params(axis="x", pad=1, length=2)
        ax.set_yticks([])
        if k == 0:
            ax.set_title(
                title + "   straightened scan (1/8), canvas column on the axis; green: delivered canvas, "
                "dashed: datum, dotted: scan-angle zero",
                fontsize=10,
                loc="left",
            )
    # where the six windows sit, in canvas coordinates
    spots_c = [
        ("top left corner", 0.0, 0.0),
        ("top, scan-angle zero", (w - 1) / 2.0, 0.0),
        ("top right corner", w - 1.0, 0.0),
        ("bottom left corner", 0.0, h - 1.0),
        ("bottom, scan-angle zero", (w - 1) / 2.0, h - 1.0),
        ("bottom right corner", w - 1.0, h - 1.0),
    ]
    spots_s = fr.source_points(np.array([[c[1], c[2]] for c in spots_c]))
    outline = _canvas_outline_source(fr)
    with rasterio.open(raster_filepath) as src:
        for n, (name, _, _) in enumerate(spots_c):
            ax = fig.add_subplot(gs[2 + n // 3, 2 * (n % 3) : 2 * (n % 3) + 2])
            cx, cy = float(spots_s[n, 0]), float(spots_s[n, 1])
            a, x0, y0 = _window(src, cx, cy, window_px[0], window_px[1], window_dec)
            lo, hi = np.percentile(a, [0.5, 99.5])
            v = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) ** 0.5
            ax.imshow(v, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
            _draw(ax, m, x0, x0 + a.shape[1] * window_dec, y0, window_dec, window_dec, 0.7)
            ax.plot((outline[:, 0] - x0) / window_dec, (outline[:, 1] - y0) / window_dec, color=C_CANVAS, lw=1.3)
            xs = np.linspace(x0, x0 + a.shape[1] * window_dec, 50)
            for row in (fr.datum.top_row(xs), fr.datum.bottom_row(xs)):
                ax.plot((xs - x0) / window_dec, (row - y0) / window_dec, color="#ff3b30", lw=0.6, ls=(0, (2, 3)))
            ax.set_xlim(0, a.shape[1])
            ax.set_ylim(a.shape[0], 0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"SOURCE, {name}  (x {x0}.., y {y0}.., 1/{window_dec})", fontsize=8)
    if restituted_filepath is not None and Path(restituted_filepath).exists():
        ww, wh, dec = 1800, 760, 2
        with rasterio.open(restituted_filepath) as src:
            for n, (name, cx, cy) in enumerate(spots_c):
                ax = fig.add_subplot(gs[4 + n // 3, 2 * (n % 3) : 2 * (n % 3) + 2])
                a, x0, y0 = _window(src, cx, cy, ww, wh, dec)
                # one stretch from the interior half of the window, so a margin shows as dark
                inner = a[a.shape[0] // 2 :] if n < 3 else a[: a.shape[0] // 2]
                lo, hi = np.percentile(inner, [0.5, 99.5])
                v = np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) ** 0.7
                ax.imshow(v, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"DELIVERED, {name}  (x {x0}.., y {y0}.., {a.shape[1] * dec} x {a.shape[0] * dec} px)", fontsize=8)
    r = fr.to_dict()
    d = r["datum"]
    txt = (
        f"datum {d['source']} (degree {d['degree']}): separation {d['separation_px']} px = {d['separation_mm']} mm, "
        f"rms {d['rms_px'][0]}/{d['rms_px'][1]} px, bow {d['bow_px']} px, tilt {d['tilt_deg']} deg | "
        f"canvas {w} x {h} at {r['canvas_pitch_um']} um (scale {r['scale']}) | zero: {r['center_source']} x {r['center_x']} | "
        f"format center {r['format_center_offset_px']} px from the datum midline (scatter {r['format_center_scatter_px']}) | "
        f"plateau rows cut {r['plateau_rows_cut_px']} px | exposure beyond the canvas {r['end_clearance_px'][0]} / "
        f"{r['end_clearance_px'][1]} px | warp residual {r['warp_residual_px']} px"
        + ("".join(" | PROBLEM: " + p for p in r["problems"] + m.problems))
    )
    fig.text(0.125, 0.085, txt, fontsize=7.5, va="top", wrap=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
