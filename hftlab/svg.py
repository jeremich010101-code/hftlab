"""Tiny dependency-free SVG chart helpers for self-contained reports and the dashboard.

Design rules (reference palette, validated): fixed categorical order blue / orange / aqua; thin 2px
lines; recessive hairline grid; one y-axis per chart (no dual axes); legends for >= 2 series; every
mark carries a <title> so hovering shows its value even offline.
"""
from __future__ import annotations

import html
import math

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
GOOD, CRIT, MUTED, GRID, AXIS, INK2 = "#0ca30c", "#d03b3b", "#898781", "#e1e0d9", "#c3c2b7", "#52514e"


def _nice(lo, hi, n=5):
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0, 1]
    if hi == lo:
        hi = lo + 1 if lo == 0 else lo + abs(lo) * 0.1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5 and len(ticks) < 20:
        ticks.append(round(v, 12))
        v += step
    return ticks


def _fmt(v):
    if v is None:
        return "n/a"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.0f}k"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"


def _clean(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None and math.isfinite(x) and math.isfinite(y)]
    return pts


def line_chart(series: list[dict], title: str, xlabel: str = "", ylabel: str = "", w=560, h=260, xfmt=None,
               diag=False, ylim=None, hline=None, step=False, xlim=None, vline=None) -> str:
    """series: [{name, x: [...], y: [...], color?, dash?}]; vline = (x, label) draws a dashed vertical marker"""
    allp = [p for s in series for p in _clean(s["x"], s["y"])]
    if not allp:
        return f'<div class="chart-empty"><b>{html.escape(title)}</b><br>not available</div>'
    ml, mr, mt, mb = 56, 14, 30, 40
    xs = [p[0] for p in allp]
    ys = [p[1] for p in allp]
    x0, x1 = xlim or (min(xs), max(xs))
    y0, y1 = ylim or (min(ys + ([hline] if hline is not None else [])), max(ys + ([hline] if hline is not None else [])))
    if x1 == x0:
        x1 = x0 + 1
    yt = _nice(y0, y1)
    y0, y1 = (min(yt[0], y0), max(yt[-1], y1)) if not ylim else (y0, y1)
    if y1 == y0:
        y1 = y0 + 1
    X = lambda v: ml + (v - x0) / (x1 - x0) * (w - ml - mr)
    Y = lambda v: h - mb - (v - y0) / (y1 - y0) * (h - mt - mb)
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(title)}">',
         f'<text x="{ml}" y="18" class="ct">{html.escape(title)}</text>']
    for v in yt:
        if y0 <= v <= y1:
            o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}" stroke-width="1"/>'
                     f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" class="tk" text-anchor="end">{_fmt(v)}</text>')
    for v in _nice(x0, x1, 5):
        if x0 <= v <= x1:
            lab = xfmt(v) if xfmt else _fmt(v)
            o.append(f'<text x="{X(v):.1f}" y="{h - mb + 16}" class="tk" text-anchor="middle">{html.escape(lab)}</text>')
    o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{h - mb}" y2="{h - mb}" stroke="{AXIS}"/>')
    if diag:
        o.append(f'<line x1="{X(max(x0, y0)):.1f}" y1="{Y(max(x0, y0)):.1f}" x2="{X(min(x1, y1)):.1f}" y2="{Y(min(x1, y1)):.1f}" stroke="{MUTED}" stroke-dasharray="4 4"/>')
    if hline is not None and y0 <= hline <= y1:
        o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}" stroke="{MUTED}" stroke-dasharray="4 4"/>')
    if vline is not None and x0 <= vline[0] <= x1:
        o.append(f'<line x1="{X(vline[0]):.1f}" x2="{X(vline[0]):.1f}" y1="{mt}" y2="{h - mb}" stroke="{INK2}" stroke-dasharray="3 3"/>'
                 f'<text x="{X(vline[0]) + 4:.1f}" y="{mt + 10}" class="tk">{html.escape(vline[1])}</text>')
    for i, s in enumerate(series):
        pts = _clean(s["x"], s["y"])
        if not pts:
            continue
        c = s.get("color", SERIES[i % len(SERIES)])
        if len(pts) > 1500:
            k = len(pts) / 1500
            pts = [pts[int(j * k)] for j in range(1500)] + [pts[-1]]
        if step:
            d = f"M{X(pts[0][0]):.1f},{Y(pts[0][1]):.1f}" + "".join(f"H{X(a):.1f}V{Y(b):.1f}" for a, b in pts[1:])
        else:
            d = "M" + "L".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts)
        dash = ' stroke-dasharray="5 3"' if s.get("dash") else ""
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"{dash}><title>{html.escape(s["name"])}</title></path>')
        if len(pts) <= 40:
            for a, b in pts:
                o.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4" fill="{c}" stroke="#fcfcfb" stroke-width="2">'
                         f'<title>{html.escape(s["name"])}: {xfmt(a) if xfmt else _fmt(a)} → {_fmt(b)}</title></circle>')
    if xlabel:
        o.append(f'<text x="{(ml + w - mr) / 2}" y="{h - 6}" class="al" text-anchor="middle">{html.escape(xlabel)}</text>')
    if ylabel:
        o.append(f'<text x="12" y="{(mt + h - mb) / 2}" class="al" text-anchor="middle" transform="rotate(-90 12 {(mt + h - mb) / 2})">{html.escape(ylabel)}</text>')
    o.append("</svg>")
    leg = ""
    if len(series) >= 2:
        leg = '<div class="legend">' + "".join(
            f'<span><i style="background:{s.get("color", SERIES[i % len(SERIES)])}"></i>{html.escape(s["name"])}</span>' for i, s in enumerate(series)) + "</div>"
    return '<figure class="fig">' + "".join(o) + leg + "</figure>"


def bar_chart(labels: list[str], values: list[float], title: str, ylabel="", w=560, h=240, color=None, signed=False, fmt=None) -> str:
    vals = [v if v is not None and math.isfinite(v) else 0.0 for v in values]
    if not vals:
        return f'<div class="chart-empty"><b>{html.escape(title)}</b><br>not available</div>'
    ml, mr, mt, mb = 56, 10, 30, 46
    lo, hi = min(0, min(vals)), max(0, max(vals))
    yt = _nice(lo, hi)
    lo, hi = min(yt[0], lo), max(yt[-1], hi)
    if hi == lo:
        hi = lo + 1
    Y = lambda v: h - mb - (v - lo) / (hi - lo) * (h - mt - mb)
    n = len(vals)
    bw = (w - ml - mr) / n
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(title)}">',
         f'<text x="{ml}" y="18" class="ct">{html.escape(title)}</text>']
    for v in yt:
        o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{ml - 6}" y="{Y(v) + 4:.1f}" class="tk" text-anchor="end">{_fmt(v)}</text>')
    every = max(1, n // 12)
    for i, (lab, v) in enumerate(zip(labels, vals)):
        c = color or SERIES[0]
        if signed:
            c = SERIES[0] if v >= 0 else SERIES[1]
        x = ml + i * bw + max(bw * 0.12, 1)
        bwi = max(bw * 0.76, 1)
        y_top, y_bot = Y(max(v, 0)), Y(min(v, 0))
        o.append(f'<rect x="{x:.1f}" y="{y_top:.1f}" width="{bwi:.1f}" height="{max(y_bot - y_top, 0.5):.1f}" rx="{min(2, bwi / 3):.1f}" fill="{c}">'
                 f'<title>{html.escape(str(lab))}: {fmt(v) if fmt else _fmt(v)}</title></rect>')
        if i % every == 0:
            o.append(f'<text x="{x + bwi / 2:.1f}" y="{h - mb + 14}" class="tk" text-anchor="end" transform="rotate(-35 {x + bwi / 2:.1f} {h - mb + 14})">{html.escape(str(lab)[:12])}</text>')
    o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{AXIS}"/>')
    if ylabel:
        o.append(f'<text x="12" y="{(mt + h - mb) / 2}" class="al" text-anchor="middle" transform="rotate(-90 12 {(mt + h - mb) / 2})">{html.escape(ylabel)}</text>')
    o.append("</svg>")
    return '<figure class="fig">' + "".join(o) + "</figure>"


def histogram(values, title, xlabel="", bins=30, w=560, h=220, vline=None) -> str:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return f'<div class="chart-empty"><b>{html.escape(title)}</b><br>no data</div>'
    lo, hi = min(vals), max(vals)
    if hi == lo:
        hi = lo + 1
    bw = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        counts[min(int((v - lo) / bw), bins - 1)] += 1
    ml, mr, mt, mb = 48, 10, 30, 40
    cmax = max(counts)
    X = lambda v: ml + (v - lo) / (hi - lo) * (w - ml - mr)
    Y = lambda c: h - mb - c / cmax * (h - mt - mb)
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{html.escape(title)}">',
         f'<text x="{ml}" y="18" class="ct">{html.escape(title)}</text>']
    for c in _nice(0, cmax, 4):
        if c <= cmax:
            o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(c):.1f}" y2="{Y(c):.1f}" stroke="{GRID}"/><text x="{ml - 6}" y="{Y(c) + 4:.1f}" class="tk" text-anchor="end">{_fmt(c)}</text>')
    for i, c in enumerate(counts):
        a = lo + i * bw
        col = SERIES[1] if (a + bw / 2) < 0 and vline == 0 else SERIES[0]
        o.append(f'<rect x="{X(a) + 1:.1f}" y="{Y(c):.1f}" width="{max(X(a + bw) - X(a) - 2, 0.5):.1f}" height="{h - mb - Y(c):.1f}" fill="{col}" rx="1">'
                 f'<title>[{_fmt(a)}, {_fmt(a + bw)}): {c}</title></rect>')
    for v in _nice(lo, hi, 6):
        if lo <= v <= hi:
            o.append(f'<text x="{X(v):.1f}" y="{h - mb + 16}" class="tk" text-anchor="middle">{_fmt(v)}</text>')
    if vline is not None and lo <= vline <= hi:
        o.append(f'<line x1="{X(vline):.1f}" x2="{X(vline):.1f}" y1="{mt}" y2="{h - mb}" stroke="{MUTED}" stroke-dasharray="4 4"/>')
    o.append(f'<line x1="{ml}" x2="{w - mr}" y1="{h - mb}" y2="{h - mb}" stroke="{AXIS}"/>')
    if xlabel:
        o.append(f'<text x="{(ml + w - mr) / 2}" y="{h - 6}" class="al" text-anchor="middle">{html.escape(xlabel)}</text>')
    o.append("</svg>")
    return '<figure class="fig">' + "".join(o) + "</figure>"


def split_diagram(parts: list[dict], w=900, h=70) -> str:
    t0, t1 = parts[0]["start_ms"], parts[-1]["end_ms"]
    X = lambda v: 10 + (v - t0) / (t1 - t0) * (w - 20)
    cols = {"train": SERIES[0], "val": SERIES[1], "test": SERIES[2], "first train": SERIES[0], "dev OOS": SERIES[1], "holdout": SERIES[2]}
    o = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="split diagram">']
    for p in parts:
        x0, x1 = X(p["start_ms"]), X(p["end_ms"])
        o.append(f'<rect x="{x0 + 1:.1f}" y="8" width="{max(x1 - x0 - 2, 1):.1f}" height="26" rx="3" fill="{cols.get(p["name"], MUTED)}">'
                 f'<title>{p["name"]}: {p["start"]} → {p["end"]}, {p.get("rows", "?")} rows, purged {p.get("purged", 0)}</title></rect>'
                 f'<text x="{(x0 + x1) / 2:.1f}" y="26" fill="#fff" font-size="12" text-anchor="middle">{p["name"]} ({p.get("rows", 0):,} rows)</text>'
                 f'<text x="{x0 + 2:.1f}" y="50" class="tk">{p["start"][:16].replace("T", " ")}</text>')
    o.append(f'<text x="{w - 10}" y="64" class="tk" text-anchor="end">{parts[-1]["end"][:16].replace("T", " ")} UTC</text></svg>')
    return '<figure class="fig wide">' + "".join(o) + "</figure>"


def confusion(cm: dict) -> str:
    if not cm:
        return ""
    tot = sum(cm.values()) or 1
    cell = lambda k, lab: f'<td title="{lab}: {cm[k]:,}"><b>{cm[k]:,}</b><br><small>{100 * cm[k] / tot:.2f}%</small></td>'
    return ('<table class="cm"><tr><th></th><th>pred 1</th><th>pred 0</th></tr>'
            f'<tr><th>actual 1</th>{cell("tp", "true positive")}{cell("fn", "false negative")}</tr>'
            f'<tr><th>actual 0</th>{cell("fp", "false positive")}{cell("tn", "true negative")}</tr></table>')
