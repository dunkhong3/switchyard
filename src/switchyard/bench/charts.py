"""Charts for the generated docs, drawn as plain SVG from saved results (ADR 0031).

A chart is written by hand rather than by a plotting library, so the same
results always give the same bytes on any machine, which lets `report docs
--check` compare it like any other generated file. `cost_quality_svg` puts
each arm of an experiment at its cost on a logarithmic axis and its quality
on a linear one, with the quality's interval as a vertical bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Point:
    label: str
    cost: float
    quality: float
    low: float
    high: float


WIDTH, HEIGHT = 640, 360
LEFT, RIGHT, TOP, BOTTOM = 70, 30, 40, 60
# A rough width of one character and the height of one line of 12-point text, for placing labels.
CHAR_PX, LINE_PX = 7.0, 14.0


def _x(cost: float, lo: float, hi: float) -> float:
    span = math.log10(hi) - math.log10(lo)
    return LEFT + (math.log10(cost) - math.log10(lo)) / span * (WIDTH - LEFT - RIGHT)


def _y(quality: float, lo: float, hi: float) -> float:
    return TOP + (hi - quality) / (hi - lo) * (HEIGHT - TOP - BOTTOM)


def cost_quality_svg(points: list[Point], title: str, x_title: str, y_title: str) -> str:
    """An SVG scatter of quality against cost, with each point's interval and label."""
    costs = [p.cost for p in points]
    x_lo = 10 ** math.floor(math.log10(min(costs)))
    x_hi = 10 ** math.ceil(math.log10(max(costs)))
    y_lo = math.floor(min(p.low for p in points) * 10) / 10
    y_hi = 1.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" font-family="sans-serif" font-size="12">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        f'<text x="{WIDTH / 2:.0f}" y="22" text-anchor="middle" font-size="14">{escape(title)}</text>',
    ]
    decade = x_lo
    while decade <= x_hi * 1.0001:
        x = _x(decade, x_lo, x_hi)
        out.append(
            f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{HEIGHT - BOTTOM}" stroke="#ddd"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">{decade:g}</text>'
        )
        decade *= 10
    steps = round((y_hi - y_lo) * 10)
    for i in range(steps + 1):
        q = y_lo + i / 10
        y = _y(q, y_lo, y_hi)
        out.append(
            f'<line x1="{LEFT}" y1="{y:.1f}" x2="{WIDTH - RIGHT}" y2="{y:.1f}" stroke="#ddd"/>'
        )
        out.append(f'<text x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{q:.0%}</text>')
    placed: list[tuple[float, float, float]] = []
    for p in sorted(points, key=lambda q: (-q.quality, q.cost)):
        x = _x(p.cost, x_lo, x_hi)
        y, y1, y2 = (_y(v, y_lo, y_hi) for v in (p.quality, p.low, p.high))
        out.append(
            f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" stroke="#4a6fa5"/>'
        )
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#4a6fa5"/>')
        # A label goes left of its point near the right edge, and moves down a line while it
        # would overlap one already placed, so close points stay readable.
        width = CHAR_PX * len(p.label)
        left = x + width + 8 > WIDTH - RIGHT
        lx = x - 8 - width if left else x + 8
        ly = y - 6
        while any(
            abs(ly - py) < LINE_PX and lx < px + pw and px < lx + width for px, py, pw in placed
        ):
            ly += LINE_PX
        placed.append((lx, ly, width))
        out.append(f'<text x="{lx:.1f}" y="{ly:.1f}">{escape(p.label)}</text>')
    out += [
        f'<text x="{(LEFT + WIDTH - RIGHT) / 2:.0f}" y="{HEIGHT - 18}" text-anchor="middle">'
        f"{escape(x_title)}</text>",
        f'<text x="18" y="{(TOP + HEIGHT - BOTTOM) / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {(TOP + HEIGHT - BOTTOM) / 2:.0f})">{escape(y_title)}</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"
