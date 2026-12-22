"""Charts for the generated docs, drawn as plain SVG from saved results (ADR 0031).

A chart is written by hand rather than by a plotting library, so the same
results always give the same bytes on any machine, which lets `report docs
--check` compare it like any other generated file. `cost_quality_svg` puts
each arm of an experiment at its cost on a logarithmic axis and its quality
on a linear one, with the quality's interval as a vertical bar. Arms that
cost and solve nearly the same sit close together, so `place_labels` puts
each name where its own dot is the nearest one, or ties it to its dot with a
line, because a name beside a neighbour's dot would misreport both arms.
"""

from __future__ import annotations

import itertools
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


@dataclass(frozen=True)
class Mark:
    """A point in pixels, with the top and the bottom of its interval."""

    label: str
    x: float
    y: float
    top: float
    bottom: float


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float

    def meets(self, other: Box) -> bool:
        return (
            self.left < other.right
            and other.left < self.right
            and self.top < other.bottom
            and other.top < self.bottom
        )

    def nearest(self, x: float, y: float) -> tuple[float, float]:
        """The point of the box that lies closest to another point."""
        return min(max(x, self.left), self.right), min(max(y, self.top), self.bottom)

    def distance(self, x: float, y: float) -> float:
        px, py = self.nearest(x, y)
        return math.hypot(px - x, py - y)


WIDTH, HEIGHT = 640, 360
LEFT, RIGHT, TOP, BOTTOM = 70, 30, 52, 60
# A rough width of one character and the height of one line of 12-point text, for placing labels.
CHAR_PX, LINE_PX = 7.0, 14.0
# Where the title ends, and the room a label leaves around a dot and an interval's line.
TITLE_PX, DOT_PX, BAR_PX = 28.0, 7.0, 2.0
# How much nearer its own dot must be than any other for a label to need no line.
CLEAR_PX = 4.0


def _x(cost: float, lo: float, hi: float) -> float:
    span = math.log10(hi) - math.log10(lo)
    return LEFT + (math.log10(cost) - math.log10(lo)) / span * (WIDTH - LEFT - RIGHT)


def _y(quality: float, lo: float, hi: float) -> float:
    return TOP + (hi - quality) / (hi - lo) * (HEIGHT - TOP - BOTTOM)


def _label_box(mark: Mark, gap: float, row: int, right: bool) -> Box:
    """A label beside its dot, `gap` pixels away and `row` lines below it."""
    width = CHAR_PX * len(mark.label)
    left = mark.x + gap if right else mark.x - gap - width
    middle = mark.y + row * LINE_PX
    return Box(left, middle - 6.0, left + width, middle + 7.0)


def place_labels(marks: list[Mark]) -> dict[str, tuple[Box, bool]]:
    """Where each label goes, and whether it needs a line to its dot.

    A label takes the nearest free place, which touches no dot, no interval
    and no label already placed, and among those it prefers one that its own
    dot is clearly the nearest to. When none is, it takes the nearest free
    place anyway and is tied to its dot with a line.
    """
    dots = [Box(m.x - DOT_PX, m.y - DOT_PX, m.x + DOT_PX, m.y + DOT_PX) for m in marks]
    bars = [Box(m.x - BAR_PX, m.top, m.x + BAR_PX, m.bottom) for m in marks]
    frame = Box(LEFT, TITLE_PX, WIDTH - BAR_PX, HEIGHT - BOTTOM)
    rows = range(-1, int((HEIGHT - TOP - BOTTOM) / LINE_PX))
    spots = sorted(
        itertools.product((8.0, 32.0, 56.0), rows, (True, False)),
        key=lambda s: (s[0] + abs(s[1]) * LINE_PX, not s[2]),
    )
    placed: dict[str, tuple[Box, bool]] = {}
    for mark in marks:
        taken = [*dots, *bars, *(box for box, _ in placed.values())]
        others = [m for m in marks if m is not mark]
        free = [
            box
            for box in (_label_box(mark, *spot) for spot in spots)
            if frame.left <= box.left
            and frame.top <= box.top
            and box.right <= frame.right
            and box.bottom <= frame.bottom
            and not any(box.meets(t) for t in taken)
        ]
        clear = [
            box
            for box in free
            if all(
                box.distance(mark.x, mark.y) + CLEAR_PX <= box.distance(o.x, o.y) for o in others
            )
        ]
        box = (clear or free or [_label_box(mark, 8.0, 0, True)])[0]
        placed[mark.label] = (box, not clear or box.distance(mark.x, mark.y) > 2 * LINE_PX)
    return placed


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
    marks = [
        Mark(
            p.label,
            _x(p.cost, x_lo, x_hi),
            *(_y(v, y_lo, y_hi) for v in (p.quality, p.high, p.low)),
        )
        for p in sorted(points, key=lambda q: (-q.quality, q.cost))
    ]
    for m in marks:
        out.append(
            f'<line x1="{m.x:.1f}" y1="{m.top:.1f}" x2="{m.x:.1f}" y2="{m.bottom:.1f}" '
            'stroke="#4a6fa5"/>'
        )
    for m in marks:
        # The white ring keeps dots apart where they touch.
        out.append(f'<circle cx="{m.x:.1f}" cy="{m.y:.1f}" r="5" fill="#4a6fa5" stroke="white"/>')
    labels = place_labels(marks)
    for m in marks:
        box, tied = labels[m.label]
        if tied:
            px, py = box.nearest(m.x, m.y)
            out.append(
                f'<line x1="{m.x:.1f}" y1="{m.y:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="#888"/>'
            )
        # The text starts or ends at the side of the box that faces its dot, because the box's
        # width is only an estimate of the text's.
        right = box.left >= m.x
        out.append(
            f'<text x="{box.left if right else box.right:.1f}" y="{box.top + 10:.1f}"'
            f"{'' if right else ' text-anchor="end"'}>{escape(m.label)}</text>"
        )
    out += [
        f'<text x="{(LEFT + WIDTH - RIGHT) / 2:.0f}" y="{HEIGHT - 18}" text-anchor="middle">'
        f"{escape(x_title)}</text>",
        f'<text x="18" y="{(TOP + HEIGHT - BOTTOM) / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {(TOP + HEIGHT - BOTTOM) / 2:.0f})">{escape(y_title)}</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"
