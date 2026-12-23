"""Charts for the generated docs, drawn as plain SVG from saved results (ADR 0031).

A chart is written by hand rather than by a plotting library, so the same
results always give the same bytes on any machine, which lets `report docs
--check` compare it like any other generated file. `cost_quality_svg` puts
each arm of an experiment at its cost on a logarithmic axis and its quality
on a linear one, with the quality's interval as a vertical bar. Points of
two kinds have a color and a shape each and a legend, so that neither is
told apart by its color alone. Arms that cost and solve nearly the same sit
close together, so `place_labels` puts each name where its own dot is the
nearest one, or ties it to its dot with a line, because a name beside a
neighbour's dot would misreport both arms. It never lets two names side by
side swap places with their dots.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape


@dataclass(frozen=True)
class Point:
    label: str
    cost: float
    quality: float
    low: float
    high: float
    # What kind of point it is, which gives it its color and its shape.
    group: str = ""


@dataclass(frozen=True)
class Mark:
    """A point in pixels, with the top and the bottom of its interval."""

    label: str
    x: float
    y: float
    top: float
    bottom: float
    group: str = ""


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


WIDTH, HEIGHT = 720, 420
# The right margin has room for the name of the dearest point.
LEFT, RIGHT, TOP, BOTTOM = 70, 100, 76, 60
# The colors of the kinds of points, in order, which stay apart on white for every common kind
# of color blindness. The second has a contrast below 3 to 1, so every point carries its name.
COLORS = ("#257de0", "#f47230")
# A rough width of one character and the height of one line of 12-point text, for placing labels.
CHAR_PX, LINE_PX = 7.0, 14.0
# Where the title and the legend end, and the room a label leaves around a dot and an
# interval's line.
TITLE_PX, DOT_PX, BAR_PX = 50.0, 7.0, 2.0
# How much nearer its own dot must be than any other for a label to need no line.
CLEAR_PX = 4.0


def _x(cost: float, lo: float, hi: float) -> float:
    span = math.log10(hi) - math.log10(lo)
    return LEFT + (math.log10(cost) - math.log10(lo)) / span * (WIDTH - LEFT - RIGHT)


def _y(quality: float, lo: float, hi: float) -> float:
    return TOP + (hi - quality) / (hi - lo) * (HEIGHT - TOP - BOTTOM)


def ticks(lowest: float, highest: float) -> list[float]:
    """The marks of a logarithmic axis at 1, 2 and 5 times each power of ten, from the last one
    at or below the lowest value to the first one at or above the highest."""
    decades = range(math.floor(math.log10(lowest)) - 1, math.ceil(math.log10(highest)) + 1)
    marks = [m * 10.0**d for d in decades for m in (1, 2, 5)]
    first = max(m for m in marks if m <= lowest * 1.0001)
    last = min(m for m in marks if m >= highest * 0.9999 and m > first)
    return [m for m in marks if first <= m <= last]


def _shape(x: float, y: float, kind: int) -> str:
    """A point's mark, a circle for the first kind and a diamond for the second. Its white
    ring keeps marks apart where they touch."""
    style = f'fill="{COLORS[kind]}" stroke="white"'
    if kind == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" {style}/>'
    return f'<path d="M{x:.1f} {y:.1f}m0 -6.5l6.5 6.5l-6.5 6.5l-6.5 -6.5z" {style}/>'


def _legend(groups: Sequence[str]) -> list[str]:
    """One mark and name for each kind of point, centered under the title."""
    widths = [CHAR_PX * len(g) + 16 for g in groups]
    x = (WIDTH - sum(widths) - 24 * (len(groups) - 1)) / 2
    out: list[str] = []
    for kind, (group, width) in enumerate(zip(groups, widths, strict=True)):
        out.append(_shape(x + 6, 40, kind))
        out.append(f'<text x="{x + 16:.1f}" y="44">{escape(group)}</text>')
        x += width + 24
    return out


def _label_box(mark: Mark, gap: float, row: int, right: bool) -> Box:
    """A label beside its dot, `gap` pixels away and `row` lines below it."""
    width = CHAR_PX * len(mark.label)
    left = mark.x + gap if right else mark.x - gap - width
    middle = mark.y + row * LINE_PX
    return Box(left, middle - 6.0, left + width, middle + 7.0)


def swapped(marks: Sequence[Mark], placed: Mapping[str, tuple[Box, bool]]) -> int:
    """How many pairs of labels stand side by side in the opposite order of their dots."""
    count = 0
    for a, b in itertools.combinations(sorted(marks, key=lambda m: m.x), 2):
        first, second = placed[a.label][0], placed[b.label][0]
        level = first.top < second.bottom and second.top < first.bottom
        count += level and first.left > second.left
    return count


def place_labels(marks: list[Mark]) -> dict[str, tuple[Box, bool]]:
    """Where each label goes, and whether it needs a line to its dot.

    Each label takes the best place that the ones before it left free, so
    which goes first matters. This tries starting from each label in turn, in
    both directions, and keeps the arrangement that swaps the fewest labels,
    then the one that needs the fewest lines, then the most compact one.
    """

    def score(placed: Mapping[str, tuple[Box, bool]]) -> tuple[int, int, float]:
        away = sum(placed[m.label][0].distance(m.x, m.y) for m in marks)
        return swapped(marks, placed), sum(tied for _, tied in placed.values()), away

    turns = [[*marks[i:], *marks[:i]] for i in range(len(marks))]
    return min((_place(order) for turn in turns for order in (turn, turn[::-1])), key=score)


def _place(marks: list[Mark]) -> dict[str, tuple[Box, bool]]:
    """The labels placed one after another in the order given.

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


def cost_quality_svg(
    points: list[Point], title: str, x_title: str, y_title: str, groups: Sequence[str] = ("",)
) -> str:
    """An SVG scatter of quality against cost, with each point's interval and label, and a
    legend when its points are of more than one of the `groups`."""
    marked = ticks(min(p.cost for p in points), max(p.cost for p in points))
    x_lo, x_hi = marked[0], marked[-1]
    y_lo = math.floor(min(p.low for p in points) * 10) / 10
    y_hi = 1.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" font-family="sans-serif" font-size="12">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        f'<text x="{WIDTH / 2:.0f}" y="22" text-anchor="middle" font-size="14">{escape(title)}</text>',
    ]
    if len({p.group for p in points}) > 1:
        out += _legend(groups)
    for tick in marked:
        x = _x(tick, x_lo, x_hi)
        out.append(
            f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{HEIGHT - BOTTOM}" stroke="#ddd"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">{tick:g}</text>'
        )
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
            _y(p.quality, y_lo, y_hi),
            top=_y(p.high, y_lo, y_hi),
            bottom=_y(p.low, y_lo, y_hi),
            group=p.group,
        )
        for p in sorted(points, key=lambda q: (-q.quality, q.cost))
    ]
    for m in marks:
        out.append(
            f'<line x1="{m.x:.1f}" y1="{m.top:.1f}" x2="{m.x:.1f}" y2="{m.bottom:.1f}" '
            f'stroke="{COLORS[groups.index(m.group)]}"/>'
        )
    out += [_shape(m.x, m.y, groups.index(m.group)) for m in marks]
    labels = place_labels(marks)
    for m in marks:
        box, tied = labels[m.label]
        if tied:
            px, py = box.nearest(m.x, m.y)
            out.append(
                f'<line x1="{m.x:.1f}" y1="{m.y:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="#888"/>'
            )
        # The text starts or ends at the side of the box that faces its dot, because the box's
        # width is only an estimate of the text's, and a white edge keeps it clear of the grid.
        right = box.left >= m.x
        out.append(
            f'<text x="{box.left if right else box.right:.1f}" y="{box.top + 10:.1f}"'
            f"{'' if right else ' text-anchor="end"'} "
            f'stroke="white" stroke-width="3" paint-order="stroke">{escape(m.label)}</text>'
        )
    out += [
        f'<text x="{(LEFT + WIDTH - RIGHT) / 2:.0f}" y="{HEIGHT - 18}" text-anchor="middle">'
        f"{escape(x_title)}</text>",
        f'<text x="18" y="{(TOP + HEIGHT - BOTTOM) / 2:.0f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {(TOP + HEIGHT - BOTTOM) / 2:.0f})">{escape(y_title)}</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"
