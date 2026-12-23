"""The names in the chart of cost against quality, read back from the SVG it draws."""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET

import pytest

from switchyard.bench.charts import (
    CHAR_PX,
    COLORS,
    Mark,
    Point,
    cost_quality_svg,
    place_labels,
    swapped,
    ticks,
)

SVG = "{http://www.w3.org/2000/svg}"
LEGEND_Y = 40.0
# Two arms at the top that cost nearly the same, and one just under them, as in E7's rerun.
CLOSE = [
    Point("escalation", 0.207, 1.0, 0.91, 1.0),
    Point("cascade", 0.19, 0.975, 0.87, 1.0),
    Point("always_frontier", 0.26, 1.0, 0.84, 1.0),
    Point("always_cheap", 0.0061, 0.625, 0.47, 0.76),
]


def away(text: ET.Element, dot: tuple[float, float]) -> float:
    """How far a drawn name is from a dot, at the point of the name that is nearest to it."""
    width = CHAR_PX * len(str(text.text))
    x, middle = float(text.attrib["x"]), float(text.attrib["y"]) - 4
    left = x - width if text.attrib.get("text-anchor") == "end" else x
    nearest = min(max(dot[0], left), left + width)
    return math.hypot(nearest - dot[0], middle - dot[1])


def marks(root: ET.Element) -> list[tuple[float, float]]:
    """Where every point's mark is drawn, a circle or a diamond, leaving out the legend's."""
    found: list[tuple[float, float]] = []
    for element in root.iter():
        if element.tag == f"{SVG}circle":
            found.append((float(element.attrib["cx"]), float(element.attrib["cy"])))
        elif element.tag == f"{SVG}path":
            x, y = element.attrib["d"].removeprefix("M").split("m")[0].split()
            found.append((float(x), float(y)))
    return [m for m in found if m[1] != LEGEND_Y]


def misread(points: list[Point], groups: tuple[str, ...] = ("",)) -> list[str]:
    """The names a reader would pair with another arm's dot, because it is as near as their own
    and no line ties them to theirs."""
    root = ET.fromstring(cost_quality_svg(points, "title", "cost", "quality", groups))
    dots = marks(root)
    ends = [
        (round(float(n.attrib["x1"]), 1), round(float(n.attrib["y1"]), 1))
        for n in root.iter(f"{SVG}line")
        if n.attrib["stroke"] == "#888"
    ]
    names = {p.label for p in points}
    texts = [t for t in root.iter(f"{SVG}text") if t.text in names]
    assert len(texts) == len(dots) == len(points)
    # Dots and names are both drawn from the best arm to the worst, and the cheaper first.
    return [
        str(text.text)
        for text, own in zip(texts, dots, strict=True)
        if own not in ends and any(away(text, d) <= away(text, own) for d in dots if d != own)
    ]


def test_a_name_stands_beside_its_own_dot_when_arms_are_close() -> None:
    # Regression: a name near the right edge went to the left of its dot whatever stood there,
    # so 'always_frontier' was written beside the dot of the cascade.
    assert misread(CLOSE) == []


def test_a_name_that_cannot_stand_beside_its_dot_is_tied_to_it() -> None:
    twins = [Point(name, 0.2 + n / 1000, 1.0, 0.9, 1.0) for n, name in enumerate("abcdef")]
    assert misread(twins) == []
    assert cost_quality_svg(twins, "t", "x", "y").count('stroke="#888"') >= 4


def test_names_side_by_side_keep_the_order_of_their_dots() -> None:
    # Regression: 'always_frontier' found no room to the right of its dot and went to the left
    # of the name of the cheaper arm beside it, so the two names had swapped places.
    rng = random.Random(3)
    for _ in range(200):
        marks: list[Mark] = []
        for name in ("escalation", "always_frontier", "cascade", "Claude Sonnet 5.5"):
            x, y = rng.uniform(80, 600), rng.choice((76.0, 90.0, 104.0, 250.0))
            marks.append(Mark(name, x, y, top=y, bottom=y + 40))
        assert swapped(marks, place_labels(marks)) == 0, marks


def test_no_name_is_misread_wherever_the_arms_fall() -> None:
    rng = random.Random(5)
    names = ["escalation", "Claude Haiku 5.5", "cascade", "Claude Fable 5.2", "balanced"]
    names += ["economy", "GPT-6.1 Terra", "Claude Sonnet 5.5", "GPT-6 Luna", "GPT-6.2 Sol"]
    kinds = ("alone", "routed")
    for _ in range(300):
        points: list[Point] = []
        for name in rng.sample(names, rng.randint(2, 9)):
            quality = rng.randint(0, 40) / 40
            low, high = max(0.0, quality - 0.15), min(1.0, quality + 0.15)
            cost = 10 ** rng.uniform(-3, 0)
            points.append(Point(name, cost, quality, low, high, rng.choice(kinds)))
        assert misread(points, kinds) == [], points


def test_two_kinds_of_points_differ_in_color_and_shape_and_have_a_legend() -> None:
    points = [
        Point("GPT-6 Luna", 0.8, 0.7, 0.5, 0.8, "alone"),
        Point("cascade", 10.0, 1.0, 0.9, 1.0, "routed"),
    ]
    svg = cost_quality_svg(points, "t", "x", "y", ("alone", "routed"))
    root = ET.fromstring(svg)
    texts = [t.text for t in root.iter(f"{SVG}text")]
    assert {"alone", "routed"} <= set(texts)
    # Each kind is drawn twice, once in the legend and once where its point is.
    assert [c.attrib["fill"] for c in root.iter(f"{SVG}circle")] == [COLORS[0]] * 2
    assert [p.attrib["fill"] for p in root.iter(f"{SVG}path")] == [COLORS[1]] * 2
    assert "alone" not in cost_quality_svg(points[:1], "t", "x", "y", ("alone", "routed"))


@pytest.mark.parametrize(
    ("lowest", "highest", "found"),
    [
        (0.62, 27.4, [0.5, 1, 2, 5, 10, 20, 50]),
        (0.005, 0.25, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]),
        (1.0, 10.0, [1, 2, 5, 10]),
        (0.2, 0.2, [0.2, 0.5]),
    ],
)
def test_the_cost_axis_runs_from_the_mark_below_the_cheapest_to_the_one_above_the_dearest(
    lowest: float, highest: float, found: list[float]
) -> None:
    assert ticks(lowest, highest) == pytest.approx(found)
