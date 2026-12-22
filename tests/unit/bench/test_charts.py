"""The names in the chart of cost against quality, read back from the SVG it draws."""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET

from switchyard.bench.charts import CHAR_PX, Point, cost_quality_svg

SVG = "{http://www.w3.org/2000/svg}"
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


def misread(points: list[Point]) -> list[str]:
    """The names a reader would pair with another arm's dot, because it is as near as their own
    and no line ties them to theirs."""
    root = ET.fromstring(cost_quality_svg(points, "title", "cost", "quality"))
    dots = [(float(c.attrib["cx"]), float(c.attrib["cy"])) for c in root.iter(f"{SVG}circle")]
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


def test_no_name_is_misread_wherever_the_arms_fall() -> None:
    rng = random.Random(5)
    names = ["escalation", "always_cheap", "cascade", "always_frontier", "balanced", "economy"]
    for _ in range(300):
        points: list[Point] = []
        for name in rng.sample(names, rng.randint(2, 6)):
            quality = rng.randint(0, 40) / 40
            low, high = max(0.0, quality - 0.15), min(1.0, quality + 0.15)
            points.append(Point(name, 10 ** rng.uniform(-3, 0), quality, low, high))
        assert misread(points) == [], points
