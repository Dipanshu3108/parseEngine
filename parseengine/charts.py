"""Read charts that a PDF draws with shapes and lines, not pixels.

The value axis is found by its labels: numbers in a line, evenly spaced, whose values grow
evenly too. That gives the scale. Bars and lines are then measured against it. Charts
without an axis are read from the figures printed beside their bars.
"""

from __future__ import annotations

import ctypes
from collections import defaultdict
from dataclasses import dataclass, field, replace
from statistics import median

import pypdfium2.raw as pdfium_c

from .checks import number
from .model import BBox, Chart
from .tables import _YEAR, Word, lines_of

Point = tuple[float, float]


@dataclass(slots=True)
class Label:
    text: str
    box: BBox
    items: set[int]

    x = property(lambda s: (s.box[0] + s.box[2]) / 2)
    y = property(lambda s: (s.box[1] + s.box[3]) / 2)
    h = property(lambda s: s.box[3] - s.box[1])

    @property
    def value(self) -> float | None:
        n = number(self.text.replace(" ", "").rstrip("%xX"))
        return n[0] if n and any(c.isdigit() for c in self.text) else None


@dataclass(slots=True)
class Bar:
    box: BBox
    color: str
    dot: bool = False  # round and short: a bullet, or a very small bar with round corners


@dataclass(slots=True)
class Path:
    points: list[Point]
    color: str


@dataclass(slots=True)
class Axis:
    ticks: list[Label]
    slope: float  # value per point, along y
    offset: float

    def value(self, y: float) -> float:
        return self.slope * y + self.offset

    x0 = property(lambda s: min(t.box[0] for t in s.ticks))
    x1 = property(lambda s: max(t.box[2] for t in s.ticks))
    top = property(lambda s: min(t.y for t in s.ticks))
    bottom = property(lambda s: max(t.y for t in s.ticks))
    step = property(lambda s: (s.bottom - s.top) / (len(s.ticks) - 1))


@dataclass(slots=True)
class Found:
    chart: Chart
    used: set[int] = field(default_factory=set)


def _flip(b: BBox) -> BBox:
    return b[1], b[0], b[3], b[2]


# Everything below works on charts whose values run along y. Sideways bars are read by
# swapping x and y first.


def find(items, shapes, paths, page: int, fix) -> list[Found]:
    """`paths` is called only when an axis is found: reading them is slow."""
    words = [Word(fix(w.text, i), w.x, w.y, w.x + w.width, w.y + w.height, i)
             for i, t in enumerate(items) for w in t.words or () if w.text.strip()]
    flat = [w for w in words if not (items[w.item].rotation or 0)]
    labels = [Label(s.text, (s.x0, min(w.y0 for w in s.words), s.x1, max(w.y1 for w in s.words)), {w.item for w in s.words})
              for ln in lines_of(flat) for s in ln.segs]
    sideways = defaultdict(list)
    for w in words:
        if items[w.item].rotation or 0:
            sideways[w.item].append(w)
    labels += [Label(" ".join(w.text for w in ws), (min(w.x0 for w in ws), min(w.y0 for w in ws), max(w.x1 for w in ws),
                                                    max(w.y1 for w in ws)), {i}) for i, ws in sideways.items()]
    bars = [Bar((x, y, x + w, y + h), s.fill_color, bool(s.has_curve) and max(w, h) <= 2.5 * min(w, h))
            for s in shapes if s.fill and s.fill_color
            for x, y, w, h in [tuple(s.bbox)] if w > 1.5 and h > 0.3 or h > 1.5 and w > 0.3]
    bars = [b for b in bars if not _pale(b.color)]
    if len(bars) < 2 and not any(1 for lb in labels if lb.value is not None):
        return []
    return read(labels, bars, paths, page)


def read(labels: list[Label], bars: list[Bar], paths, page: int) -> list[Found]:
    turned_labels = [replace(lb, box=_flip(lb.box)) for lb in labels]
    turned_bars = [replace(b, box=_flip(b.box)) for b in bars]
    found: list[tuple[Found, BBox]] = []

    def add(result, turned: bool) -> None:
        for f, box in result:
            f.chart.bbox = _flip(box) if turned else box
            f.chart.page = page
            if not any(_overlap(f.chart.bbox, g.chart.bbox) > 0.3 for g, _ in found):
                found.append((f, f.chart.bbox))

    upright, sideways = _axes(labels), _axes(turned_labels)
    lines = paths() if upright else []
    add(_with_axis(upright, labels, [b for b in bars if not b.dot], lines), False)
    add(_with_axis(sideways, turned_labels, [b for b in turned_bars if not b.dot], []), True)
    add(_printed(labels, bars), False)
    add(_printed(turned_labels, turned_bars), True)
    for f, box in found:
        f.chart.title = f.chart.title or _title(labels, box, f.used)
    return [f for f, _ in found]


def _pale(color: str) -> bool:
    """White or see-through fill: background, not data."""
    rgb = [int(color[k : k + 2], 16) for k in (2, 4, 6)]
    return min(rgb) > 243 or int(color[:2], 16) < 25


def _overlap(a: BBox, b: BBox) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if w > 0 and h > 0 and small else 0.0


# -- the value axis --------------------------------------------------------------------


def _axes(labels: list[Label]) -> list[Axis]:
    figures = sorted((lb for lb in labels if lb.value is not None), key=lambda lb: lb.y)
    out: list[Axis] = []
    taken: set[int] = set()
    for edge in (2, 0, None):  # ticks share a right edge, a left edge, or a centre
        groups: list[list[Label]] = []
        for lb in figures:
            if id(lb) in taken:
                continue
            at = lb.x if edge is None else lb.box[edge]
            for g in groups:
                if abs((g[0].x if edge is None else g[0].box[edge]) - at) < 1.5:
                    g.append(lb)
                    break
            else:
                groups.append([lb])
        for g in groups:
            for run in _even_runs(g):
                axis = _fit(run)
                if axis:
                    out.append(axis)
                    taken.update(map(id, run))
    return out


def _even_runs(g: list[Label]) -> list[list[Label]]:
    """Stretches of labels at even distances with even steps in value."""
    runs, start = [], 0
    for i in range(1, len(g) + 1):
        if i < len(g) and i - start >= 2:
            gap, step = g[start + 1].y - g[start].y, g[start + 1].value - g[start].value
            even = abs(g[i].y - g[i - 1].y - gap) < max(0.06 * gap, 0.8) and abs(g[i].value - g[i - 1].value - step) <= 0.02 * abs(step)
            if even and step:
                continue
        elif i < len(g):
            continue
        if i - start >= 3:
            runs.append(g[start:i])
        start = i - 1 if i < len(g) else i
    return runs


def _fit(run: list[Label]) -> Axis | None:
    if all(_YEAR.fullmatch(t.text) for t in run) and abs(run[1].value - run[0].value) <= 1:
        return None  # years name the columns, they are not a scale
    dy = run[-1].y - run[0].y
    if dy < 12:
        return None
    slope = (run[-1].value - run[0].value) / dy
    return Axis(run, slope, run[0].value - slope * run[0].y)


# -- charts with an axis ---------------------------------------------------------------


def _with_axis(axes: list[Axis], labels: list[Label], bars: list[Bar], paths: list[Path]) -> list[tuple[Found, BBox]]:
    out = []
    for a in axes:
        rivals = [b for b in axes if b is not a and min(a.bottom, b.bottom) - max(a.top, b.top) > 0.5 * (a.bottom - a.top)]
        right = min((b.x0 for b in rivals if b.x0 > a.x1), default=1e9)
        left = max((b.x1 for b in rivals if b.x1 < a.x0), default=-1e9)
        shift = _tick_shift(a, bars)
        a = replace(a, offset=a.offset - a.slope * shift)
        zero = -a.offset / a.slope
        low, high = a.top - 1.05 * a.step, a.bottom + 1.05 * a.step
        if low <= zero <= high:
            base = zero
        else:
            base = max(a.top, a.bottom, key=lambda y: -abs(a.value(y)))
        if low <= zero <= high:  # labels sit a little off their ticks: trust the line the bars stand on
            feet = [y for b in bars if a.x1 - 2 <= b.box[0] or b.box[2] <= a.x0 + 2 for y in (b.box[1], b.box[3])
                    if abs(y - zero) < min(5, 0.3 * a.step) and b.box[3] - b.box[1] > 1 and b.box[2] - b.box[0] > 4]
            if len(feet) > 1:
                base = max(feet, key=lambda y: sum(abs(y - z) < 0.3 for z in feet))
                a = replace(a, offset=-a.slope * base)
        near = [b for b in bars if low <= b.box[1] and b.box[3] <= high and b.box[2] - b.box[0] > 2
                and not (b.box[0] < a.x1 + 12 and b.box[2] - b.box[0] < 7 and b.box[3] - b.box[1] < 2.5)  # tick marks
                and not (b.box[1] > base - 1 and b.box[3] - b.box[1] < 7 and b.box[2] - b.box[0] < 3)]
        sides = [([b for b in near if a.x1 - 2 <= b.box[0] and b.box[2] <= right], a.x1, right),
                 ([b for b in near if left <= b.box[0] and b.box[2] <= a.x0 + 2], left, a.x0)]
        got = None
        for mine, x0, x1 in sides:
            got = got or _bars(a, base, mine, labels, (x0, x1))
        lines = [p for p in paths if len(p.points) == 2 or low <= min(y for _, y in p.points) and max(y for _, y in p.points) <= high
                 and (min(x for x, _ in p.points) >= a.x1 - 2 or max(x for x, _ in p.points) <= a.x0 + 2)]
        got = got or _lines(a, lines, labels, bool(rivals))
        if got:
            for b in rivals:  # the second axis of the same chart
                got[0].used |= set().union(*(t.items for t in b.ticks if min(abs(b.x0 - got[1][2]), abs(b.x1 - got[1][0])) < 40))
            out.append(got)
    return out


def _tick_shift(a: Axis, bars: list[Bar]) -> float:
    """How far the tick marks or grid lines lie from the middle of their labels."""
    marks = [(b.box[1] + b.box[3]) / 2 for b in bars if b.box[3] - b.box[1] < 2.6 and (
        b.box[0] < a.x1 + 15 and b.box[2] > a.x0 - 15)]
    off = [min((m - t.y for m in marks), key=abs, default=99) for t in a.ticks]
    off = [d for d in off if abs(d) < min(4, 0.25 * a.step)]
    return median(off) if len(off) >= 0.7 * len(a.ticks) and max(off) - min(off) < 1 else 0.0


def _names(labels: list[Label], centres: list[float], y0: float, y1: float, skip: set[int]) -> dict[float, list[Label]]:
    """The label row just outside the plot that names each bar."""
    gap = min((b - a for a, b in zip(centres, centres[1:])), default=60)
    rows: list[list[Label]] = []
    outside = [lb for lb in labels if id(lb) not in skip and (lb.box[1] >= y1 - 3 or lb.box[3] <= y0 + 3)]
    for lb in sorted(outside, key=lambda lb: (lb.box[1], lb.x)):
        for r in rows:
            if abs(r[0].box[1] - lb.box[1]) < 3 or abs(r[0].box[3] - lb.box[3]) < 3:
                r.append(lb)
                break
        else:
            rows.append([lb])
    best, score = {}, 0.0
    for r in rows:
        match = {}
        for c in centres:
            near = min(r, key=lambda lb: abs(lb.x - c))
            if abs(near.x - c) < max(0.35 * gap, 3) and len(near.text) < 60:
                match[c] = near
        distance = min(abs(r[0].box[1] - y1), abs(y0 - r[0].box[3]))
        s = len(match) / len(centres) - distance / 400
        if len({id(v) for v in match.values()}) == len(match) > 1 and s > score and distance < 60:
            best, score = {c: [lb] for c, lb in match.items()}, s
    for c, lbs in best.items():  # names on two lines
        for lb in sorted(outside, key=lambda lb: lb.box[1]):
            last = lbs[-1]
            if lb is not last and abs(lb.x - last.x) < 4 and 0 <= lb.box[1] - last.box[3] < 0.5 * last.h:
                lbs.append(lb)
    return best


def _bars(a: Axis, base: float, bars: list[Bar], labels: list[Label], span: tuple[float, float]) -> tuple[Found, BBox] | None:
    tol = 1.6
    standing = [b for b in bars if min(abs(b.box[1] - base), abs(b.box[3] - base)) < tol]
    pile = list(standing)
    for _ in range(12):  # segments stacked on others
        more = [b for b in bars if b not in pile and any(
            abs(b.box[0] - p.box[0]) < 1 and abs(b.box[2] - p.box[2]) < 1
            and min(abs(b.box[3] - p.box[1]), abs(b.box[1] - p.box[3])) < tol for p in pile)]
        if not more:
            break
        pile += more
    widths = [b.box[2] - b.box[0] for b in pile]
    if len(pile) < 2:
        return None
    usual = median(widths)
    pile = [b for b, w in zip(pile, widths) if abs(w - usual) < max(0.08 * usual, 1)]
    if len(pile) < 2 or len({round(b.box[3] - b.box[1], 1) for b in pile}) < 2:
        return None
    series: dict[str, list[Bar]] = defaultdict(list)
    for b in pile:
        series[b.color].append(b)
    slots = _slots(pile, usual, len(series))
    ticks = set(map(id, a.ticks))
    y0, y1 = min(a.top, *(b.box[1] for b in pile)), max(a.bottom, *(b.box[3] for b in pile))
    names = _names(labels, slots, min(y0, base), max(y1, base), ticks)
    if not names:
        return None
    chart = Chart(page=0)
    used = set().union(*(t.items for t in a.ticks))
    legend = _legend(labels, bars, series)
    agree = printed = 0
    for color, mine in series.items():
        points, said_at = [], {}
        for b in sorted(mine, key=lambda b: b.box[0]):
            c = min(slots, key=lambda c: abs(c - (b.box[0] + b.box[2]) / 2))
            up = abs(a.value(b.box[1])) > abs(a.value(b.box[3]))
            value = a.value(b.box[1]) - a.value(b.box[3])
            if b in standing:
                value = a.value(b.box[1] if abs(b.box[3] - base) < tol else b.box[3])
            elif not up:
                value = -value
            if len(series) == 1 and (said := _figure_at(b, labels, ticks)):
                printed += 1
                if abs(said.value - value) <= 0.02 * abs(said.value) + 0.6 * abs(a.slope):
                    agree += 1
                    value = said.value
                    used |= said.items
                    said_at[len(points)] = said.text
            name = " ".join(lb.text for lb in names.get(c, []))
            points.append((name, _round(value, a)))
        name = legend.get(color) or (f"series {len(chart.series) + 1}" if len(series) > 1 else "")
        chart.series[name] = points
        chart.printed |= {(name, i): text for i, text in said_at.items()}
    for lbs in names.values():
        used |= set().union(*(lb.items for lb in lbs))
    if len(names) < len(slots):
        chart.status, chart.reason = "unchecked", "not every bar could be matched to a name"
    elif len(series) > 1 and len(legend) < len(series):
        chart.status, chart.reason = "unchecked", "no legend found for the colours"
    elif printed and agree < 0.8 * printed:
        chart.status, chart.reason = "unchecked", "printed figures and bar lengths disagree"
    boxes = [t.box for t in a.ticks] + [b.box for b in pile] + [lb.box for v in names.values() for lb in v]
    return Found(chart, used), _hull(boxes)


def _slots(bars: list[Bar], width: float, colors: int) -> list[float]:
    """Centres of the groups of bars: touching bars of different colours belong together."""
    xs = sorted({round((b.box[0] + b.box[2]) / 2, 1) for b in bars})
    groups: list[list[float]] = []
    for x in xs:
        if groups and colors > 1 and x - groups[-1][-1] < 1.25 * width and len(groups[-1]) < colors:
            groups[-1].append(x)
        elif groups and x - groups[-1][-1] < 1:
            continue
        else:
            groups.append([x])
    return [(g[0] + g[-1]) / 2 for g in groups]


def _figure_at(b: Bar, labels: list[Label], skip: set[int]) -> Label | None:
    """A figure printed on the bar or at its end."""
    x = (b.box[0] + b.box[2]) / 2
    near = [lb for lb in labels if lb.value is not None and id(lb) not in skip and not _YEAR.fullmatch(lb.text)
            and lb.box[0] - 3 <= x <= lb.box[2] + 3 and b.box[1] - 2.2 * lb.h <= lb.y <= b.box[3] + 0.5 * lb.h]
    return min(near, key=lambda lb: abs(lb.y - b.box[1]), default=None)


def _round(value: float, a: Axis) -> float:
    """No more digits than half a printer's point can carry."""
    unit, digits = abs(a.slope) * 0.05, 0
    while unit < 1 and digits < 6:
        unit, digits = unit * 10, digits + 1
    return round(value, digits)


def _lines(a: Axis, paths: list[Path], labels: list[Label], shared: bool) -> tuple[Found, BBox] | None:
    everything = paths
    paths = [p for p in paths if len(p.points) >= 3 and max(y for _, y in p.points) - min(y for _, y in p.points) > 1
             and max(x for x, _ in p.points) - min(x for x, _ in p.points) > 20
             and all(q[0] >= r[0] - 0.01 for r, q in zip(p.points, p.points[1:]))]
    if not paths:
        return None
    joined: dict[str, list[Point]] = defaultdict(list)
    for p in paths:
        joined[p.color] += p.points
    longest = max(paths, key=lambda p: len(p.points))
    xs = [x for x, _ in longest.points]
    ticks = set(map(id, a.ticks))
    y0, y1 = a.top, a.bottom
    exact = _names(labels, xs, y0, y1, ticks) if len(xs) <= 60 else {}
    dense = len(exact) < len(xs)
    names = exact
    if dense:  # many points, few labels: give the values where the labels stand
        row = [lb for lb in labels if id(lb) not in ticks and y1 - 3 <= lb.box[1] < y1 + 40 and xs[0] - 3 <= lb.x <= xs[-1] + 3]
        if row:
            top = min(row, key=lambda lb: lb.box[1]).box[1]
            row = [lb for lb in row if lb.box[1] - top < 4]
        names = {lb.x: [lb] for lb in row}
    if len(names) < 2:
        return None
    legend = _legend(labels, [], joined, everything)
    chart, used = Chart(page=0), set().union(*(t.items for t in a.ticks))
    for color, pts in joined.items():
        pts.sort()
        points = [(" ".join(lb.text for lb in lbs), _round(a.value(_height(pts, x)), a)) for x, lbs in sorted(names.items())
                  if pts[0][0] - 3 <= x <= pts[-1][0] + 3]
        said_at: dict[int, str] = {}
        if points and len(joined) == 1 and not dense:
            points = _printed_on(points, sorted(names), pts, a, labels, ticks, used, said_at)
        if points:
            name = legend.get(color) or (f"series {len(chart.series) + 1}" if len(joined) > 1 else "")
            chart.series[name] = points
            chart.printed |= {(name, i): text for i, text in said_at.items()}
    for lbs in names.values():
        used |= set().union(*(lb.items for lb in lbs))
    if shared:
        chart.status, chart.reason = "unchecked", "two value axes: a line may belong to the other one"
    elif dense:
        chart.status, chart.reason = "unchecked", "values are given only where the axis has labels"
    elif len(joined) > 1 and len(legend) < len(joined):
        chart.status, chart.reason = "unchecked", "no legend found for the colours"
    boxes = [t.box for t in a.ticks] + [(p[0], p[1], p[0], p[1]) for v in joined.values() for p in v] \
        + [lb.box for v in names.values() for lb in v]
    return Found(chart, used), _hull(boxes)


def _printed_on(points, xs: list[float], pts: list[Point], a: Axis, labels: list[Label], skip: set[int], used: set[int],
                said_at: dict[int, str]):
    """Prefer the figure printed at a point where it agrees with the drawing."""
    out = []
    for (name, value), x in zip(points, xs):
        y = _height(pts, x)
        near = [lb for lb in labels if lb.value is not None and id(lb) not in skip and not _YEAR.fullmatch(lb.text)
                and lb.box[0] - 6 <= x <= lb.box[2] + 6 and abs(lb.y - y) < 2.5 * lb.h
                and abs(lb.value - value) <= 0.02 * abs(value) + 2 * abs(a.slope)]
        if near:
            best = min(near, key=lambda lb: abs(lb.y - y))
            value = best.value
            used |= best.items
            said_at[len(out)] = best.text
        out.append((name, value))
    return out


def _height(pts: list[Point], x: float) -> float:
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[0][1] if x < pts[0][0] else pts[-1][1]


def _legend(labels: list[Label], bars: list[Bar], series, paths: list[Path] = ()) -> dict[str, str]:
    """Names of the colours: a small swatch or short line with text to its right."""
    out = {}
    for color in series:
        marks = [b.box for b in bars if b.color == color and b.box[2] - b.box[0] < 30 and b.box[3] - b.box[1] < 14]
        marks += [(p.points[0][0], p.points[0][1] - 1, p.points[-1][0], p.points[-1][1] + 1) for p in paths
                  if p.color == color and len(p.points) == 2 and p.points[0][1] == p.points[-1][1] and 4 < p.points[-1][0] - p.points[0][0] < 60]
        for m in sorted(marks, key=lambda m: (m[2] - m[0]) * (m[3] - m[1])):
            near = [lb for lb in labels if 0 <= lb.box[0] - m[2] < 12 and abs(lb.y - (m[1] + m[3]) / 2) < 0.6 * lb.h
                    and lb.value is None]
            if near:
                out[color] = min(near, key=lambda lb: lb.box[0]).text
                break
    return out


# -- charts that print their figures and have no axis ----------------------------------


def _printed(labels: list[Label], bars: list[Bar]) -> list[tuple[Found, BBox]]:
    """Bars standing on one line, each with a name and a figure of its own."""
    out = []
    figures = [lb for lb in labels if lb.value is not None and not _YEAR.fullmatch(lb.text)]
    for edge in (3, 1):  # the end they stand on
        groups: list[list[Bar]] = []
        for b in sorted((b for b in bars if not b.dot), key=lambda b: b.box[edge]):
            if groups and b.box[edge] - groups[-1][-1].box[edge] < 0.8:
                groups[-1].append(b)
            else:
                groups.append([b])
        for group in groups:
            slots: dict[int, Bar] = {}  # a pale full-length track may lie under each bar: keep the shorter one
            for b in sorted(group, key=lambda b: b.box[3] - b.box[1], reverse=True):
                slots[round(b.box[0])] = b
            group = sorted(slots.values(), key=lambda b: b.box[0])
            for run in _neighbours(group):
                got = _named_figures(run, figures, labels, edge)
                if got and not _more_colours(run, bars, edge):
                    out.append(got)
    return out


def _more_colours(run: list[Bar], bars: list[Bar], edge: int) -> bool:
    """Stacked or grouped bars carry several figures each. Reading only one colour would mislead."""
    foot, width = run[0].box[edge], run[0].box[2] - run[0].box[0]
    under = set()  # lengths of longer bars lying under these: all equal is only a background track
    for b in bars:
        if b in run or b.box[3] - b.box[1] < 2 or not 0.7 < (b.box[2] - b.box[0]) / width < 1.4:
            continue
        stands = abs(b.box[edge] - foot) < 1
        if stands and run[0].box[2] <= b.box[0] and b.box[2] <= run[-1].box[0] and not any(
                b.box[0] < r.box[2] and b.box[2] > r.box[0] for r in run):
            return True
        for r in run:
            if abs(b.box[0] - r.box[0]) < 1.5 and abs(b.box[2] - r.box[2]) < 1.5:
                # The next colour starts at this one's end, or a little inside it when corners are round.
                start, end = (b.box[edge], b.box[4 - edge]) if edge == 1 else (-b.box[edge], -b.box[4 - edge])
                mine, tip = (r.box[1], r.box[3]) if edge == 1 else (-r.box[3], -r.box[1])
                if mine + 1 < start < tip + 1.5 and end > tip + 1.5:
                    return True
                if stands and b.color != r.color and b.box[3] - b.box[1] > r.box[3] - r.box[1] + 1:
                    under.add(round(b.box[3] - b.box[1]))
    return len(under) > 1


def _neighbours(bars: list[Bar]) -> list[list[Bar]]:
    """Bars at even distances; a wider gap starts another chart."""
    runs: list[list[Bar]] = []
    for b in bars:
        if runs and b.box[0] < runs[-1][-1].box[2]:
            continue
        if runs and not 0.7 < (b.box[2] - b.box[0]) / (runs[-1][-1].box[2] - runs[-1][-1].box[0]) < 1.4:
            runs.append([b])
            continue
        gap = b.box[0] - runs[-1][-1].box[0] if runs else 0
        if runs and (len(runs[-1]) == 1 or gap < 1.4 * (runs[-1][1].box[0] - runs[-1][0].box[0])) and gap < 120:
            runs[-1].append(b)
        else:
            runs.append([b])
    return [r for r in runs if len(r) >= 3]


def _named_figures(bars: list[Bar], figures: list[Label], labels: list[Label], edge: int) -> tuple[Found, BBox] | None:
    if max(b.box[3] - b.box[1] for b in bars) < 12:  # letters of a logo, bullets
        return None
    pitch = median(b.box[0] - a.box[0] for a, b in zip(bars, bars[1:]))
    if len({round(b.box[3] - b.box[1], 1) for b in bars}) < 2 or bars[0].box[2] - bars[0].box[0] > pitch:
        return None
    points, used, boxes, lengths = [], set(), [], []
    lo, hi = min(b.box[1] for b in bars), max(b.box[3] for b in bars)
    foot = bars[0].box[edge]
    up = 1 if edge == 3 else -1  # figures stand towards the end of the bar, never behind its foot

    def beyond(b: Bar, lb: Label) -> float:
        end = b.box[1] if edge == 3 else b.box[3]
        return max(up * (end - lb.y), 0)

    def from_foot(b: Bar, lb: Label) -> float:
        return min(abs(lb.box[1] - foot), abs(lb.box[3] - foot))

    near = [lb for lb in labels if lo - 90 < lb.y < hi + 90]
    said = _in_step(bars, [lb for lb in near if lb in figures and up * (foot - lb.y) > 0], pitch, beyond)
    names = _in_step(bars, [lb for lb in near if lb.value is None or _YEAR.fullmatch(lb.text)], pitch, from_foot)
    if not said or not names:
        return None
    for b, figure, name in zip(bars, said, names):
        points.append((name.text, figure.value))
        lengths.append(b.box[3] - b.box[1])
        used |= figure.items | name.items
        boxes += [b.box, figure.box, name.box]
    if any(len(n) > 40 for n, _ in points) or len({n for n, _ in points}) < len(points) or len(used) < 2 * len(points) - 1:
        return None
    chart = Chart(page=0, series={"": points}, printed={("", i): lb.text for i, lb in enumerate(said)})
    if not _matches(lengths, [abs(v) for _, v in points]):
        chart.status, chart.reason = "unchecked", "printed figures and bar lengths disagree"
    return Found(chart, used), _hull(boxes)


def _matches(lengths: list[float], values: list[float]) -> bool:
    """Do the bars grow with the figures? The scale need not start at zero."""
    n, mx, my = len(values), sum(values) / len(values), sum(lengths) / len(lengths)
    spread = sum((v - mx) ** 2 for v in values)
    if not spread:
        return False
    slope = sum((v - mx) * (h - my) for v, h in zip(values, lengths)) / spread
    worst = max(abs(my + slope * (v - mx) - h) for v, h in zip(values, lengths))
    return slope > 0 and worst <= max(0.12 * (max(lengths) - min(lengths)), 0.8) and n > 2


def _in_step(bars: list[Bar], labels: list[Label], pitch: float, far) -> list[Label] | None:
    """One label for each bar, all at the same offset from their bars; the smallest offset wins."""
    best = None
    first = (bars[0].box[0] + bars[0].box[2]) / 2
    for start in labels:
        shift = start.x - first
        if abs(shift) > 0.95 * pitch:
            continue
        row = []
        for b in bars:
            x = (b.box[0] + b.box[2]) / 2 + shift
            here = [lb for lb in labels if abs(lb.x - x) < 0.12 * pitch + 1]
            if not here:
                break
            row.append(min(here, key=lambda lb: (far(b, lb), abs(lb.x - x))))
        if len(row) == len(bars) and len(set(map(id, row))) == len(row):
            cost = abs(shift) + 0.05 * max(far(b, lb) for b, lb in zip(bars, row))
            if best is None or cost < best[0]:
                best = cost, row
    return best and best[1]


def _hull(boxes: list[BBox]) -> BBox:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _title(labels: list[Label], box: BBox, used: set[int]) -> str:
    above = [lb for lb in labels if lb.value is None and not lb.items & used and box[1] - 60 < lb.box[3] <= box[1] + 0.35 * (box[3] - box[1])
             and lb.box[0] < box[2] and lb.box[2] > box[0] and sum(c.isalpha() for c in lb.text) > 3
             and lb.box[2] - lb.box[0] < 1.5 * (box[2] - box[0])]
    if all(lb.text.startswith("(") for lb in above):
        return ""
    biggest = max(lb.h for lb in above if not lb.text.startswith("("))
    lines = sorted((lb for lb in above if lb.h > 0.9 * biggest), key=lambda lb: -lb.box[3])
    while lines[0].text.startswith("("):  # only a unit
        lines.pop(0)
    title = lines[:1]
    for lb in lines[1:]:  # a title on two lines
        if 0 <= title[-1].box[1] - lb.box[3] + 0.3 * lb.h < 0.7 * lb.h and (
                abs(lb.x - title[-1].x) < 3 or abs(lb.box[0] - title[-1].box[0]) < 2) and len(title) < 3:
            title.append(lb)
    return " ".join(lb.text for lb in reversed(title))


# -- lines, straight from the page's drawing commands ----------------------------------


def paths_of(page, height: float, limit: int = 60_000) -> list[Path]:
    """Every stroked line, in points from the top left."""
    out: list[Path] = []
    left = [limit]
    x, y = ctypes.c_float(), ctypes.c_float()
    rgba = [ctypes.c_uint() for _ in range(4)]

    def matrix(obj) -> tuple[float, ...]:
        m = pdfium_c.FS_MATRIX()
        pdfium_c.FPDFPageObj_GetMatrix(obj, m)
        return m.a, m.b, m.c, m.d, m.e, m.f

    def walk(obj, outer: tuple[float, ...], depth: int) -> None:
        a, b, c, d, e, f = matrix(obj)
        A, B, C, D, E, F = outer
        m = (a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F)
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < 6:
            for k in range(pdfium_c.FPDFFormObj_CountObjects(obj)):
                walk(pdfium_c.FPDFFormObj_GetObject(obj, k), m, depth + 1)
        elif kind == pdfium_c.FPDF_PAGEOBJ_PATH:
            n = pdfium_c.FPDFPath_CountSegments(obj)
            fill, stroke = ctypes.c_int(), ctypes.c_int()
            pdfium_c.FPDFPath_GetDrawMode(obj, fill, stroke)
            if n < 2 or not stroke.value or n > left[0]:
                return
            left[0] -= n
            pdfium_c.FPDFPageObj_GetStrokeColor(obj, *rgba)
            color = "ff" + "".join(f"{v.value:02x}" for v in rgba[:3])
            points: list[Point] = []
            bends = 0
            for k in range(n):
                s = pdfium_c.FPDFPath_GetPathSegment(obj, k)
                what = pdfium_c.FPDFPathSegment_GetType(s)
                if what == pdfium_c.FPDF_SEGMENT_BEZIERTO:
                    bends += 1
                    if bends % 3:
                        continue  # control points
                if what == pdfium_c.FPDF_SEGMENT_MOVETO and len(points) > 1:
                    out.append(Path(points, color))
                    points = []
                elif what == pdfium_c.FPDF_SEGMENT_MOVETO:
                    points = []
                pdfium_c.FPDFPathSegment_GetPoint(s, x, y)
                points.append((x.value * m[0] + y.value * m[2] + m[4], height - (x.value * m[1] + y.value * m[3] + m[5])))
            if len(points) > 1:
                out.append(Path(points, color))

    for k in range(pdfium_c.FPDFPage_CountObjects(page.raw)):
        walk(pdfium_c.FPDFPage_GetObject(page.raw, k), (1, 0, 0, 1, 0, 0), 0)
    return out
