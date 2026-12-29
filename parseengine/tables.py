"""Rebuild tables from word positions and ruling lines.

LiteParse finds where the tables are. Its cells are often damaged: two figures in one cell,
headers left outside, wrapped labels split into rows. So the grid is built again here from
the words themselves. Scans arrive as words with positions too, so they use the same code.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from statistics import median

from .model import BBox, Cell

_FIG = re.compile(r"[(\[]{0,2}[-–−+]?[₹`$€]?\s?(?:\d+(?:,\d{2,3})*(?:\.\d+)?|\.\d+)[)\]]?%?[)\]]?[*#^@$&]{0,3}")
_BLANK = re.compile(r"[-–—−_]+|nil|n\.?a\.?|n\.?m\.?", re.I)
_NOTE = re.compile(r"notes?\b|source\b|[*#^]", re.I)
_BOLD = re.compile(r"bold|black|heavy|semibd|-bd\b", re.I)
_YEAR = re.compile(r"(?:19|20)\d\d(?:-\d\d(?:\d\d)?)?")
_HANGS = re.compile(r"(?:[,;/&(–-]|\b(?:of|and|the|for|to|in|by|with|on|from|or|as|at|under|than|not|per|which|other|its|their|is|are))$", re.I)
_STARTS_LOW = re.compile(r"(?:[a-z]{2}|[)&/]|a |\((?![ivxabcdef]{1,4}\)|[A-Z0-9]\)))")

_UNIT = re.compile(r"\(?(?:amounts?|figures?|all)?\s*(?:are\s)?(?:in\s)?(?:₹|rs\.?|inr|[c`])?\s*(?:in\s)?(?:₹|rs\.?|inr|[c`])?\s*(?:in\s)?['‘’`]?(?:000s?|crores?|lakhs?|lacs?|millions?|billions?)\b", re.I)


@dataclass(slots=True)
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    item: int = -1
    bold: bool = False

    @property
    def fig(self) -> bool:
        return _is_figure(self.text)

    @property
    def value(self) -> bool:
        """A figure, or what stands in a figure's place."""
        return _is_value(self.text)


@lru_cache(50_000)
def _is_figure(text: str) -> bool:
    return bool(_FIG.fullmatch(text))


@lru_cache(50_000)
def _is_value(text: str) -> bool:
    return bool(_FIG.fullmatch(text) or _BLANK.fullmatch(text))


class Seg:
    """Words that belong together: a phrase, or one figure. Its words do not change, so
    what is asked for again and again is worked out once."""

    __slots__ = "words", "x0", "x1", "text", "value", "fig"

    def __init__(self, words: list[Word]):
        self.words = words
        self.x0 = words[0].x0
        self.x1 = max([w.x1 for w in words])
        self.text = " ".join([w.text for w in words])
        self.value = len(words) == 1 and words[0].value
        self.fig = len(words) == 1 and words[0].fig


class Line:
    __slots__ = "words", "segs", "y0", "y1", "mid"

    def __init__(self, words: list[Word]):
        self.words = sorted(words, key=lambda w: w.x0)
        self.segs = _segs(self.words)
        self.y0 = min([w.y0 for w in words])
        self.y1 = max([w.y1 for w in words])
        self.mid = sum([w.y0 + w.y1 for w in words]) / 2 / len(words)


@dataclass(slots=True)
class Grid:
    bbox: BBox
    cells: list[list[Cell]]
    header_rows: int
    used: set[int]  # text items that ended up inside
    problems: list[str]
    broken: bool  # rows or columns are in doubt, not just the header
    missed: list[Word] = field(default_factory=list)  # words of those items that lie outside the table


Rule = tuple[float, float, float, float]  # x0, y0, x1, y1; horizontal or vertical


# -- lines and phrases -----------------------------------------------------------------


def lines_of(words: list[Word]) -> list[Line]:
    out: list[list] = []  # sum of the words' top and bottom, highest top, lowest bottom, words
    for w in sorted(words, key=lambda w: w.y0 + w.y1):
        both, h = w.y0 + w.y1, w.y1 - w.y0
        for ln in reversed(out[-3:]):
            if abs(ln[0] / 2 / len(ln[3]) - both / 2) < 0.33 * min(h, ln[2] - ln[1]):
                ln[0] += both
                ln[1] = min(ln[1], w.y0)
                ln[2] = max(ln[2], w.y1)
                ln[3].append(w)
                break
        else:
            out.append([both, w.y0, w.y1, [w]])
    return sorted([Line(ln[3]) for ln in out], key=lambda ln: ln.mid)


def _segs(words: list[Word]) -> list[Seg]:
    out: list[list[Word]] = []
    for w in words:
        if out:
            p = out[-1][-1]
            gap, h = w.x0 - p.x1, min(w.y1 - w.y0, p.y1 - p.y0)
            year = _YEAR.fullmatch(p.text) or _YEAR.fullmatch(w.text)
            if gap < (0.05 if p.value and w.value else 0.33 if (p.value or w.value) and not year else 0.55) * h:
                out[-1].append(w)
                continue
        out.append([w])
    return [Seg(ws) for ws in out]


# -- columns ---------------------------------------------------------------------------


def columns_of(lines: list[Line], vertical: list[Rule], h: float) -> list[float]:
    """Boundaries between columns, left to right, without the outer edges."""
    start = next((i for i, ln in enumerate(lines) if any(
        s.value and not _YEAR.fullmatch(s.text) for s in ln.segs[1:])), len(lines))
    body = [ln for ln in lines[start:] if len(ln.segs) > 1 and not _numbering(ln)]
    if len(body) < 2:
        body = [ln for ln in lines if len(ln.segs) > 1]
    if not body:
        return []
    x0 = min(ln.words[0].x0 for ln in body)
    x1 = max(s.x1 for ln in body for s in ln.segs)
    n = int((x1 - x0) * 2) + 2
    cover = [0] * (n + 1)
    for ln in body:
        for s in ln.segs:
            weight = 3 if s.value else 1
            cover[max(int((s.x0 - x0) * 2 + 0.5), 0)] += weight
            cover[max(min(int((s.x1 - x0) * 2 + 0.5), n), 0)] -= weight
    # One long phrase running over into empty columns must not hide the gap from all other rows.
    allowed, run, level, cuts = (len(body) >= 6) + len(body) // 25, None, 0, []
    for i in range(n):
        level += cover[i]
        if level <= allowed:
            run = i if run is None else run
        elif run is not None:
            if run > 0:
                cuts.append((x0 + run / 2, x0 + i / 2))
            run = None
    bounds = []
    for a, b in cuts:
        # Two rows of text can share a gap by accident; figures next to it make it real.
        near = [s for ln in body for s in ln.segs if s.value and (abs(s.x1 - a) < 2 * h or abs(s.x0 - b) < 2 * h)]
        if b - a >= (0.1 if near else 0.5 if len(body) > 4 else 1.0) * h:
            over = max((s.x1 for ln in body for s in ln.segs if s.x0 < b - 1 and s.x1 > a + 1), default=a)
            bounds.append((over + b) / 2 if over < b - 0.2 * h else b - min(0.3 * h, (b - a) / 2))

    top, bottom = lines[0].y0, lines[-1].y1
    for x in _merge([r[0] for r in vertical if x0 < r[0] < x1], 3):
        tall = sum(min(r[3], bottom) - max(r[1], top) for r in vertical if abs(r[0] - x) < 2 and r[3] > top and r[1] < bottom)
        crossed = sum(w.x0 < x - 1 and w.x1 > x + 1 for ln in body for w in ln.words)
        if tall > 0.5 * (bottom - top) and crossed <= allowed and all(abs(x - b) > h for b in bounds):
            a = max((s.x1 for ln in body for s in ln.segs if s.x1 <= x + 1), default=x0)
            b = min((s.x0 for ln in body for s in ln.segs if s.x0 >= x - 1), default=x1)
            if not any(a - 1 <= v <= b + 1 for v in bounds):
                bounds.append(x)
    return _split_crowded(sorted(bounds), body, h)


def _merge(xs: list[float], tol: float) -> list[float]:
    out: list[list[float]] = []
    for x in sorted(xs):
        if out and x - out[-1][-1] < tol:
            out[-1].append(x)
        else:
            out.append([x])
    return [sum(g) / len(g) for g in out]


def _split_crowded(bounds: list[float], body: list[Line], h: float) -> list[float]:
    """Split a column in which many rows hold several figures; their right edges line up."""
    edges = [-1e9, *bounds, 1e9]
    extra = []
    for a, b in zip(edges, edges[1:]):
        rows = [r for ln in body if (r := [s for s in ln.segs if s.value and a <= (s.x0 + s.x1) / 2 < b])]
        k = max(map(len, rows), default=0)
        full = [r for r in rows if len(r) == k]
        if k < 2 or len(full) < max(2, 0.15 * len(rows)):
            continue
        for j in range(k - 1):
            left, right = max(r[j].x1 for r in full), min(r[j + 1].x0 for r in full)
            if right > left - 0.5 * h:
                extra.append((left + right) / 2)
    return sorted(bounds + extra)


def _col(bounds: list[float], x: float) -> int:
    return sum(b <= x for b in bounds)


# -- rows ------------------------------------------------------------------------------


@dataclass(slots=True)
class Row:
    cells: list[list[Word]]
    lines: list[Line]

    @property
    def anchored(self) -> bool:
        return any(w.value for c in self.cells[1:] for w in c)


def _numbering(ln: Line) -> bool:
    """A row that only numbers the columns: 1 | 2 | 2.a | 3. Its centring says nothing about them."""
    return len(ln.segs) > 2 and ln.segs[0].text.strip("()") == "1" and all(
        re.fullmatch(r"\(?\d{1,2}(?:\.?[a-z])?\)?", s.text) for s in ln.segs)


def _fill(ln: Line, bounds: list[float], values: list[bool]) -> list[list[Word]]:
    cells: list[list[Word]] = [[] for _ in range(len(bounds) + 1)]
    if _numbering(ln) and len(ln.segs) == len(cells):
        return [list(s.words) for s in ln.segs]
    for s in ln.segs:
        if s.value or len(s.words) == 1:
            cells[_col(bounds, (s.words[0].x0 + s.words[0].x1) / 2)].append(s.words[0])
            continue
        a, b = _col(bounds, s.x0 + 1), _col(bounds, s.x1 - 1)
        if a == b:
            cells[a].extend(s.words)
        elif not any(values[a + 1 : b + 1]) or len(ln.segs) == 1:
            cells[a].extend(s.words)  # a long label running over empty columns
        else:
            for w in s.words:
                cells[_col(bounds, (w.x0 + w.x1) / 2)].append(w)
    return cells


def _text(words: list[Word]) -> str:
    return " ".join(w.text for w in words)


def _ruled(horizontal: list[Rule], y0: float, y1: float, x: float) -> bool:
    return any(y0 <= r[1] <= y1 and r[0] <= x <= r[2] for r in horizontal)


def _rows(lines: list[Line], bounds: list[float], values: list[bool], horizontal: list[Rule]) -> list[Row]:
    rows = [Row(_fill(ln, bounds, values), [ln]) for ln in lines]
    if len(rows) < 2:
        return rows
    label = next((c for c, v in enumerate(values) if not v and sum(bool(r.cells[c]) and len(_text(r.cells[c])) > 4
                                                                  for r in rows) > 0.3 * len(rows)), 0)
    h = median(ln.y1 - ln.y0 for ln in lines)
    firsts = [r for r in rows if r.anchored and r.cells[label]]
    pitch = median([b.lines[0].mid - a.lines[0].mid for a, b in zip(firsts, firsts[1:])] or [h])
    x_label = median([r.cells[label][0].x0 for r in rows if r.cells[label]] or [0]) + 2

    def separated(a: Row, b: Row) -> bool:
        return _ruled(horizontal, a.lines[-1].mid, b.lines[0].mid, x_label)

    def bold(r: Row) -> bool:
        return all(w.bold for w in r.cells[label]) if r.cells[label] else False

    def clash(a: Row, b: Row) -> bool:
        """Both hold a figure in the same column, so they cannot be one row."""
        return any(any(w.value for w in p) and any(w.value for w in q) for p, q in zip(a.cells[1:], b.cells[1:]))

    def joins(a: Row, b: Row) -> bool:
        if clash(a, b):
            return False
        gap = b.lines[0].mid - a.lines[-1].mid
        if dense:
            return not separated(a, b)
        if gap > 1.9 * h:
            return False
        if gap < 0.7 * h:  # figures centred on a wrapped label
            return True
        if textual and (not b.cells[0] or sum(map(bool, b.cells)) < 2):
            return True
        if separated(a, b):
            return False
        la, lb = _text(a.cells[label]), _text(b.cells[label])
        if a.anchored and b.anchored:
            return False
        if la and lb and bold(a) != bold(b):
            return False
        cue = bool(_HANGS.search(la) or _STARTS_LOW.match(lb) or la.count("(") > la.count(")"))
        if not lb:  # another column wraps, or figures stand below their label
            return not b.anchored or not a.anchored
        if b.anchored and not a.anchored:
            return cue and bool(la) and gap < 1.5 * h
        if cue:
            return True
        return gap < 0.82 * pitch and a.anchored and bool(la) and b.cells[label][0].x0 >= a.cells[label][0].x0 - 1

    # Rules between rows settle it, unless what lies between two rules is itself many rows.
    bands: list[list[Row]] = [[rows[0]]]
    for a, b in zip(rows, rows[1:]):
        if separated(a, b):
            bands.append([])
        bands[-1].append(b)
    whole = [not any(clash(a, b) for i, a in enumerate(g) for b in g[i + 1 :]) for g in bands]
    dense = len(bands) >= (3 if any(values) else 2) and sum(whole) >= 0.8 * len(bands)
    textual = not any(values)

    out = [rows[0]]
    for r in rows[1:]:
        if joins(out[-1], r):
            for c, words in zip(out[-1].cells, r.cells):
                c.extend(words)
            out[-1].lines += r.lines
        else:
            out.append(r)
    return out


# -- header ----------------------------------------------------------------------------


def _is_header(ln: Line, bounds: list[float], values: list[bool]) -> bool:
    """No real figure over a figure column. Years and dates are header material."""
    for s in ln.segs:
        if s.value and not _YEAR.fullmatch(s.text) and values[_col(bounds, (s.x0 + s.x1) / 2)]:
            return False
    return True


@dataclass(slots=True)
class _Block:
    """A heading, possibly on several lines."""

    words: list[Word]
    first: int
    last: int

    x0 = property(lambda s: min(w.x0 for w in s.words))
    x1 = property(lambda s: max(w.x1 for w in s.words))
    y0 = property(lambda s: min(w.y0 for w in s.words))
    y1 = property(lambda s: max(w.y1 for w in s.words))


def _header(lines: list[Line], bounds: list[float], extent: list[tuple[float, float]], h: float,
            horizontal: list[Rule], vertical: list[Rule]) -> list[list[Cell]]:
    n = len(bounds) + 1
    blocks: list[_Block] = []
    for ln in lines:
        above = list(blocks)
        for s in ln.segs:
            for part in _cut(s, bounds, vertical):
                new = _Block(part, *_reach(part, extent))
                old = next((b for b in reversed(above) if _continues(b, new, h, horizontal)), None)
                if old:
                    old.words.extend(part)
                    old.first, old.last = min(old.first, new.first), max(old.last, new.last)
                else:
                    blocks.append(new)
    leaf: list[list[Word]] = [[] for _ in range(n)]
    levels: list[list[_Block]] = []
    for b in blocks:
        beside = [o for o in blocks if o is not b and o.y0 < b.y1 - 0.3 * h and o.y1 > b.y0 + 0.3 * h]
        left = max((o.last + 1 for o in beside if o.x1 <= b.x0 + 1), default=0)
        right = min((o.first - 1 for o in beside if o.x0 >= b.x1 - 1), default=n - 1)
        below = any(o.y0 > b.y1 - 0.2 * h and o.first <= b.last and o.last >= b.first and o.first > 0 for o in blocks)
        if not below:
            c, off = _column(b, extent)
            if b.first == b.last or off < 0.5 * h:
                b.first = b.last = c
        else:
            first, last = _widen(b.words, b.first, b.last, left, right, extent, h, horizontal, vertical)
            if first == last and any(o.last > o.first for o in beside):
                free = max(min(first - left, right - last), 0)  # centred over a group, like its neighbours
                wide = max(o.last - o.first for o in beside) // 2
                first, last = first - min(free, wide), last + min(free, wide)
            b.first, b.last = first, last
        if b.first == b.last:
            leaf[b.first].extend(b.words)
        elif levels and any(o.y0 < b.y1 - 0.3 * h and o.y1 > b.y0 + 0.3 * h for o in levels[-1]):
            levels[-1].append(b)
        else:
            levels.append([b])
    out = []
    for level in levels:
        row, c = [], 0
        for b in sorted(level, key=lambda b: b.first):
            first = max(b.first, c)
            if b.last < first:
                row[-1].text += " " + _text(b.words)
                continue
            row += [Cell(text="") for _ in range(first - c)]
            row.append(Cell(text=_text(b.words), colspan=b.last - first + 1, bbox=_around(b.words)))
            c = b.last + 1
        out.append(row + [Cell(text="") for _ in range(n - c)])
    if any(leaf):
        out.append([Cell(text=_text(w), bbox=_around(w)) for w in leaf])
    return out


def _column(b: _Block, extent: list[tuple[float, float]]) -> tuple[int, float]:
    """The one column a lowest level heading belongs to: shared edge or centre first."""
    def off(c: int) -> float:
        lo, hi = extent[c]
        return min(abs(b.x1 - hi), abs(b.x0 - lo), abs(b.x0 + b.x1 - lo - hi) / 2)
    best = min(range(b.first, b.last + 1), key=off)
    return best, off(best)


def _continues(a: _Block, b: _Block, h: float, horizontal: list[Rule]) -> bool:
    """Is b the next line of heading a? Lines of one heading share a centre or an edge."""
    if not -0.5 * h < b.y0 - a.y1 < 0.45 * h or min(a.x1, b.x1) - max(a.x0, b.x0) < 0.5:
        return False
    if any(a.y1 - 0.2 * h < r[1] < b.y1 - 0.4 * h and r[0] < b.x1 and r[2] > b.x0 for r in horizontal):
        return False
    return min(abs(a.x0 - b.x0), abs(a.x1 - b.x1), abs(a.x0 + a.x1 - b.x0 - b.x1) / 2) < 0.3 * h


def _cut(s: Seg, bounds: list[float], vertical: list[Rule]) -> list[list[Word]]:
    """Split a header phrase where two neighbouring headers run into each other."""
    gaps = [q.x0 - p.x1 for p, q in zip(s.words, s.words[1:])]
    if not gaps:
        return [s.words]
    h = s.words[0].y1 - s.words[0].y0
    usual = max(sorted(gaps)[(len(gaps) - 1) // 2] if len(gaps) > 2 else 0.25 * h, 0.12 * h)
    parts, start = [], 0
    for i, gap in enumerate(gaps, 1):
        a, b = s.words[i - 1], s.words[i]
        wall = any(a.x1 - 1 <= r[0] <= b.x0 + 1 and r[1] <= (a.y0 + a.y1) / 2 <= r[3] for r in vertical)
        if wall or gap > 1.4 * usual and _col(bounds, (s.words[start].x0 + a.x1) / 2) != _col(bounds, (b.x0 + b.x1) / 2):
            parts.append(s.words[start:i])
            start = i
    return parts + [s.words[start:]]


def _reach(words: list[Word], extent: list[tuple[float, float]]) -> tuple[int, int]:
    """First and last column a header phrase stands over."""
    x0, x1 = words[0].x0, max(w.x1 for w in words)
    over = [c for c, (a, b) in enumerate(extent) if min(b, x1) - max(a, x0) > 0.3 * max(min(b - a, x1 - x0), 1)]
    if not over:
        c = min(range(len(extent)), key=lambda c: max(extent[c][0] - x1, x0 - extent[c][1]))
        return c, c
    return over[0], over[-1]


def _widen(words: list[Word], a: int, b: int, left: int, right: int, extent: list[tuple[float, float]], h: float,
           horizontal: list[Rule], vertical: list[Rule]) -> tuple[int, int]:
    """A group header is often narrower than its group: use the line under it, or its centring."""
    x0, x1, bottom = words[0].x0, max(w.x1 for w in words), max(w.y1 for w in words)
    if a == 0:
        return (a, b) if b == 0 or extent[0][1] < x0 else (0, 0)
    mid = (x0 + x1) / 2
    lo, hi = extent[a][0], extent[b][1]
    y = (words[0].y0 + words[0].y1) / 2
    walls = [r[0] for r in vertical if r[1] <= y <= r[3]]
    before, after = max((x for x in walls if x <= x0 + 1), default=None), min((x for x in walls if x >= x1 - 1), default=None)
    if before is not None and after is not None and abs(mid - (before + after) / 2) < 1.5 * h:  # a drawn box around it
        cols = [c for c in range(left, right + 1) if before <= (extent[c][0] + extent[c][1]) / 2 <= after]
        if cols and cols[0] <= a and cols[-1] >= b:
            return cols[0], cols[-1]
    options = [(abs(mid - (extent[i][0] + extent[j][1]) / 2) - 0.1 * h * (a - i + j - b), i, j)
               for i in range(max(left, 1), a + 1) for j in range(b, right + 1)]
    best = min(options, default=(0, a, b))
    if best[0] < (0.35 if a == b else 0.6) * h:
        return best[1:]
    under = [r for r in horizontal if bottom - 0.3 * h <= r[1] <= bottom + 0.8 * h and r[0] <= x0 + 1 and r[2] >= x1 - 1]
    if under:
        r = min(under, key=lambda r: r[2] - r[0])
        cols = [c for c in range(left, right + 1) if r[0] - 2 <= (extent[c][0] + extent[c][1]) / 2 <= r[2] + 2]
        if r[2] - r[0] < 0.75 * (extent[-1][1] - extent[0][0]) and cols and cols[0] <= a and cols[-1] >= b:
            return cols[0], cols[-1]
    return a, b


# -- the whole table -------------------------------------------------------------------


def build(lines: list[Line], rules: list[Rule]) -> Grid | None:
    if len(lines) < 2:
        return None
    h = median(w.y1 - w.y0 for ln in lines for w in ln.words)
    top, bottom = lines[0].y0 - h, lines[-1].y1 + h
    rules = [r for r in rules if r[3] >= top and r[1] <= bottom]
    vertical = [r for r in rules if r[3] - r[1] > r[2] - r[0]]
    horizontal = [r for r in rules if r[3] - r[1] <= r[2] - r[0]]
    horizontal = _without_underlines(horizontal, lines, h)
    while len(lines) > 2 and _NOTE.match(lines[-1].words[0].text) and not any(s.value for s in lines[-1].segs):
        lines = lines[:-1]

    lines = _trim(lines, h)
    if len(lines) < 2:
        return None
    bounds = columns_of(lines, vertical, h)
    bounds = _without_slivers(bounds, lines)
    if not bounds:
        return None
    n = len(bounds) + 1
    texts: list[list[Seg]] = [[] for _ in range(n)]
    start = next((i for i, ln in enumerate(lines) if any(
        s.value and not _YEAR.fullmatch(s.text) and _col(bounds, (s.x0 + s.x1) / 2) for s in ln.segs)), 0)
    for ln in lines[start:]:
        for s in ln.segs:
            texts[_col(bounds, (s.x0 + s.x1) / 2)].append(s)
    values = []
    for c, segs in enumerate(texts):
        figs = sum(s.value for s in segs)
        serial = c == 0 and all(len(s.text.strip("().")) <= 3 for s in segs if s.fig)
        values.append(figs >= 0.5 * len(segs) and figs > 0 and not serial)
    if any(values):
        first = next((i for i, ln in enumerate(lines) if not _is_header(ln, bounds, values)), 0)
    else:
        first = _text_header(lines, horizontal)
    # Label-only lines right above the first figures are rows ("Deposits:"), not headers.
    while any(values) and first > 0 and _label_only(lines[first - 1], bounds, values):
        first -= 1
        if first and any(_col(bounds, (s.x0 + s.x1) / 2) for s in lines[first - 1].segs) and \
                abs(lines[first - 1].mid - lines[first].mid) < 0.9 * h:
            first += 1  # the label's own header, centred beside a taller one
            break
    body = lines[first:]
    extent = []
    for c in range(n):
        segs = [s for ln in body for s in ln.segs if _col(bounds, (s.x0 + s.x1) / 2) == c
                and _col(bounds, s.x0 + 1) == c and _col(bounds, s.x1 - 1) == c]
        lo = bounds[c - 1] if c else min(ln.words[0].x0 for ln in lines)
        hi = bounds[c] if c < n - 1 else max(s.x1 for ln in lines for s in ln.segs)
        extent.append((min(s.x0 for s in segs), max(s.x1 for s in segs)) if segs else (lo, hi))
    _own_column(lines[:first], bounds, extent, h)
    n = len(bounds) + 1
    values = [any(lo <= (s.x0 + s.x1) / 2 <= hi for ln in body for s in ln.segs if s.value) for lo, hi in extent] \
        if n != len(values) else values
    header = _header(lines[:first], bounds, extent, h, horizontal, vertical)
    rows = _rows(body, bounds, values, horizontal)

    cells = header + [[Cell(text=_text(c), bbox=_around(c)) for c in r.cells] for r in rows]
    problems = []
    crowded = sum(sum(w.fig for w in c) > 1 and all(w.value for w in c) for r in rows for c in r.cells)
    if crowded:
        problems.append(f"{crowded} cells hold more than one figure")
    swallowed = sum(any(s.value and any(c.isdigit() for c in s.text) for s in ln.segs[1:] if _col(bounds, s.x0 + 1) == c
                        and not values[c] and _solid(s.text)) for ln in body for c in {_col(bounds, ln.segs[0].x0 + 1)})
    if swallowed and any(values):
        problems.append(f"{swallowed} labels have a figure in them")
    broken = bool(problems)
    if not header:
        problems.append("no header row found")
    words = [w for ln in lines for w in ln.words]
    cells, _ = _drop_empty(cells, n)
    return Grid(_around(words), cells, len(header), {w.item for w in words}, problems, broken)


def _trim(lines: list[Line], h: float) -> list[Line]:
    """Drop what is not table at either end: unit notes, titles, closing sentences, page numbers."""
    first, last = 0, len(lines)
    while first < last and len(lines[first].segs) == 1 and len(lines[first].words) > (3 if first else 8):
        first += 1  # a paragraph above the table
    for i, ln in enumerate(lines[first : first + 3], first):
        if len(ln.segs) <= 2 and _UNIT.match(ln.segs[-1].text) or _prose(ln):
            first = i + 1
    while last - first > 2:
        ln, gap = lines[last - 1], lines[last - 1].mid - lines[last - 2].mid
        if _prose(ln) or len(ln.words) == 1 and ln.words[0].fig and gap > 1.9 * h:
            last -= 1
        else:
            break
    return lines[first:last]


def _without_slivers(bounds: list[float], lines: list[Line]) -> list[float]:
    """Wide word gaps in one justified line can look like a column. Undo columns only that line uses."""
    bounds = list(bounds)
    c = 1
    while len(lines) > 5 and c <= len(bounds):
        inside = [(i, s) for i, ln in enumerate(lines) for s in ln.segs if _col(bounds, (s.x0 + s.x1) / 2) == c]
        if len({i for i, _ in inside}) == 1 and not any(s.value for _, s in inside):
            row = lines[inside[0][0]]
            if any(_col(bounds, (s.x0 + s.x1) / 2) == c - 1 and not s.value for s in row.segs):
                del bounds[c - 1]
                continue
        c += 1
    return bounds


def _without_underlines(rules: list[Rule], lines: list[Line], h: float) -> list[Rule]:
    segs = [s for ln in lines for s in ln.segs if not s.value]
    return [r for r in rules if not any(
        s.x0 - 1.5 <= r[0] and r[2] <= s.x1 + 1.5 and -0.3 * h < r[1] - s.words[0].y1 < 0.15 * h for s in segs)]


def _text_header(lines: list[Line], horizontal: list[Rule]) -> int:
    """Header size of a table without figures: down to the first rule, or the bold lines."""
    for i, (a, b) in enumerate(zip(lines, lines[1:]), 1):
        if _ruled(horizontal, a.mid, b.mid, a.words[0].x0 + 1) or _ruled(horizontal, a.mid, b.mid, b.words[0].x0 + 1):
            return i if i <= 6 else 0
    bold = next((i for i, ln in enumerate(lines) if not all(w.bold for w in ln.words)), 0)
    return bold if bold <= 6 else 0


def _own_column(header: list[Line], bounds: list[float], extent: list[tuple[float, float]], h: float) -> None:
    """A heading over an empty column, such as "Schedule" or "Note", still is a column."""
    segs = [s for ln in header for s in ln.segs]
    for s in segs:
        if any(t.words[0].y0 > s.words[0].y1 - 0.2 * h for t in segs):
            continue  # headings follow below: this one names a group
        for c in range(1, len(extent)):
            lo, hi = extent[c - 1][1] + 0.4 * h, extent[c][0] - 0.4 * h
            if lo < s.x0 and s.x1 < hi and not any(t.x0 < s.x1 + 0.3 * h and t.x1 > s.x0 - 0.3 * h and t is not s
                                                   and (t.x0 < lo or t.x1 > hi) for t in segs):
                bounds[c - 1 : c] = [(lo + s.x0) / 2, (s.x1 + hi) / 2]
                extent.insert(c, (s.x0, s.x1))
                break


def _solid(text: str) -> bool:
    return ("," in text or "." in text) and sum(c.isdigit() for c in text) > 2


def _label_only(ln: Line, bounds: list[float], values: list[bool]) -> bool:
    first_value = values.index(True)
    return all(_col(bounds, s.x0 + 1) < first_value for s in ln.segs) and not (
        first_value and _col(bounds, (ln.segs[0].x0 + ln.segs[-1].x1) / 2) >= first_value)


def _drop_empty(cells: list[list[Cell]], n: int) -> tuple[list[list[Cell]], int]:
    """Remove columns with no text in any row that is not a span."""
    full = [False] * n
    for r in cells:
        c = 0
        for q in r:
            if q.text and q.colspan == 1:
                full[c] = True
            c += q.colspan
    if all(full):
        return cells, n
    out = []
    for r in cells:
        row, c = [], 0
        for q in r:
            keep = sum(full[c : c + q.colspan])
            c += q.colspan
            if keep:
                q.colspan = keep
                row.append(q)
        out.append(row)
    return out, sum(full)


def _around(words: list[Word]) -> BBox | None:
    if not words:
        return None
    return min(w.x0 for w in words), min(w.y0 for w in words), max(w.x1 for w in words), max(w.y1 for w in words)


# -- finding the extent ----------------------------------------------------------------


def _prose(ln: Line) -> bool:
    return len(ln.words) > 6 and ln.words[-1].text[-1] in ".:" and (
        len(ln.segs) == 1 or len(ln.segs) > 5 and not any(_solid(s.text) or _BLANK.fullmatch(s.text) for s in ln.segs))


def _plain(ln: Line) -> bool:
    return not any(s.value and not _YEAR.fullmatch(s.text) for s in ln.segs)


def split(lines: list[Line]) -> list[list[Line]]:
    """Separate tables that LiteParse took for one: a sentence, then a new header."""
    parts, start = [], 0
    for i, ln in enumerate(lines[1:-2], 1):
        if _prose(ln):
            after = next((k for k in range(i + 1, len(lines)) if not _plain(lines[k])), i)
            heads = [k for k in range(i + 1, after) if len(lines[k].segs) > 1]
            if heads and after - i <= 12 and i - start > 1:
                parts.append(lines[start:i])
                start = i + 1
    return [*parts, lines[start:]]


def grow(seed: BBox, lines: list[Line], rules: list[Rule]) -> list[Line]:
    """Lines of the table around a seed box: LiteParse often leaves the header or first rows out."""
    x0, y0, x1, y1 = seed
    inside = [ln for ln in lines if y0 - 1 <= ln.mid <= y1 + 1]
    if len(inside) < 2:
        return inside
    h = median(w.y1 - w.y0 for ln in inside for w in ln.words)
    bounds = columns_of(inside, [], h)
    if not bounds:
        return inside
    gaps = [b.mid - a.mid for a, b in zip(inside, inside[1:])]
    reach = max(1.9 * h, 1.4 * median(gaps))
    at = lines.index(inside[0]), lines.index(inside[-1])
    width = x1 - x0

    def sentence(ln: Line) -> bool:
        if len(ln.segs) > 1 and any(s.value for s in ln.segs[1:]):
            return False
        longest = max(ln.segs, key=lambda s: s.x1 - s.x0)
        span = (longest.x1 - longest.x0) / width
        return len(longest.words) > 6 and (span > 0.6 or span > 0.25 and longest.text[-1] in ".:")

    def wide_rule(a: float, b: float) -> bool:
        """Often drawn in pieces, one per cell."""
        pieces = [(r[1], min(r[2], x1 + 15) - max(r[0], x0 - 15)) for r in rules if a <= r[1] <= b and r[2] - r[0] > r[3] - r[1]]
        return any(sum(max(w, 0) for y, w in pieces if abs(y - top) < 1.5) > 0.8 * width for top, _ in pieces)

    first, last = at
    k, prev = first - 1, lines[first]
    crossed = 0
    while k >= 0 and prev.mid - lines[k].mid < (4 * h if wide_rule(lines[k].mid, prev.mid) else min(reach, 2.6 * h)) \
            and not sentence(lines[k]):
        ln = lines[k]
        crossed += wide_rule(ln.mid, prev.mid)
        columns = {_col(bounds, (s.x0 + s.x1) / 2) for s in ln.segs}
        if crossed > 1 and len(columns) < 2 and not wide_rule(ln.y0 - 6 * h, ln.mid):
            break  # above the table's top edge
        if max(w.y1 - w.y0 for w in ln.words) > 1.35 * h or _UNIT.match(ln.segs[-1].text):
            break
        if columns == {0} and len(prev.segs) > 1 and _plain(prev) and wide_rule(ln.mid, prev.mid):
            break  # a title above the top edge
        s = ln.segs[0]
        group = len(ln.segs) == 1 and len(s.words) <= 6 and 0 not in columns and any(
            ln.mid < r[1] < prev.mid and r[0] <= s.x0 + 1 and r[2] >= s.x1 - 1 for r in rules)
        if len(columns) > 1 or group or wide_rule(ln.y0 - h, ln.mid):
            first = k
        k, prev = k - 1, ln
    k, prev = last + 1, lines[last]
    while k < len(lines) and lines[k].mid - prev.mid < (4 * h if wide_rule(prev.mid, lines[k].mid) else reach) and not sentence(lines[k]):
        ln = lines[k]
        figs = [s for s in ln.segs if s.value and _col(bounds, (s.x0 + s.x1) / 2)]
        others = {_col(bounds, (s.x0 + s.x1) / 2) for s in ln.segs if not s.value}
        if figs and not any(_YEAR.fullmatch(s.text) for s in figs):
            last = k
        elif len(others - {0}) > 0 and len(others) > 1:
            break  # the header of a next table
        k, prev = k + 1, ln
    return lines[first : last + 1]


def turned(words: list[Word], rules: list[Rule], rotation: int, size: float) -> tuple[list[Word], list[Rule], Callable[[BBox], BBox]]:
    """Coordinates in which sideways text reads left to right, and the way back."""
    if rotation == 270:  # reads upwards
        go = lambda x0, y0, x1, y1: (size - y1, x0, size - y0, x1)  # noqa: E731
        back = lambda b: (b[1], size - b[2], b[3], size - b[0])  # noqa: E731
    else:
        go = lambda x0, y0, x1, y1: (y0, size - x1, y1, size - x0)  # noqa: E731
        back = lambda b: (size - b[3], b[0], size - b[1], b[2])  # noqa: E731
    return ([Word(w.text, *go(w.x0, w.y0, w.x1, w.y1), w.item, w.bold) for w in words],
            [go(*r) for r in rules], back)


def _full_width(box: BBox, words: list[Word], others: list[BBox]) -> tuple[float, float]:
    """Left and right edge of the table, including row labels or figure columns the seed box left out."""
    x0, _, x1, _ = box
    rows = []
    for ln in lines_of([w for w in words if box[1] <= (w.y0 + w.y1) / 2 <= box[3]]):
        inside = [s for s in ln.segs if s.x0 >= x0 - 5 and s.x1 <= x1 + 15]
        if any(s.value for s in inside) and not any(b[1] <= ln.mid <= b[3] for b in others):
            rows.append((inside, [s for s in ln.segs if s.x0 < x0 - 5], [s for s in ln.segs if s.x0 > x1 - 5]))
    if not rows:
        return x0, x1
    bare = [out for inside, out, _ in rows if inside[0].value]
    if len(bare) == len(rows) and sum(map(bool, bare)) >= max(2, 0.6 * len(bare)):
        x0 = min(out[0].x0 for out in bare if out)
    more = [out for _, _, out in rows if out and out[0].value]
    if len(more) >= max(2, 0.6 * len(rows)):
        x1 = max(s.x1 for out in more for s in out if s.value)
    return x0, x1


def rebuild(items, vectors, seeds: list[BBox], width: float, height: float,
            fix: Callable[[str, int], str], skip: set[int] = frozenset()) -> list[Grid]:
    """All tables of a page. `items` and `vectors` are LiteParse's, `seeds` the boxes where it saw tables."""
    words: dict[int, list[Word]] = {}
    for i, t in enumerate(items):
        bold = (t.font_weight or 0) >= 600 or bool(_BOLD.search(t.font_name or ""))
        words.setdefault(int(t.rotation or 0) % 360, []).extend(
            Word(fix(w.text, i), w.x, w.y, w.x + w.width, w.y + w.height, i, bold) for w in t.words or () if w.text.strip() and i not in skip)
    rules = [(min(v.x1, v.x2), min(v.y1, v.y2), max(v.x1, v.x2), max(v.y1, v.y2)) for v in vectors
             if (abs(v.x1 - v.x2) < 1) != (abs(v.y1 - v.y2) < 1)]
    out: list[Grid] = []
    used: set[int] = set()
    for seed in sorted(seeds, key=lambda b: (b[0] - b[2]) * (b[3] - b[1])):
        inside = {r: sum(seed[0] <= (w.x0 + w.x1) / 2 <= seed[2] and seed[1] <= (w.y0 + w.y1) / 2 <= seed[3] for w in ws)
                  for r, ws in words.items()}
        rotation = max(inside, key=inside.get, default=0)
        mine, lines_, box, back = words.get(rotation, []), rules, seed, None
        if rotation in (90, 270):
            mine, lines_, back = turned(mine, rules, rotation, height if rotation == 270 else width)
            box = turned([Word("", *seed)], [], rotation, height if rotation == 270 else width)[0][0]
            box = (box.x0, box.y0, box.x1, box.y1)
        others = [b for b in seeds if b != seed]
        left, right = _full_width(box, [w for w in mine if w.item not in used], others) if not back else (box[0], box[2])
        box = (left, box[1], right, box[3])
        near = [w for w in mine if w.item not in used and left - 15 <= (w.x0 + w.x1) / 2 <= right + 15]
        if len(near) < 4:
            continue
        for part in split(grow(box, lines_of(near), lines_)):
            grid = build(part, lines_)
            if not grid or len(grid.cells) < 2:
                continue
            inside = {id(w) for ln in part for w in ln.words}
            grid.missed = [w for w in mine if w.item in grid.used - used and id(w) not in inside]
            used |= grid.used
            if back:
                grid.bbox = back(grid.bbox)
                grid.missed = [Word(w.text, *back((w.x0, w.y0, w.x1, w.y1)), w.item) for w in grid.missed]
                for row in grid.cells:
                    for c in row:
                        c.bbox = back(c.bbox) if c.bbox else None
            out.append(grid)
    return out
