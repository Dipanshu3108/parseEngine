"""Scoring. Every function compares parsed Markdown with known answers and returns 0..1."""

import html
import re
from collections import Counter
from html.parser import HTMLParser

from rapidfuzz.distance import Indel

_NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?%?")
_WORD = re.compile(r"[a-z0-9][a-z0-9.,%/&'-]*")


def plain(md: str) -> str:
    """Strip Markdown and HTML markup, keeping the words."""
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", md)
    md = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", md)
    md = re.sub(r"</?[a-zA-Z][^>]*>", " ", md)
    md = re.sub(r"(?m)^\s*\|?[\s:|-]+\|?\s*$", " ", md)
    md = html.unescape(md).replace("\\", "")
    md = md.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2011: "-", 0x2010: "-", 0xFFFE: "-"})
    return re.sub(r"\s+", " ", re.sub(r"[*#|`_]", " ", md)).strip()


def char_accuracy(truth: str, got: str) -> float:
    """Order-sensitive similarity, ignoring whitespace."""
    a, b = (re.sub(r"\s+", "", plain(s)) for s in (truth, got))
    return Indel.normalized_similarity(a, b)


def _recall(want: Counter, have: Counter) -> tuple[int, int]:
    return sum((want & have).values()), sum(want.values())


def words(s: str) -> Counter:
    return Counter(w.rstrip(".,'-") for w in _WORD.findall(plain(s).lower()))


def numbers(s: str) -> Counter:
    """Numbers with 3+ digits: the figures that must not be wrong."""
    found = (n.strip("()") for n in _NUMBER.findall(plain(s)))
    return Counter(n for n in found if sum(c.isdigit() for c in n) >= 3)


def word_hits(truth: str, got: str) -> tuple[int, int]:
    return _recall(words(truth), words(got))


def number_hits(truth: str, got: str) -> tuple[int, int]:
    return _recall(numbers(truth), numbers(got))


def digit_hits(truth: str, got: str) -> tuple[int, int]:
    """Like number_hits, but 770.209 counts as 770,209. The gap shows separator errors."""
    a, b = (Counter(re.sub(r"\D", "", n) for n in numbers(s).elements()) for s in (truth, got))
    return _recall(a, b)


def order_accuracy(markers: list[str], got: str) -> float:
    """Share of marker pairs found in the right order. A missing marker fails all its pairs."""
    text = plain(got)
    pos = [text.find(m) for m in markers]
    n = len(pos)
    good = sum(0 <= pos[i] < pos[j] for i in range(n) for j in range(i + 1, n))
    return good / (n * (n - 1) / 2)


class _HtmlTables(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._cell, self._held = [], None, {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self.tables.append([])
            self._held = {}
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
            self._fill()
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self._cell = ""
            self._span = int(a.get("colspan") or 1), int(a.get("rowspan") or 1)

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data

    def _fill(self):
        """Place empty cells where an earlier rowspan still occupies the grid."""
        row = self.tables[-1][-1]
        while self._held.get(len(row), 0):
            self._held[len(row)] -= 1
            row.append("")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            row, (cols, rows) = self.tables[-1][-1], self._span
            for k in range(cols):
                if rows > 1:
                    self._held[len(row)] = rows - 1
                row.append(self._cell if k == 0 else "")
            self._cell = None
            self._fill()


def tables(md: str) -> list[list[list[str]]]:
    """All HTML and pipe tables in the Markdown, as grids of cell text."""
    p = _HtmlTables()
    p.feed(md)
    out = p.tables
    block: list[list[str]] = []
    for line in md.splitlines() + [""]:
        s = line.strip()
        if s.startswith("|"):
            if not re.fullmatch(r"[|:\s-]+", s):
                block.append([c.strip() for c in re.split(r"(?<!\\)\|", s.strip("|"))])
        elif block:
            out.append(block)
            block = []
    return out


def _norm(c: str) -> str:
    return re.sub(r"\s+", "", plain(c)).lower()


def _neighbours(grid) -> Counter:
    """Adjacent cell pairs. Unlike raw indexes, these survive one extra row or column."""
    g = [[_norm(c) for c in r] for r in grid]
    pairs = Counter()
    for r in g:
        filled = [c for c in r if c]
        pairs.update(("right", a, b) for a, b in zip(filled, filled[1:]))
    for col in range(max(map(len, g), default=0)):
        filled = [r[col] for r in g if col < len(r) and r[col]]
        pairs.update(("down", a, b) for a, b in zip(filled, filled[1:]))
    return pairs


def table_f1(truth_grid, md: str) -> float:
    """F1 over adjacent cell pairs, against all tables found on the page."""
    want, have = _neighbours(truth_grid), Counter()
    for t in tables(md):
        have += _neighbours(t)
    hit = sum((want & have).values())
    return 2 * hit / (sum(want.values()) + sum(have.values())) if hit else 0.0


def cell_hits(truth_grid: list[list[str]], grids: list[list[list[str]]]) -> tuple[int, int, set[tuple[int, int, int]]]:
    """Strict: cells whose text is right and in the right row and column.

    Returns hits, cells expected, and which (table, row, column) positions were wrong.
    Rows are paired in order; columns that are empty everywhere do not count.
    """
    def clean(g):
        g = [[_norm(c) for c in r] for r in g]
        width = max(map(len, g), default=0)
        g = [r + [""] * (width - len(r)) for r in g]
        keep = [c for c in range(width) if any(r[c] for r in g)]
        return [[r[c] for c in keep] for r in g], keep

    want, _ = clean(truth_grid)
    total, hits, wrong = sum(bool(c) for r in want for c in r), 0, set()
    rows = []  # all tables on the page, one after another
    for t, g in enumerate(grids):
        cleaned, keep = clean(g)
        rows += [(t, i, keep, r) for i, r in enumerate(cleaned)]

    def same(a, b):
        return sum(x == y != "" for x, y in zip(a, b)) if len(a) == len(b) else 0

    n, m = len(want), len(rows)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + same(want[i], rows[j][3]))
    i = j = 0
    good = set()
    while i < n and j < m:
        s = same(want[i], rows[j][3])
        if s and best[i][j] == best[i + 1][j + 1] + s:
            t, r, keep, cells = rows[j]
            hits += s
            good |= {(t, r, keep[c]) for c, x in enumerate(cells) if x == want[i][c]}
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    for t, r, keep, cells in rows:
        wrong |= {(t, r, keep[c]) for c, x in enumerate(cells) if x and (t, r, keep[c]) not in good}
    return hits, total, wrong


def rows_intact(rows: list[list[str]], md: str) -> int:
    """How many rows have all their values side by side, in order, alone in one table row."""
    got = [[_norm(c) for c in r if _norm(c)] for t in tables(md) for r in t]
    want = [[_norm(c) for c in r] for r in rows]
    return sum(any(g[-len(w):] == w and len(g) <= len(w) + 2 for g in got) for w in want)


def chart_recall(points: list[tuple[str, float]], md: str, tol: float = 0.02) -> float:
    """Share of (label, value) points that appear in one table row, value within tol."""
    rows = [r for t in tables(md) for r in t]
    hit = 0
    for label, value in points:
        for r in rows:
            if _norm(label) not in map(_norm, r):
                continue
            nums = [float(n.strip("()%").replace(",", "")) for c in r for n in _NUMBER.findall(c)]
            if any(abs(n - value) <= tol * abs(value) for n in nums):
                hit += 1
                break
    return hit / len(points)
