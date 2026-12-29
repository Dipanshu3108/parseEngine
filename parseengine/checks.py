"""Check a table with the arithmetic it already contains: totals, and columns that add up."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from .model import Table

_NUMBER = re.compile(r"([(\[]{0,2})([-–−+]?)[₹`$€]?\s?(\d+(?:,\d{2,3})*)(\.\d+)?([)\]]?)(%?)[)\]]?[*#^@$&]{0,3}")
_DASH = re.compile(r"[-–—−_]+|nil", re.I)
_TOTAL = re.compile(r"\b(?:total|aggregate)\b", re.I)

Spot = tuple[int, int]  # row and column in Table.cells


@lru_cache(50_000)
def number(text: str) -> tuple[float, int] | None:
    """Value and decimals. A dash counts as zero; percentages do not add up, so they are left out."""
    text = text.strip()
    if _DASH.fullmatch(text):
        return 0.0, 0
    m = _NUMBER.fullmatch(text)
    if not m or m[6]:
        return None
    value = float(m[3].replace(",", "") + (m[4] or ""))
    return -value if m[1] or m[2] in ("-", "–", "−") else value, len(m[4] or ".") - 1


@dataclass(slots=True)
class Findings:
    verified: set[Spot] = field(default_factory=set)
    failed: list[list[Spot]] = field(default_factory=list)  # each: cells that should add up and do not

    @property
    def suspects(self) -> set[Spot]:
        """Cells in a failed sum. If other sums clear some of them, the rest are to blame."""
        out: set[Spot] = set()
        for spots in self.failed:
            rest = [s for s in spots if s not in self.verified]
            out.update(rest or spots)
        return out


def _close(parts: list[tuple[float, int]], total: tuple[float, int]) -> bool:
    unit = 10.0 ** -min([d for v, d in [*parts, total] if v] or [0])
    return abs(sum(v for v, _ in parts) - total[0]) <= unit * (0.51 * len(parts) + 0.5 if len(parts) > 2 else 1.01)


def _telling(parts: list[tuple[float, int]], total: tuple[float, int]) -> bool:
    """A sum of small or mostly zero numbers matches by luck."""
    return sum(v != 0 for v, _ in parts) > 1 and abs(total[0]) * 10 ** total[1] >= 100


def check(table: Table) -> Findings:
    found = Findings()
    grid: list[tuple[int, list]] = []
    width = max((len(r) for r in table.cells), default=0)
    for i, row in enumerate(table.cells[table.header_rows :], table.header_rows):
        if len(row) == width and all(c.colspan == 1 for c in row):
            grid.append((i, [number(c.text) for c in row]))
    if width > 1 and len(grid) > 1:
        _down(table, grid, width, found)
        _across(grid, width, found)
    return found


def _down(table: Table, grid, width: int, found: Findings) -> None:
    """Totals under their parts. A total that is found replaces its parts, so grand totals work too."""
    open_rows: list[tuple[int, list]] = []
    for i, nums in grid:
        if not any(n and n[0] for n in nums):
            continue
        named = any(_TOTAL.search(c.text) for c in table.cells[i])
        best = None
        for k in range(2, min(len(open_rows), 40) + 1):
            parts = open_rows[-k:]
            good, bad = [], []
            for c in range(1, width):
                col = [p[1][c] for p in parts if p[1][c]]
                if nums[c] and len(col) > 1 and _telling(col, nums[c]):
                    (good if _close(col, nums[c]) else bad).append(c)
            enough = len(good) >= (1 if named else 2) and len(good) >= len(bad)
            if enough and (best is None or len(good) > len(best[1])):
                best = parts, good, bad
        if best:
            parts, good, bad = best
            for c in good:
                found.verified.update((p[0], c) for p in parts if p[1][c])
                found.verified.add((i, c))
            if len(good) > len(bad) or named:
                found.failed += [[(p[0], c) for p in parts if p[1][c]] + [(i, c)] for c in bad]
            del open_rows[-len(parts) :]
        open_rows.append((i, nums))


def _across(grid, width: int, found: Findings) -> None:
    """Relations that hold in most rows, such as quarter + quarter = half year."""
    relations: list[tuple[list[int], int]] = []
    for k in range(1, width):
        for n in range(2, width):
            for run in (range(k - n, k), range(k + 1, k + 1 + n)):
                if run.start >= 0 and run.stop <= width:
                    relations.append((list(run), k))
        relations += [([a, k], b) for a in range(k + 1, width) for b in range(width) if b not in (a, k) and abs(b - k) <= 3 >= abs(a - k)]
    for parts, total in relations:
        good, bad = [], []
        for i, nums in grid:
            row = [nums[c] for c in parts]
            if all(row) and nums[total] and _telling(row, nums[total]):
                (good if _close(row, nums[total]) else bad).append(i)
        if len(good) >= 3 and len(good) >= 3 * len(bad):
            spots = lambda i: [(i, c) for c in [*parts, total]]  # noqa: E731
            for i in good:
                found.verified.update(spots(i))
            found.failed += [spots(i) for i in bad]
