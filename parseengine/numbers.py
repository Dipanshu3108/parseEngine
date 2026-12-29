"""Repair numbers misread by OCR, using only the way numbers are written.

OCR often reads the comma in 770,209 as a dot, with high confidence, so its score cannot
be used to find these. The digits themselves are never changed, except for a letter that
stands inside an otherwise well-formed number (B86,027).
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"(?<![\w.,/-])\d{1,3}(?:[.,]\d+)+(?![\w/]|[.,-]\d)")
_LOOKALIKE = str.maketrans({"B": "8", "O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "Z": "2"})
_WITH_LETTER = re.compile(r"(?<![\w.,/-])[\dBOolISZ]{1,3}(?:[.,][\dBOolISZ]{2,3})*[.,][\dBOolISZ]{3}(?:\.\d{1,2})?(?![\w/]|[.,-]\d)")


def _grouped(first: str, groups: list[str]) -> bool:
    """Western 1,234,567 or Indian 12,34,567 grouping."""
    if not groups or len(groups[-1]) != 3 or first.startswith("0"):
        return False
    rest = groups[:-1]
    return all(len(g) == 3 for g in rest) or (len(first) <= 2 and all(len(g) == 2 for g in rest))


def _repair(token: str) -> str | None:
    """The only sensible reading of a token with several separators, or None."""
    first, *groups = re.split(r"[.,]", token)
    if len(groups) == 3 and "," not in token and all(int(g) <= 255 for g in (first, *groups)):
        return None  # an IP address
    if len(groups) >= 2:
        if _grouped(first, groups):
            return ",".join([first, *groups])
        if len(groups[-1]) <= 2 and _grouped(first, groups[:-1]):
            return ",".join([first, *groups[:-1]]) + "." + groups[-1]
    return None


def repair_page(lines: list[str]) -> list[str]:
    """Repair one page of OCR lines. A lone 86.261 is ambiguous, so the page decides."""
    def letters(m: re.Match) -> str:
        t = m[0]
        digits = sum(c.isdigit() for c in t)
        return t.translate(_LOOKALIKE) if digits >= 3 and digits >= sum(c.isalpha() for c in t) * 2 else t

    lines = [_WITH_LETTER.sub(letters, s) for s in lines]
    lines = [_TOKEN.sub(lambda m: _repair(m[0]) or m[0], s) for s in lines]

    grouped = decimals = 0
    for s in lines:
        for t in _TOKEN.findall(s):
            first, *groups = re.split(r"[.,]", t)
            if "," in t and _grouped(first, [g for g in re.split(r",", t.split(".")[0])[1:]]):
                grouped += 1
            elif "." in t and "," not in t and len(groups) == 1 and len(groups[0]) >= 4:
                decimals += 1  # the page does print long decimals
    if grouped >= 3 and not decimals:
        lines = [re.sub(r"(?<![\w.,/-])([1-9]\d{0,2})\.(\d{3})(?![\w/%]|[.,-]\d)", r"\1,\2", s) for s in lines]
    return lines
