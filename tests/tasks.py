"""Stand-ins for the worker task that fail on page 5."""

import os
import time

from parseengine.model import Page, Text


def _pages(first, last):
    return [Page(n, 1, 1, [Text(page=n, text=f"page {n}")]) for n in range(first, last + 1)]


def crash(path, first, last, *_):
    if first <= 5 <= last:
        os._exit(1)
    return _pages(first, last)


def hang(path, first, last, *_):
    if first <= 5 <= last:
        time.sleep(600)
    return _pages(first, last)
