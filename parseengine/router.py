"""Decide which parts of a page the PDF's own text cannot be trusted to cover.

Works on regions, because one page can hold both digital text and a pasted scan.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as c

from .model import BBox

MIN_AREA = 0.02  # ignore images smaller than this share of the page (logos, icons)
MAX_DEPTH = 4  # nested form objects
THUMB_DPI = 50


@dataclass(slots=True)
class Region:
    bbox: BBox
    kind: str  # "scan" or "picture"


@dataclass(slots=True)
class Route:
    regions: list[Region] = field(default_factory=list)
    hidden_text: bool = False  # the page's text is an invisible layer from an earlier OCR run


def _objects(page: pdfium.PdfPage) -> tuple[list[BBox], int, int]:
    """Image boxes in PDF coordinates, and how many text objects are invisible and visible."""
    images: list[BBox] = []
    texts: list = []

    def visit(obj, matrix, depth):
        kind = c.FPDFPageObj_GetType(obj)
        if kind == c.FPDF_PAGEOBJ_TEXT:
            texts.append(obj)
        elif kind == c.FPDF_PAGEOBJ_IMAGE:
            v = [ctypes.c_float() for _ in range(4)]
            if c.FPDFPageObj_GetBounds(obj, *v):
                x0, y0, x1, y1 = (q.value for q in v)
                pts = [_apply(matrix, x, y) for x in (x0, x1) for y in (y0, y1)]
                xs, ys = zip(*pts)
                images.append((min(xs), min(ys), max(xs), max(ys)))
        elif kind == c.FPDF_PAGEOBJ_FORM and depth < MAX_DEPTH:
            m = c.FS_MATRIX()
            c.FPDFPageObj_GetMatrix(obj, m)
            inner = _combine((m.a, m.b, m.c, m.d, m.e, m.f), matrix)
            for i in range(c.FPDFFormObj_CountObjects(obj)):
                visit(c.FPDFFormObj_GetObject(obj, i), inner, depth + 1)

    raw = page.raw
    for i in range(c.FPDFPage_CountObjects(raw)):
        visit(c.FPDFPage_GetObject(raw, i), (1, 0, 0, 1, 0, 0), 0)
    if not images:
        return images, 0, len(texts)
    hidden = sum(c.FPDFTextObj_GetTextRenderMode(t) == c.FPDF_TEXTRENDERMODE_INVISIBLE for t in texts)
    return images, hidden, len(texts) - hidden


def _apply(m, x, y):
    a, b, cc, d, e, f = m
    return a * x + cc * y + e, b * x + d * y + f


def _combine(m, n):
    """The matrix that applies m, then n."""
    a, b, cc, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + b * C, a * B + b * D, cc * A + d * C, cc * B + d * D, e * A + f * C + E, e * B + f * D + F)


def _to_view(page: pdfium.PdfPage, box: BBox, w: float, h: float) -> BBox | None:
    """PDF coordinates to points from the visible page's top left, clipped to the page."""
    k = 16  # PageToDevice returns whole numbers, so ask for a finer grid
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[2], box[3])):
        dx, dy = ctypes.c_int(), ctypes.c_int()
        c.FPDF_PageToDevice(page.raw, 0, 0, round(w * k), round(h * k), 0, x, y, dx, dy)
        xs.append(dx.value / k)
        ys.append(dy.value / k)
    x0, x1 = max(min(xs), 0), min(max(xs), w)
    y0, y1 = max(min(ys), 0), min(max(ys), h)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _merge(boxes: list[BBox], gap: float = 2) -> list[BBox]:
    """Join touching images: scanners often store one page as several strips."""
    boxes = list(boxes)
    i = 0
    while i < len(boxes):
        a = boxes[i]
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            if a[0] <= b[2] + gap and b[0] <= a[2] + gap and a[1] <= b[3] + gap and b[1] <= a[3] + gap:
                boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                del boxes[j]
                i = -1
                break
        i += 1
    return boxes


def _looks_scanned(thumb: np.ndarray, box: BBox) -> bool:
    """Mostly paper-coloured with some dark ink, unlike a photo."""
    s = THUMB_DPI / 72
    x0, y0, x1, y1 = (round(v * s) for v in box)
    px = thumb[y0:y1, x0:x1, :3].reshape(-1, 3).astype(np.int16)
    if len(px) < 50:
        return False
    light = px.min(1)
    paper = np.bincount(light >> 3, minlength=32).argmax() * 8 + 4  # commonest brightness
    if paper < 170:
        return False
    is_paper = np.abs(light - paper) <= 24
    ink = px.max(1) < paper - 40
    return is_paper.mean() > 0.55 and 0.005 < ink.mean() < 0.45


def route(page: pdfium.PdfPage, text_boxes: list[BBox]) -> Route:
    """`text_boxes` are the pieces of digital text already found on the page."""
    raw_boxes, hidden, visible = _objects(page)
    if not raw_boxes:
        return Route()
    w, h = page.get_size()
    boxes = [b for r in raw_boxes if (b := _to_view(page, r, w, h))]
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
    boxes = [b for b in _merge(boxes) if area(b) >= MIN_AREA * w * h]
    if hidden > visible and any(area(b) > 0.5 * w * h for b in boxes):
        return Route([Region((0, 0, w, h), "scan")], hidden_text=True)
    if not boxes:
        return Route()

    thumb = None
    out = Route()
    for b in boxes:
        covered = sum(area(i) for t in text_boxes if (i := _overlap(b, t)))
        if covered > 0.04 * area(b):
            continue  # digital text sits on top: this is a background
        if thumb is None:
            thumb = page.render(scale=THUMB_DPI / 72, rev_byteorder=False).to_numpy()
            if thumb.ndim == 2:
                thumb = np.repeat(thumb[:, :, None], 3, 2)
        out.regions.append(Region(b, "scan" if _looks_scanned(thumb, b) else "picture"))
    return out


def _overlap(a: BBox, b: BBox) -> BBox | None:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None
