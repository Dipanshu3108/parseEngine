"""Read the scanned regions the router found, and turn them into normal page elements.

Our OCR returns loose lines. They are written into a small PDF at the same positions,
together with the table rules, and that PDF goes through the ordinary digital path. So
paragraphs, columns and tables have one implementation, not two.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable, Iterator
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pypdfium2 as pdfium

from . import charts
from .checks import check, number
from .model import BBox, Cell, Chart, Element, Table, Text
from .numbers import repair_page
from .ocr import PAGE_H, PAGE_W, Line, Reading

MAX_DPI = 200
DROP_BELOW = 0.6  # lines the reader itself doubts this much are noise: stamps, photos, specks
SURE_ABOVE = 0.9
CELLS = "cells are hard to read or do not add up"

# Helvetica character widths (1/1000 of the font size), codes 32 to 126
_WIDTHS = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, *[556] * 10, 278, 278, 584,
           584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778,
           722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278,
           556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334,
           260, 334, 584]


_DAY_YEAR = re.compile(r"(?<![\d,.])(\d{1,2}),((?:19|20)\d\d)(?![\d,.])")  # "March 31,2026" lost its space
SLOT_BYTES = (PAGE_H + 2) * (PAGE_W + 2) * 3
_attached: dict[str, SharedMemory] = {}


def render_to(slot: str, *job) -> tuple[tuple[int, ...], float]:
    """Worker task. Like render, but leaves the pixels in shared memory: sending a page
    through the pool's pipe takes longer than drawing it."""
    if slot not in _attached:
        _attached[slot] = SharedMemory(slot)
    img, scale = render(*job)
    np.ndarray(img.shape, np.uint8, _attached[slot].buf)[:] = img
    return img.shape, scale


def render(path: str, page: int, box: BBox, password: str | None) -> tuple[np.ndarray, float]:
    """Render one region (top-left points) and return it with its pixels per point."""
    with pdfium.PdfDocument(path, password=password) as d:
        p = d[page - 1]
        w, h = p.get_size()
        x0, y0, x1, y1 = box
        scale = min(PAGE_H / (y1 - y0), PAGE_W / (x1 - x0), MAX_DPI / 72)
        img = p.render(scale=scale, crop=(x0, h - y1, w - x1, y0), rev_byteorder=False).to_numpy()
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, 2)
        return img[:, :, :3].copy(), scale


def structure(readings: list[tuple[Reading, float]], first_page: int = 1) -> list[list[Element]]:
    """Worker task. Turn OCR readings into elements, positioned in points from each region's top left."""
    for r, _ in readings:
        r.lines = [ln for ln in r.lines if ln.score >= DROP_BELOW]
        for ln, text in zip(r.lines, repair_page([ln.text for ln in r.lines])):
            ln.text = _DAY_YEAR.sub(r"\1, \2", text)
    # Table rules help on some pages and mislead on others, so try both and keep the better.
    plain = _lay_out(readings, first_page, rules=False)
    ruled = _lay_out(readings, first_page, rules=True) if any(r.rules for r, _ in readings) else plain
    out = []
    for (r, scale), a, b in zip(readings, plain, ruled):
        elements = b if _table_quality(b) > _table_quality(a) else a
        lines = [(ln, tuple(v / scale for v in ln.bbox)) for ln in r.lines]
        elements = _with_charts(elements, r, scale, first_page)
        for e in elements:
            _plain(e)
            _judge(e, [(ln, b) for ln, b in lines if e.bbox and _inside(b, e.bbox)])
            if e.bbox and r.turn:
                e.bbox = _turn_back(e.bbox, r.turn, r.width / scale, r.height / scale)
        out.append(elements)
    return out


def _with_charts(elements: list[Element], r: Reading, scale: float, page: int) -> list[Element]:
    """Bar charts on a scan: the bars are solid blocks of colour. Lines and pies are not read."""
    from .digital import _insert

    if len(r.bars) < 2:
        return elements
    labels = [charts.Label(ln.text, tuple(v / scale for v in ln.bbox), {i}) for i, ln in enumerate(r.lines)]
    bars = [charts.Bar(tuple(v / scale for v in q[:4]), q[4]) for q in r.bars]
    for f in charts.read(labels, bars, lambda: [], page):
        if f.chart.status == "confident":
            f.chart.status, f.chart.reason = "unchecked", "measured on a scanned picture"
        spent = set(" ".join(r.lines[i].text for i in f.used).split())
        gone = [e for e in elements if e.bbox and charts._overlap(e.bbox, f.chart.bbox) > 0.5
                and set(_words_of(e)) <= spent]
        elements = [e for e in elements if not any(e is g for g in gone)]
        _insert(elements, f.chart)
    return elements


def _words_of(e: Element) -> list[str]:
    return " ".join(c for row in e.rows for c in row).split() if isinstance(e, Table) else getattr(e, "text", "").split()


def _turn_back(b: BBox, turn: int, w: float, h: float) -> BBox:
    """From the upright image (w by h) to where the text stands on the page."""
    x0, y0, x1, y1 = b
    if turn == 90:
        return y0, w - x1, y1, w - x0
    if turn == 180:
        return w - x1, h - y1, w - x0, h - y0
    return h - y1, x0, h - y0, x1


_STYLE = re.compile(r"~~|</?u>")


def _plain(e: Element) -> None:
    """Drop strikethrough and underline: on a scan these are only rules lying close to text."""
    if isinstance(e, Text):
        e.text = _STYLE.sub("", e.text)
    elif isinstance(e, Table):
        for row in e.cells:
            for c in row:
                c.text = _STYLE.sub("", c.text)


def _lay_out(readings, first_page: int, rules: bool) -> list[list[Element]]:
    from .digital import _elements, _lite

    pages = {p.page_num: p for p in _lite(keep_headers_footers=True).parse(_as_pdf(readings, rules)).pages}
    return [_elements(pages[k], first_page) if k in pages and r.lines else [] for k, (r, _) in enumerate(readings, 1)]


_FIGURE = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?%?")


def _table_quality(elements: list[Element]) -> int:
    """Count figures alone in their cell on a row that has a label; crowded cells count against."""
    total = 0
    for e in elements:
        for row in e.rows if isinstance(e, Table) else ():
            alone = sum(bool(_FIGURE.fullmatch(c.strip())) for c in row)
            crowded = sum(len(_FIGURE.findall(c)) > 1 and not re.search("[A-Za-z]{3}", c) for c in row)
            labelled = any(re.search("[A-Za-z]{3}", c) for c in row)
            total += (alone if labelled else 0) - 2 * crowded
    return total


def _judge(e: Element, lines: list[tuple[Line, BBox]]) -> None:
    e.source = "ocr"
    if isinstance(e, Chart):
        return
    low = [(ln, b) for ln, b in lines if ln.score < SURE_ABOVE]
    if isinstance(e, Table):
        if e.status != "unchecked" and not e.broken:
            judge_cells(e, [b for _, b in low])
    elif low and e.status != "flagged":
        e.status = "flagged"
        e.reason = "hard to read: " + "; ".join(ln.text[:40] for ln, _ in low[:3])


def judge_cells(t: Table, doubtful: list[BBox]) -> None:
    """Flag cells the reader doubts or whose sums fail. A sum that works clears a doubt."""
    found = check(t)
    suspects, count = found.suspects, 0
    for i, row in enumerate(t.cells):
        for k, c in enumerate(row):
            doubt = c.bbox and any(_inside(b, c.bbox) for b in doubtful)
            c.status = "flagged" if (i, k) in suspects or _garbled(c.text) or doubt and (i, k) not in found.verified else "confident"
            count += c.status == "flagged"
    reasons = [r for r in t.reason.split("; ") if r and not r.endswith(CELLS)]
    if count:
        reasons.append(f"{count} {CELLS}")
    t.status, t.reason = "flagged" if reasons else "confident", "; ".join(reasons)


def _garbled(text: str) -> bool:
    """Looks like a figure, but is not a well formed one: (65,.113.61)"""
    return bool(re.fullmatch(r"[(\d.,)%-]{4,}", text)) and bool(re.search(r"\d", text)) and number(text) is None \
        and not text.endswith("%") and not re.fullmatch(r"\d+(?:[.-]\d+)+", text)


def _inside(inner: BBox, outer: BBox) -> bool:
    x, y = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] - 2 <= x <= outer[2] + 2 and outer[1] - 2 <= y <= outer[3] + 2


# -- a minimal PDF writer --------------------------------------------------------------


def _as_pdf(readings: list[tuple[Reading, float]], rules: bool = True) -> bytes:
    # Characters outside ASCII get spare codes, and a table that says what each one means.
    codes: dict[str, int] = {}
    for r, _ in readings:
        for ln in r.lines:
            for ch in ln.text:
                if not " " <= ch <= "~" and ch not in codes and len(codes) < 128:
                    codes[ch] = 128 + len(codes)
    entries = "\n".join(f"<{c:02x}> <{ch.encode('utf-16-be').hex()}>" for ch, c in codes.items())
    ascii_map = "1 beginbfrange\n<20> <7e> <0020>\nendbfrange\n"
    cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def\n"
            "1 begincodespacerange\n<00> <ff>\nendcodespacerange\n" + ascii_map
            + "".join(f"{len(part)} beginbfchar\n" + "\n".join(part) + "\nendbfchar\n"
                      for part in _split(entries.splitlines(), 100))
            + "endcmap end end").encode()
    widths = " ".join(map(str, _WIDTHS + [556] * 129))
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
                            f"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding "
                            f"/FirstChar 32 /LastChar 255 /Widths [{widths}] /ToUnicode 4 0 R >>".encode(),
                            _stream(cmap)]
    kids = []
    for r, scale in readings:
        w, h = r.width / scale, r.height / scale
        objects.append(_stream(_page_content(r, scale, h, codes, rules)))
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] /Contents {len(objects)} 0 R "
                       f"/Resources << /Font << /F 3 0 R >> >> >>".encode())
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(kids)}] >>".encode()

    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.7\n")
    for i, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (i, body))
    start = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    out.write(b"".join(b"%010d 00000 n \n" % o for o in offsets))
    out.write(b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objects) + 1, start))
    return out.getvalue()


def _split(items: list, n: int) -> Iterator[list]:
    return (items[i : i + n] for i in range(0, len(items), n))


def _stream(data: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n%s\nendstream" % (len(data), data)


def _page_content(r: Reading, scale: float, height: float, codes: dict[str, int], rules: bool) -> bytes:
    # Box heights vary with ascenders and noise. Snap near-body sizes to one size, or
    # ordinary lines would look like headings.
    sizes = np.array([(ln.bbox[3] - ln.bbox[1]) / scale * 0.66 for ln in r.lines])
    body = float(np.median(sizes)) if len(sizes) else 10
    out = [b"0.5 w"]
    for x0, y0, x1, y1 in r.rules if rules else ():
        x0, y0, x1, y1 = (v / scale for v in (x0, y0, x1, y1))
        if x1 - x0 > y1 - y0:
            y0 = y1 = (y0 + y1) / 2
        else:
            x0 = x1 = (x0 + x1) / 2
        out.append(f"{x0:.2f} {height - y0:.2f} m {x1:.2f} {height - y1:.2f} l S".encode())
    for ln, size in zip(r.lines, sizes):
        x0, y0, x1, y1 = (v / scale for v in ln.bbox)
        size = body if 0.75 < size / body < 1.3 else size
        pad = (y1 - y0) * 0.18  # the detector's margin around the text
        x0, x1 = x0 + pad, max(x1 - pad, x0 + pad + 1)
        raw = bytes(ord(c) if " " <= c <= "~" else codes.get(c, 63) for c in ln.text)
        natural = sum(_WIDTHS[c - 32] if 32 <= c <= 126 else 556 for c in raw) * size / 1000
        base = height - (y0 + y1) / 2 - size * 0.34
        text = raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
        out.append(b"BT /F %.2f Tf %.1f Tz %.2f %.2f Td (%s) Tj ET"
                   % (size, 100 * (x1 - x0) / max(natural, 0.1), x0, base, text))
    return b"\n".join(out)


# -- LiteParse's own OCR, for machines without a GPU ------------------------------------


def ocria_installed() -> bool:
    try:
        from liteparse import models

        return any("ocria-nano" in str(m) for m in models.list())
    except Exception:
        return False


class OcriaReader:
    """LiteParse's OCRia-nano models. CPU only, and good at tables.

    Their licence forbids business use above $2M of revenue or funding, and use in a
    competing parser, so this is only used where someone installed them on purpose.
    """

    name = "ocria"

    def __init__(self, workers: int):
        from liteparse import LiteParse

        self._lp = LiteParse(ocr_enabled=True, ocr_backend="ocria-nano", output_format="markdown", extract_blocks=True,
                             keep_headers_footers=True, continue_on_page_error=True, num_workers=workers, quiet=True)

    def read(self, images: Iterable[tuple[np.ndarray, float]]) -> list[list[Element]]:
        from PIL import Image as Pil

        from .digital import _elements

        pics, scales = [], []
        for img, scale in images:
            pics.append(Pil.fromarray(img[:, :, ::-1]))
            scales.append(scale)
        if not pics:
            return []
        buf = io.BytesIO()
        # At 72 dpi one pixel is one point, so positions come back in pixels.
        pics[0].save(buf, "PDF", save_all=True, append_images=pics[1:], resolution=72, quality=95)
        pages = {p.page_num: p for p in self._lp.parse(buf.getvalue()).pages}
        out = []
        for k, scale in enumerate(scales, 1):
            elements = _elements(pages[k], 1) if k in pages else []
            _repair(elements)
            for e in elements:
                e.source = "ocr"
                if e.bbox:
                    e.bbox = tuple(v / scale for v in e.bbox)
            out.append(elements)
        return out


def _repair(elements: list[Element]) -> None:
    """Apply the number repair to finished elements, one page's worth together."""
    slots: list[Text | Cell] = []
    for e in elements:
        if isinstance(e, Text):
            slots.append(e)
        elif isinstance(e, Table):
            slots += [c for row in e.cells for c in row]
    for slot, text in zip(slots, repair_page([s.text for s in slots])):
        slot.text = text
