"""Runs inside a worker process: a range of pages in, finished Page objects out."""

from __future__ import annotations

import re

import pypdfium2 as pdfium
from liteparse import LiteParse

from . import charts
from .model import BBox, Cell, Element, Image, Page, Table, Text
from .router import Route, route
from .tables import Grid, rebuild

# Some fonts draw the rupee sign in the slot of another character, so the PDF's text says "C" or "`".
_RUPEE_FONT = re.compile("rupee", re.I)
_RUPEE_SLOTS = "CHJ`"
_RUPEE_CONTEXT = re.compile(r"`(?=\s?\d)|(?<![A-Za-z0-9])[CHJ`](?=\s+in\s+(?:['‘’`]?000|crore|lakh|million|billion))", re.I)
_TABLES = ("table", "merged_table", "grid_fallback")
_BAD_CHAR = re.compile("[\ufffd\ue000-\uf8ff]")


def _lite(**options) -> LiteParse:
    return LiteParse(
        ocr_enabled=False,
        ocr_backend="tesseract",  # else an installed ocria-nano also runs on digital pages, ~30x slower
        output_format="markdown",
        extract_blocks=True,
        emit_word_boxes=True,
        extract_vector_graphics=True,
        continue_on_page_error=True,
        num_workers=1,
        quiet=True,
        **options,
    )


def parse_range(path: str, first: int, last: int, keep_headers_footers: bool, password: str | None) -> list[Page]:
    """Parse pages first..last (1-based, inclusive)."""
    result = _lite(keep_headers_footers=keep_headers_footers, target_pages=f"{first}-{last}", password=password).parse(path)
    parsed = {p.page_num: p for p in result.pages}
    failed = {e.page_num: e.message for e in result.page_errors}

    pages = []
    with pdfium.PdfDocument(path, password=password) as pdf:
        for n in range(first, last + 1):
            try:
                pages.append(_page(pdf, n, parsed.get(n), failed.get(n)))
            except Exception as e:  # one bad page must not lose the others
                pages.append(Page(n, 0, 0, error=f"{type(e).__name__}: {e}"))
    return pages


def _page(pdf: pdfium.PdfDocument, n: int, src, failure: str | None) -> Page:
    ok = src is not None and not failure
    # Every page goes through the router. LiteParse's image count looks like a cheap way to
    # skip some, but it reports 0 for real scans, whose hidden text would then be trusted.
    raw = pdf[n - 1]
    try:
        page = Page(n, *raw.get_size())
        if ok:
            page.elements = _elements(src, n, raw)
        else:
            page.error = failure or "the text extractor returned nothing for this page"
        items = src.text_items if ok else []
        found: Route = route(raw, [(t.x, t.y, t.x + t.width, t.y + t.height) for t in items])
    finally:
        raw.close()
    if found.hidden_text:
        page.elements = []
    for r in found.regions:
        img = Image(page=n, bbox=r.bbox, kind=r.kind, source="none")
        if r.kind == "picture":
            img.status, img.reason = "unchecked", "pictures are not searched for text yet"
        else:
            img.status = "flagged"
            img.reason = ("scanned page; its hidden text comes from an earlier OCR run and is not trusted"
                          if found.hidden_text else "image that appears to contain text, needs OCR")
        _insert(page.elements, img)
    return page


def _elements(src, n: int, raw=None) -> list[Element]:
    items = src.text_items or []
    on_page = any(_RUPEE_FONT.search(t.font_name or "") for t in items)

    def fix(text: str | None, indices) -> str:
        text = text or ""
        for i in indices or ():
            t = items[i]
            if _RUPEE_FONT.search(t.font_name or ""):
                for s in (t.text.strip(), *t.text.split()):
                    if s and s[0] in _RUPEE_SLOTS and (len(s) == 1 or not s[1].isalpha()):
                        text = text.replace(s, "₹" + s[1:], 1)
        return _RUPEE_CONTEXT.sub("₹", text) if on_page or "`" in text else text

    seeds = [_box(b.bbox) for b in src.blocks or () if b.kind in _TABLES and b.bbox]
    vectors = getattr(src, "vector_graphics", None)
    lines = vectors.lines if vectors else []
    found = charts.find(items, vectors.shapes, lambda: charts.paths_of(raw, src.height) if raw else [], n,
                        lambda text, i: fix(text, (i,))) if vectors and len(vectors.shapes) + len(lines) > 5 else []
    drawn = {i for f in found for i in f.used}
    # A chart's names and figures also look like a table: the chart has them already.
    seeds = [s for s in seeds if not any(charts._overlap(s, f.chart.bbox) > 0.5 for f in found)]
    grids = rebuild(items, lines, seeds, src.width, src.height, lambda text, i: fix(text, (i,)), drawn) if seeds else []
    taken = {i for g in grids for i in g.used} | drawn

    out: list[Element] = []
    used = set(taken)
    for b in src.blocks or ():
        box = _box(b.bbox)
        mine = [i for q in [b, *(q for r in [b.header or [], *(b.rows or [])] for q in r)] for i in q.text_item_indices or ()]
        if taken.intersection(mine):
            for g in grids:
                if g.used.intersection(mine) and not any(e.bbox == g.bbox for e in out):
                    out.append(_table(g, n))
            for f in found:
                if f.used.intersection(mine) and f.chart not in out:
                    out.append(f.chart)
            rest = sorted(set(mine) - taken)  # what the rebuilt table left over goes to _leftovers
            if b.kind in _TABLES or len(rest) < len(set(mine)):
                continue
        rows = ([b.header] if b.header else []) + (b.rows or [])
        if rows:  # "table" and "merged_table"
            used.update(b.text_item_indices or ())
            used.update(i for r in rows for q in r for i in q.text_item_indices or ())
            cells = [[Cell(text=fix(q.text, q.text_item_indices), colspan=q.colspan or 1, rowspan=q.rowspan or 1)
                      for q in r] for r in rows]
            e = Table(page=n, bbox=box, cells=cells, header_rows=b.header_rows or bool(b.header),
                      status="unchecked", reason="simple layout that no check covers")
            content = " ".join(q.text for r in cells for q in r)
        else:  # rules and figures have no text; images come from the router
            content = fix(b.text or "\n".join(b.lines or ()), b.text_item_indices)
            if not content.strip():
                continue
            used.update(b.text_item_indices or ())
            kind = b.kind if b.kind in ("heading", "list_item", "code") else "paragraph"
            e = Text(page=n, bbox=box, text=content, kind=kind, level=b.level or 0, marker=b.marker or "")
            if b.kind == "grid_fallback":
                e.kind, e.status, e.reason = "code", "flagged", "table found, but its rows and columns could not be recovered"
        if len(_BAD_CHAR.findall(content)) > 0.05 * len(content):
            e.status, e.reason = "flagged", "the font's character map is broken, so the text is unreliable"
        out.append(e)
    for f in found:
        if f.chart not in out:
            _insert(out, f.chart)
    for e in _leftovers(items, used, n, [w for g in grids for w in g.missed]):
        e.text = fix(e.text, ())
        _insert(out, e)
    return out


def _table(g: Grid, n: int) -> Table:
    t = Table(page=n, bbox=g.bbox, cells=g.cells, header_rows=g.header_rows)
    if g.problems:
        t.status, t.reason, t.broken = "flagged", "; ".join(g.problems), g.broken
    return t


def _leftovers(items, used: set[int], n: int, words=()) -> list[Text]:
    """Text that no block claimed, joined into lines, so nothing is dropped silently."""
    lines: list[Text] = []
    rest = [(t.y, t.x, t.y + t.height, t.x + t.width, t.text) for i, t in enumerate(items) if i not in used and t.text.strip()]
    rest += [(w.y0, w.x0, w.y1, w.x1, w.text) for w in words]
    for top, left, bottom, right, text in sorted(rest):
        box, text = (left, top, right, bottom), text.strip()
        last = lines[-1] if lines else None
        if last and abs(last.bbox[1] - top) < 0.5 * max(bottom - top, 1):
            last.text += " " + text
            b = last.bbox
            last.bbox = (min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3]))
        else:
            lines.append(Text(page=n, bbox=box, text=text, status="unchecked",
                              reason="text outside any recognised block"))
    return lines


def _box(r) -> BBox | None:
    return (r.x, r.y, r.x + r.width, r.y + r.height) if r else None


def fill(page: Page, slot: Image, found: list[Element]) -> None:
    """Put what OCR read in place of the scanned region it came from."""
    at = next(i for i, e in enumerate(page.elements) if e is slot)
    if not found:  # a portrait or graphic after all
        slot.kind, slot.status, slot.reason, slot.source = "picture", "confident", "", "ocr"
        return
    dx, dy = slot.bbox[:2]
    for e in found:
        e.page = page.number
        if e.bbox:
            e.bbox = (e.bbox[0] + dx, e.bbox[1] + dy, e.bbox[2] + dx, e.bbox[3] + dy)
    page.elements[at : at + 1] = found


def _insert(elements: list[Element], img: Element) -> None:
    """Place an element after the last element that ends above it in the same column."""
    x0, y0, x1, _ = img.bbox
    at = 0
    for i, e in enumerate(elements):
        if e.bbox and (e.bbox[1] + e.bbox[3]) / 2 <= y0 + 2 and e.bbox[0] < x1 and x0 < e.bbox[2]:
            at = i + 1
    elements.insert(at, img)
