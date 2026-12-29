"""Build test PDFs with known answers. Usage: python -m bench.make_testset

Writes bench/data/dev (for tuning) and bench/data/holdout (check rarely, never tune on it).
"""

import io
import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph,
                                SimpleDocTemplate, Table, TableStyle)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS, DATA = ROOT / "DOCUMENTS", Path(__file__).resolve().parent / "data"
WORDS = ("revenue growth deposits lending branch customer capital reserve income margin quarter policy "
         "premium assets audit board market digital service region credit loan equity share total").split()
ITEMS = ("Interest income", "Fees and commission", "Operating costs", "Staff expenses", "Provisions",
         "Investment income", "Other income", "Depreciation", "Rent and utilities", "Claims paid")


def digital_pages(seed: int, n: int) -> list[tuple[Path, int, str]]:
    """Pick real pages whose text is visible and that have no large pictures."""
    rng, found = random.Random(seed), []
    docs = sorted(DOCS.glob("*.pdf"))
    while len(found) < n and docs:
        path = docs[len(found) % len(docs)]
        with pdfium.PdfDocument(path) as d:
            for _ in range(40):
                i = rng.randrange(len(d))
                page = d[i]
                w, h = page.get_size()
                ok = True
                for o in page.get_objects(max_depth=4):
                    if o.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
                        x0, y0, x1, y1 = o.get_bounds()
                        ok &= (x1 - x0) * (y1 - y0) < 0.05 * w * h
                    elif o.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
                        ok &= pdfium_c.FPDFTextObj_GetTextRenderMode(o.raw) != 3
                text = page.get_textpage().get_text_range()
                if ok and len(text) > 800 and (path, i) not in [(p, k) for p, k, _ in found]:
                    found.append((path, i, text))
                    break
            else:
                docs.remove(path)
    return found


def scan(page, poor: bool, rng) -> Image.Image:
    img = page.render(scale=(150 if poor else 200) / 72).to_pil().convert("RGB")
    if poor:  # tilt, blur, noise, grey paper, heavy JPEG
        img = img.convert("L").rotate(rng.uniform(-1.0, 1.0), Image.BICUBIC, fillcolor=255)
        px = np.asarray(img.filter(ImageFilter.GaussianBlur(0.8)), float) * 0.85 + 25
        px += np.random.default_rng(rng.randrange(2**32)).normal(0, 12, px.shape)
        img = Image.fromarray(px.clip(0, 255).astype("uint8")).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=35 if poor else 85)
    return Image.open(buf)


def save_scans(images, path: Path, dpi: int) -> None:
    images[0].save(path, save_all=True, append_images=images[1:], resolution=dpi)


def make_columns(path: Path, rng, pages: int) -> list[dict]:
    style, story, truth = getSampleStyleSheet()["BodyText"], [], []
    for p in range(pages):
        markers, body = [], []
        for k in range(12):
            mark = f"P{p}K{k}X{rng.randrange(100, 999)}"
            text = f"{mark} " + " ".join(rng.choice(WORDS) for _ in range(38)) + "."
            markers.append(mark)
            body.append(text)
            story.append(Paragraph(text, style))
        story.append(PageBreak())
        truth.append({"text": "\n".join(body), "order": markers})
    w, h = A4
    cols = 2
    cw = (w - 40 * mm) / cols
    frames = [Frame(15 * mm + c * (cw + 10 * mm), 20 * mm, cw, h - 40 * mm) for c in range(cols)]
    doc = BaseDocTemplate(str(path), pagesize=A4)
    doc.addPageTemplates(PageTemplate(frames=frames))
    # Six paragraphs per column, then an explicit jump to the next one.
    from reportlab.platypus import FrameBreak
    flow = []
    for i, item in enumerate(story):
        flow.append(item)
        if i % 13 == 5:
            flow.append(FrameBreak())
    doc.build(flow)
    return truth


def make_tables(path: Path, rng, pages: int) -> list[dict]:
    story, truth = [], []
    for p in range(pages):
        cols = rng.choice((3, 4, 5))
        head = ["Particulars"] + [f"FY {2027 - c}" for c in range(cols)]
        rows = [[name] + [rng.randrange(1_000, 999_999) for _ in range(cols)]
                for name in rng.sample(ITEMS, rng.randrange(5, 10))]
        rows.append(["Total"] + [sum(r[c] for r in rows) for c in range(1, cols + 1)])
        grid = [head] + [[r[0]] + [f"{v:,}" for v in r[1:]] for r in rows]
        t = Table(grid, colWidths=[50 * mm] + [26 * mm] * cols)
        style = [("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        if p % 2 == 0:
            style.append(("GRID", (0, 0), (-1, -1), 0.5, colors.black))
        else:  # no ruling lines except around the header, as in most annual reports
            style += [("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black)]
        t.setStyle(TableStyle(style))
        story += [t, PageBreak()]
        truth.append({"table": grid, "ruled": p % 2 == 0})
    SimpleDocTemplate(str(path), pagesize=A4).build(story)
    return truth


LONG = ("Deposits held at other financial institutions for operational purposes",
        "Performing loans to non-financial corporate clients, loans to retail and small business customers",
        "Provision for depreciation on investments (net of reversals) and other contingencies",
        "Profit on sale of land, buildings and other assets, net of expenses",
        "Payments to and provisions for employees, including contributions to funds",
        "Outflows related to derivative exposures and other collateral requirements")
SHORT = ITEMS + ("Cash in hand", "Quoted", "Unquoted", "Stable deposits", "Borrowings in India", "Advances", "Tax",
                 "Goodwill", "Lease liabilities", "Other assets")


def figure(rng, v: int, dec: int) -> str:
    if v == 0:
        return "-"
    text = f"{abs(v) / 10**dec:,.{dec}f}"
    return f"({text})" if v < 0 else text


def make_hard_tables(path: Path, rng, pages: int) -> list[dict]:
    """Tables with what real reports do: grouped and wrapped headers, wrapped labels, sections, blanks, few rules."""
    small = getSampleStyleSheet()["BodyText"].clone("small", fontSize=8, leading=9.5)
    bold = small.clone("bold", fontName="Helvetica-Bold")
    story, truth = [], []
    for p in range(pages):
        groups, per = (rng.randrange(2, 5), 2) if p % 2 else (1, rng.randrange(2, 7))
        cols, serial, dec = groups * per, p % 3 == 0, rng.choice((0, 0, 2))
        lead = 2 if serial else 1
        head = []
        if groups > 1:
            head.append([""] * lead + [t for g in range(groups) for t in (f"Quarter ended 31 March, {2027 - g}", "")])
            names = ["Total unweighted value", "Total weighted value"]
            head.append((["Sr. No"] if serial else []) + ["Particulars"] + [names[c % 2] for c in range(cols)])
        else:
            head.append((["Sr. No"] if serial else []) + ["Particulars"]
                        + [f"As at March 31, {2027 - c}" for c in range(cols)])
        body, bolds, number, grand = [], [], 0, [0] * cols
        for part in range(rng.randrange(2, 4)):
            body.append(([""] if serial else []) + [f"{'ABC'[part]}. {rng.choice(('Income', 'Assets', 'Expenses', 'Liabilities'))}"]
                        + [""] * cols)
            bolds.append(len(body) - 1)
            total = [0] * cols
            names = rng.sample(SHORT, rng.randrange(2, 6)) + rng.sample(LONG, rng.randrange(0, 3))
            rng.shuffle(names)
            for name in names:
                number += 1
                vals = [0 if rng.random() < 0.08 else rng.randrange(100, 9_999_999) * (-1 if rng.random() < 0.1 else 1)
                        for _ in range(cols)]
                total = [a + b for a, b in zip(total, vals)]
                body.append(([str(number)] if serial else []) + [name] + [figure(rng, v, dec) for v in vals])
            body.append(([""] if serial else []) + ["Total"] + [figure(rng, v, dec) for v in total])
            bolds.append(len(body) - 1)
            grand = [a + b for a, b in zip(grand, total)]
        body.append(([""] if serial else []) + ["Grand total"] + [figure(rng, v, dec) for v in grand])
        bolds.append(len(body) - 1)
        grid = head + body
        room = 180 * mm - (12 * mm if serial else 0)
        widest = max(len(c) for r in body for c in r[lead:]) * 4.6 + 5
        each = min(max(widest, 15 * mm), 32 * mm)
        widths = ([12 * mm] if serial else []) + [max(room - each * cols, 35 * mm)] + [each] * cols
        flow = [[Paragraph(c, bold if i < len(head) or i - len(head) in bolds else small) if k == lead - 1 and c else c
                 for k, c in enumerate(r)] for i, r in enumerate(grid)]
        right = small.clone("right", alignment=2, fontName="Helvetica-Bold")
        centre = right.clone("centre", alignment=1)
        for i in range(len(head)):
            for k in range(lead, len(grid[i])):
                if grid[i][k]:
                    flow[i][k] = Paragraph(grid[i][k], centre if groups > 1 and i == 0 else right)
        n = len(head)
        style = [("FONTSIZE", (0, 0), (-1, -1), 8), ("LEADING", (0, 0), (-1, -1), 9.5), ("ALIGN", (lead, 0), (-1, -1), "RIGHT"),
                 ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                 ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]
        style += [("FONTNAME", (0, n + b), (-1, n + b), "Helvetica-Bold") for b in bolds]
        if groups > 1:
            style += [("SPAN", (lead + 2 * g, 0), (lead + 2 * g + 1, 0)) for g in range(groups)]
        look = ("grid", "lines", "header", "none")[p % 4]
        if look == "grid":
            style.append(("GRID", (0, 0), (-1, -1), 0.4, colors.black))
        elif look == "lines":
            style.append(("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.grey))
        elif look == "header":
            style += [("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, n - 1), (-1, n - 1), 0.8, colors.black),
                      ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black)]
        t = Table(flow, colWidths=widths, style=TableStyle(style))
        story += [Paragraph(f"Schedule {p + 1}: details of the main balances for the year", bold),
                  Paragraph("(Rs. in crore)", right.clone("unit", fontName="Helvetica")), t,
                  Paragraph("Previous year figures have been regrouped where necessary to conform to the current year.", small),
                  PageBreak()]
        truth.append({"table": grid, "look": look, "cells": True})
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm).build(story)
    return truth


def make_charts(path: Path, rng, pages: int) -> list[dict]:
    truth = []
    with PdfPages(path) as pdf:
        for p in range(pages):
            kind = ("bar", "line", "barh")[p % 3]
            labels = [str(2027 - k) for k in range(rng.randrange(4, 8))][::-1]
            values = [round(rng.uniform(10, 950), 1) for _ in labels]
            fig, ax = plt.subplots(figsize=(8.27, 5))
            if kind == "bar":
                ax.bar(labels, values)
            elif kind == "barh":
                ax.barh(labels, values)
            else:
                ax.plot(labels, values, marker="o")
            ax.set_title("Net profit by year")
            printed = p % 2 == 1  # half print their values, half must be read off the axis
            if printed:
                for k, v in enumerate(values):
                    ax.text(*((v, k) if kind == "barh" else (k, v)), f"{v}")
            pdf.savefig(fig)
            plt.close(fig)
            truth.append({"points": list(zip(labels, values)), "kind": kind, "printed": printed})
    return truth


def build(split: str, seed: int, n: int) -> None:
    out, rng = DATA / split, random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    truth = {}
    picked = digital_pages(seed, n)
    if picked:
        images = {False: [], True: []}
        merged = pdfium.PdfDocument.new()
        for path, i, _ in picked:
            with pdfium.PdfDocument(path) as d:
                merged.import_pages(d, [i])
                for poor in images:
                    images[poor].append(scan(d[i], poor, rng))
        merged.save(out / "real_digital.pdf")
        save_scans(images[False], out / "scan_clean.pdf", 200)
        save_scans(images[True], out / "scan_poor.pdf", 150)
        for name in ("real_digital", "scan_clean", "scan_poor"):
            truth[name] = [{"text": t, "loose": True, "from": f"{p.name}#{i + 1}"} for p, i, t in picked]
    truth["columns"] = make_columns(out / "columns.pdf", rng, 6)
    truth["tables"] = make_tables(out / "tables.pdf", rng, 12)
    with pdfium.PdfDocument(out / "tables.pdf") as d:
        save_scans([scan(d[i], False, rng) for i in range(len(d))], out / "tables_scan.pdf", 200)
    truth["tables_scan"] = truth["tables"]
    hard = random.Random(seed + 100)  # its own stream, so the older sets stay as they were
    truth["hard_tables"] = make_hard_tables(out / "hard_tables.pdf", hard, 24)
    with pdfium.PdfDocument(out / "hard_tables.pdf") as d:
        save_scans([scan(d[i], False, hard) for i in range(len(d))], out / "hard_tables_scan.pdf", 200)
        save_scans([scan(d[i], True, hard) for i in range(len(d))], out / "hard_tables_poor.pdf", 150)
    truth["hard_tables_scan"] = truth["hard_tables_poor"] = truth["hard_tables"]
    truth["charts"] = make_charts(out / "charts.pdf", rng, 12)
    with pdfium.PdfDocument(out / "charts.pdf") as d:
        save_scans([scan(d[i], False, hard) for i in range(len(d))], out / "charts_scan.pdf", 200)
    truth["charts_scan"] = truth["charts"]
    (out / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(split, {k: len(v) for k, v in truth.items()})


if __name__ == "__main__":
    build("dev", 1, 28)
    build("holdout", 2, 28)
