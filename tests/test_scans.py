"""Scans, with a stand-in reader where no models are needed."""

import io

import numpy as np
import pytest
from PIL import Image as Pil
from PIL import ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from parseengine import Engine, Image, scans
from parseengine.ocr import Line, Reading, find_rules, find_tilt
from parseengine.scans import _turn_back, structure

ROWS = [("Sales", "770,209", "886,027"), ("Costs", "116,083", "85,787"), ("Total", "886,292", "971,814")]


def reading(**kw):
    lines = [Line("Report heading text", 0.99, (100, 60, 420, 90))]
    for i, row in enumerate(ROWS):
        lines += [Line(t, 0.99, (x, 200 + 40 * i, x + 130, 226 + 40 * i)) for t, x in zip(row, (100, 500, 800))]
    return Reading(1240, 1754, lines, [], **kw)


def test_loose_lines_become_a_table():
    [elements] = structure([(reading(), 150 / 72)])
    tables = [e for e in elements if type(e).__name__ == "Table"]
    assert [r for t in tables for r in t.rows if any(r)] == [list(r) for r in ROWS]
    assert all(e.source == "ocr" for e in elements) and not tables[0].broken


def test_unusual_characters_survive_the_round_trip():
    r = Reading(1240, 1754, [Line("₹ 5,000 café (a\\b) ✓", 0.99, (100, 100, 700, 130))], [])
    assert structure([(r, 2.0)])[0][0].markdown == "₹ 5,000 café (a\\\\b) ✓"  # Markdown escapes the backslash


def test_doubtful_text_is_flagged_and_noise_dropped():
    r = Reading(1240, 1754, [Line("smudged words here", 0.8, (100, 100, 500, 130)), Line("x#", 0.3, (100, 900, 140, 930))], [])
    [[e]] = structure([(r, 2.0)])
    assert e.status == "flagged" and "smudged" in e.reason


@pytest.mark.parametrize("turn", [90, 180, 270])
def test_turning_back_undoes_the_turn(turn):
    img = np.zeros((200, 100), int)
    img[20:30, 5:45] = 1  # a box at x 5-45, y 20-30
    up = np.rot90(img, -turn // 90)
    ys, xs = np.nonzero(up)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    assert _turn_back(box, turn, up.shape[1], up.shape[0]) == (5, 20, 45, 30)


def test_tilt_is_measured():
    from parseengine.ocr import _rotate

    prob = np.zeros((1184, 832), np.float32)
    for y in range(100, 1000, 60):
        prob[y : y + 8, 100:700] = 1
    assert abs(find_tilt(prob)) < 0.05
    assert find_tilt(_rotate(prob, -0.8, 0)) == pytest.approx(0.8, abs=0.1)


def test_rules_are_not_confused_with_text():
    page = np.full((600, 900, 3), 255, np.uint8)
    page[100:102, 50:850] = 0  # a rule
    page[300:303, 100:400] = 0  # a stroke through the middle of a text line
    assert len(find_rules(page, np.array([[90, 285, 410, 318], [90, 110, 300, 140]]))) == 1


@pytest.fixture(scope="module")
def scan_pdf(tmp_path_factory):
    """Two scanned pages; the second is sideways."""
    img = Pil.new("RGB", (1240, 1754), "white")
    d, font = ImageDraw.Draw(img), ImageFont.load_default(30)
    for i in range(12):
        d.text((120, 150 + 90 * i), f"Line {i} of the scanned page reports 1,234,{500 + i}", "black", font)
    path = tmp_path_factory.mktemp("scan") / "scan.pdf"
    c = Canvas(str(path), pagesize=(595, 842))
    for turned, size in ((img, (595, 842)), (img.rotate(90, expand=True), (842, 595))):
        buf = io.BytesIO()
        turned.save(buf, "PNG")
        c.setPageSize(size)
        c.drawImage(ImageReader(buf), 0, 0, *size)
        c.showPage()
    c.save()
    return path


def test_ocr_off_leaves_scans_flagged(scan_pdf):
    with Engine(workers=2, ocr="off") as e:
        doc = e.parse(scan_pdf)
    assert len(doc.flagged) == 2 and doc.coverage == 0


class FailingReader:
    def run(self, pages):
        next(iter(pages))
        raise RuntimeError("out of GPU memory")


def test_a_failing_reader_flags_the_page_instead_of_losing_the_document(scan_pdf):
    with Engine(workers=2) as e:
        e._reader = FailingReader()
        doc = e.parse(scan_pdf)
    assert len(doc.pages) == 2 and all("out of GPU memory" in x.reason for x in doc.flagged)


class EmptyReader:
    def run(self, pages):
        for p in pages:
            yield Reading(p.shape[1], p.shape[0], [], [])


def test_an_image_without_text_becomes_a_picture(scan_pdf):
    with Engine(workers=2) as e:
        e._reader = EmptyReader()
        doc = e.parse(scan_pdf)
    assert [x.kind for x in doc.elements if isinstance(x, Image)] == ["picture", "picture"] and not doc.flagged


@pytest.mark.parametrize("ocr", ["auto", "ocria"])
def test_scans_are_read(scan_pdf, ocr):
    if ocr == "ocria" and not scans.ocria_installed():
        pytest.skip("ocria-nano is not installed")
    with Engine(workers=2, ocr=ocr) as e:
        doc = e.parse(scan_pdf)
    for page in doc.pages[: 2 if ocr == "auto" else 1]:
        found = sum(f"1,234,{500 + i}" in page.markdown for i in range(12))
        assert found == 12, page.markdown
