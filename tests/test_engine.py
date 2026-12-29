from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from reportlab.pdfgen.canvas import Canvas

from parseengine import Engine, Image, ParseError, Table
from parseengine.digital import _RUPEE_CONTEXT, _elements, _insert
from parseengine.model import Cell, Text
from tests import tasks

DOCS = Path(__file__).resolve().parent.parent / "DOCUMENTS"
ICICI = DOCS / "general-performance-review-sep-30-2026.pdf"
NCLT = DOCS / "e7f4035711d70070182dc2486b8e4a7e.pdf"
needs = lambda p: pytest.mark.skipif(not p.exists(), reason=f"{p.name} not present")  # noqa: E731


@pytest.fixture(scope="module")
def engine():
    with Engine(workers=4, ocr="off") as e:
        yield e


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdf") / "twenty.pdf"
    c = Canvas(str(path))
    for n in range(1, 21):
        c.drawString(72, 700, f"This is page number {n} of the test file.")
        c.showPage()
    c.save()
    return path


def test_pages_come_back_complete_and_in_order(engine, pdf):
    doc = engine.parse(pdf)
    assert [p.number for p in doc.pages] == list(range(1, 21))
    assert all(f"page number {p.number} of" in p.markdown for p in doc.pages)
    assert doc.coverage == 1 and not doc.flagged and not doc.errors


def test_stream_can_stop_early_and_engine_still_works(engine, pdf):
    assert next(engine.stream(pdf)).number == 1
    assert len(engine.parse(pdf).pages) == 20


def test_workers_are_replaced_between_documents(pdf, monkeypatch):
    monkeypatch.setattr("parseengine.engine.RECYCLE", 30)
    with Engine(workers=2, ocr="off") as e:
        first = e._pool
        half_read = e.stream(pdf)
        assert next(half_read).number == 1
        e.parse(pdf)
        assert e._pool is first
        assert len(e.parse(pdf).pages) == 20 and e._pool is not first
        assert len(list(half_read)) == 19  # what the old workers were doing still arrives


def test_unreadable_file(engine, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ParseError):
        engine.parse(bad)
    with pytest.raises(ParseError):
        engine.parse(tmp_path / "missing.pdf")


@pytest.mark.parametrize("task, message", [(tasks.crash, "crashed"), (tasks.hang, "timed out")])
def test_one_bad_page_does_not_lose_the_rest(pdf, task, message):
    with Engine(workers=3, chunk_timeout=3, ocr="off") as e:
        e._task = task
        doc = e.parse(pdf)
        assert [x.page for x in doc.errors] == [5] and message in doc.errors[0].message
        assert [p.number for p in doc.pages if p.elements] == [n for n in range(1, 21) if n != 5]
        assert doc.coverage == 19 / 20
        del e._task  # the engine recovers for the next document
        assert not e.parse(pdf).errors


@needs(ICICI)
def test_hidden_ocr_text_is_refused(engine):
    doc = engine.parse(ICICI)
    assert len(doc.flagged) == 11 and doc.coverage == 0
    assert "lllJ" not in doc.markdown  # a wrong figure from the hidden layer


@needs(NCLT)
def test_scan_and_digital_text_on_one_page(engine):
    page = engine.parse(NCLT).pages[48]
    kinds = [type(e) for e in page.elements]
    assert Image in kinds and Text in kinds
    scan = next(i for i, e in enumerate(page.elements) if isinstance(e, Image))
    after = "".join(e.markdown for e in page.elements[scan:])
    assert "We went through the Bank Statements" in after


def test_rupee_repair_leaves_half_years_alone():
    fix = lambda s: _RUPEE_CONTEXT.sub("₹", s)  # noqa: E731
    assert fix("(C in '000)") == "(₹ in '000)"
    assert fix("` 5,000") == "₹ 5,000"
    assert fix("H1 FY26, Schedule C 5, vitamin C in food") == "H1 FY26, Schedule C 5, vitamin C in food"


def test_image_goes_between_the_text_around_it():
    top, low = Text(page=1, text="a", bbox=(0, 0, 100, 10)), Text(page=1, text="b", bbox=(0, 80, 100, 90))
    img = Image(page=1, bbox=(0, 20, 100, 70))
    elements = [top, low]
    _insert(elements, img)
    assert elements == [top, img, low]


def test_table_markdown():
    t = Table(page=1, cells=[[Cell(text="A|B"), Cell(text="C")], [Cell(text="1")]], header_rows=1)
    assert t.markdown == "| A\\|B | C |\n|---|---|\n| 1 | |"


def test_merged_cells_are_written_with_pipes():
    t = Table(page=1, header_rows=2, cells=[
        [Cell(text="Name", rowspan=2), Cell(text="Quarter", colspan=2), Cell(text="")],
        [Cell(text="Jun"), Cell(text="Sep"), Cell(text="")],
        [Cell(text="Income:", colspan=4)],
        [Cell(text="Net"), Cell(text="1,000"), Cell(text="2,000"), Cell(text="")]])
    assert t.markdown.splitlines() == [
        "| Name | Quarter | Quarter |", "|---|---|---|", "| | Jun | Sep |", "| Income: | | |", "| Net | 1,000 | 2,000 |"]


def _item(text, x, y):
    return NS(text=text, x=x, y=y, width=20, height=10, font_name="Arial", font_weight=400, rotation=0, words=[])


def _block(kind, **kw):
    base = dict(kind=kind, text=None, lines=None, header=None, rows=None, header_rows=None, level=None,
                marker=None, bbox=NS(x=0, y=0, width=50, height=10), text_item_indices=[])
    return NS(**{**base, **kw})


def test_no_text_is_dropped_whatever_the_block_type():
    cell = NS(text="42", colspan=None, rowspan=None, text_item_indices=[0])
    page = NS(width=600, height=800,
        text_items=[_item("42", 0, 0), _item("8.22", 0, 20), _item("new", 0, 40), _item("orphan", 0, 60), _item("text", 30, 60)],
        blocks=[_block("merged_table", rows=[[cell]]), _block("grid_fallback", lines=["8.22"], text_item_indices=[1]),
                _block("some_future_kind", text="new", text_item_indices=[2])])
    out = _elements(page, 1)
    assert isinstance(out[0], Table) and out[0].rows == [["42"]]
    assert out[1].status == "flagged" and "8.22" in out[1].markdown
    assert [e.markdown for e in out if e.reason.startswith("text outside")] == ["orphan text"]
    assert any(e.markdown == "new" for e in out)
