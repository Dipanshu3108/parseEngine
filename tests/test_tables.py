from parseengine.checks import check, number
from parseengine.model import Cell, Table
from parseengine.scans import judge_cells
from parseengine.tables import Line, Word, build, grow, lines_of, split

W = 5.0  # width of one character
H = 10.0


def words(*rows, y=100.0, pitch=16.0):
    """Each row is a list of (text, x, align); align l, r or c. Returns placed words."""
    out = []
    for i, row in enumerate(rows):
        for text, x, align in row:
            total = len(text) * W
            at = x if align == "l" else x - total if align == "r" else x - total / 2
            for t in text.split():
                out.append(Word(t, at, y + i * pitch, at + len(t) * W, y + i * pitch + H, len(out)))
                at += (len(t) + 0.5) * W
    return out


def table(*rows, rules=(), **kw):
    g = build(lines_of(words(*rows, **kw)), list(rules))
    return [[c.text for c in r] for r in g.cells], g


ROW1 = [("Cash", 10, "l"), ("1,200", 300, "r"), ("900", 400, "r")]
ROW2 = [("Loans", 10, "l"), ("300", 300, "r"), ("1,100", 400, "r")]
TOTAL = [("Total", 10, "l"), ("1,500", 300, "r"), ("2,000", 400, "r")]
HEAD = [("Item", 10, "l"), ("2026", 300, "r"), ("2025", 400, "r")]


def test_plain_table():
    cells, g = table(HEAD, ROW1, ROW2, TOTAL)
    assert cells == [["Item", "2026", "2025"], ["Cash", "1,200", "900"], ["Loans", "300", "1,100"], ["Total", "1,500", "2,000"]]
    assert g.header_rows == 1 and not g.problems


def test_figures_almost_touching_stay_in_two_columns():
    rows = [[("Item", 10, "l"), ("2026", 300, "r"), ("2025", 345, "r")]]
    rows += [[(f"Row {n}", 10, "l"), ("6,38,132", 300, "r"), ("5,40,020", 345, "r")] for n in "abc"]
    assert table(*rows)[0][1] == ["Row a", "6,38,132", "5,40,020"]


def test_wrapped_label_is_one_row():
    cells, _ = table(HEAD, [("Deposits held for", 10, "l"), ("5", 300, "r"), ("6", 400, "r")], [("other purposes", 10, "l")], ROW1, ROW2)
    assert cells[1] == ["Deposits held for other purposes", "5", "6"] and len(cells) == 4


def test_section_heading_is_its_own_row():
    cells, _ = table(HEAD, [("Assets", 10, "l")], ROW1, ROW2)
    assert cells[1] == ["Assets", "", ""] and cells[2][0] == "Cash"


def test_group_header_spans_its_columns():
    top = [("Quarter ended", 337, "c"), ("Year ended", 537, "c")]
    names = [("Item", 10, "l"), ("Gross", 300, "r"), ("Net", 400, "r"), ("Gross", 500, "r"), ("Net", 600, "r")]
    rows = [[(f"Row {n}", 10, "l"), *[("1,234", x, "r") for x in (300, 400, 500, 600)]] for n in "abc"]
    _, g = table(top, names, *rows)
    assert [(c.text, c.colspan) for c in g.cells[0]] == [("", 1), ("Quarter ended", 2), ("Year ended", 2)]
    assert [c.text for c in g.cells[1]] == ["Item", "Gross", "Net", "Gross", "Net"]


def test_blank_cells_stay_blank():
    cells, _ = table(HEAD, ROW1, [("Gifts", 10, "l"), ("70", 400, "r")], ROW2)
    assert cells[2] == ["Gifts", "", "70"]


def test_grow_takes_in_a_header_left_outside():
    lines = lines_of(words(HEAD, ROW1, ROW2, TOTAL))
    assert len(grow((10, 112, 400, 160), lines, [])) == 4


def test_split_at_a_sentence_followed_by_a_new_header():
    said = [("The same balances for the year before are given below:", 10, "l")]
    parts = split(lines_of(words(HEAD, ROW1, ROW2, said, HEAD, ROW1, TOTAL)))
    assert [len(p) for p in parts] == [3, 3]


def test_number_formats():
    assert number("(1,200.50)") == (-1200.5, 2)
    assert number("5975642,12,27") == (59756421227.0, 0)  # crore, lakh, thousand
    assert number("-") == (0.0, 0)
    assert number("12%") is None and number("31,2024") is None


def as_table(rows, header=1):
    return Table(page=1, cells=[[Cell(text=c) for c in r] for r in rows], header_rows=header)


def test_totals_are_verified_and_a_wrong_one_is_named():
    good = [["", "a", "b"], ["x", "100", "250"], ["y", "300", "150"], ["Total", "400", "400"]]
    assert check(as_table(good)).verified == {(r, c) for r in (1, 2, 3) for c in (1, 2)}
    bad = [["", "a", "b", "c"], ["x", "100", "250", "20"], ["y", "300", "150", "90"], ["Total", "400", "400", "810"]]
    assert check(as_table(bad)).suspects == {(1, 3), (2, 3), (3, 3)}


def test_quarters_that_should_make_a_half_year():
    rows = [["", "Q1", "Q2", "H1"], ["a", "100", "200", "300"], ["b", "150", "250", "400"], ["c", "500", "120", "620"],
            ["d", "770", "686", "1,656"]]
    assert check(as_table(rows)).suspects == {(4, 1), (4, 2), (4, 3)}


def test_a_failed_sum_flags_only_its_cells():
    t = as_table([["", "a", "b", "c"], ["x", "100", "250", "20"], ["y", "300", "150", "90"], ["Total", "400", "400", "810"]])
    judge_cells(t, [])
    assert t.status == "flagged" and not t.broken
    assert [c.status for c in t.cells[3]] == ["confident", "confident", "confident", "flagged"]
    assert (3, 1) in t.confident_spots() and (3, 3) not in t.confident_spots()


def test_line_order_does_not_matter():
    w = words(HEAD, ROW1)
    assert [isinstance(ln, Line) and ln.words[0].text for ln in lines_of(w[::-1])] == ["Item", "Cash"]
