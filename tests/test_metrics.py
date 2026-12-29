from bench import metrics as m

GRID = [["Item", "Q1", "Q2"], ["Sales", "770,209", "886,027"], ["Cost", "100", "200"]]
PIPE = "| Item | Q1 | Q2 |\n|---|---|---|\n| Sales | 770,209 | 886,027 |\n| Cost | 100 | 200 |"


def test_perfect_scores():
    assert m.table_f1(GRID, PIPE) == 1
    assert m.char_accuracy("Hello world", "# **Hello** world") == 1
    assert m.number_hits("770,209 and 886,027", PIPE) == (2, 2)


def test_wrong_digit_is_caught():
    bad = PIPE.replace("886,027", "686,027")
    assert m.number_hits("770,209 and 886,027", bad) == (1, 2)
    assert 0 < m.table_f1(GRID, bad) < 1


def test_separator_errors_are_separate_from_digit_errors():
    assert m.number_hits("770,209", "770.209") == (0, 1)
    assert m.digit_hits("770,209", "770.209") == (1, 1)
    assert m.digit_hits("886,027", "686,027") == (0, 1)


def test_swapped_columns_lose_points():
    assert m.table_f1(GRID, PIPE.replace("770,209 | 886,027", "886,027 | 770,209")) < 0.8


def test_text_without_table_scores_zero():
    assert m.table_f1(GRID, "Item Q1 Q2 Sales 770,209 886,027") == 0


def test_html_spans():
    t = '<table><tr><th rowspan="2">A</th><th colspan="2">B</th></tr><tr><td>1</td><td>2</td></tr></table>'
    assert m.tables(t) == [[["A", "B", ""], ["", "1", "2"]]]


def test_order():
    assert m.order_accuracy(["a1", "b2", "c3"], "a1 b2 c3") == 1
    assert m.order_accuracy(["a1", "b2", "c3"], "c3 b2 a1") == 0
    assert m.order_accuracy(["a1", "b2", "c3"], "a1 c3") == 1 / 3


def test_chart_needs_label_and_value_in_one_row():
    md = "| Year | Value |\n|---|---|\n| 2024 | 101 |\n| 2025 | 200 |"
    assert m.chart_recall([("2024", 100), ("2025", 200)], md) == 1
    assert m.chart_recall([("2024", 200), ("2025", 100)], md) == 0
    assert m.chart_recall([("2024", 100)], "2024 100") == 0
