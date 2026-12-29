from parseengine.charts import Bar, Label, Path, read

BLUE, RED = "ff1f77b4", "ffd62728"


def label(text, x, y, n=[0]):
    n[0] += 1
    w = 5 * len(text)
    return Label(text, (x - w / 2, y - 5, x + w / 2, y + 5), {n[0]})


def bar(x, top, foot=200, color=BLUE, width=20):
    return Bar((x - width / 2, top, x + width / 2, foot), color)


AXIS = [label(t, 20 - 2.5 * len(t), y) for t, y in (("0", 200), ("50", 150), ("100", 100), ("150", 50))]
NAMES = [label(t, x, 212) for t, x in (("North", 60), ("South", 120), ("East", 180))]


def values(found):
    return [f.chart.series for f in found]


def test_bars_are_measured_against_the_axis():
    [f] = read([*AXIS, *NAMES], [bar(60, 100), bar(120, 75), bar(180, 170)], list, 1)
    assert f.chart.series[""] == [("North", 100.0), ("South", 125.0), ("East", 30.0)] and f.chart.status == "confident"


def test_bars_without_axis_use_the_printed_figures():
    said = [label(t, x, y) for t, x, y in (("40", 60, 152), ("60", 120, 132), ("10", 180, 182))]
    [f] = read([*NAMES, *said], [bar(60, 160), bar(120, 140), bar(180, 190)], list, 1)
    assert f.chart.series[""] == [("North", 40.0), ("South", 60.0), ("East", 10.0)] and f.chart.status == "confident"


def test_figures_that_contradict_the_bars_are_not_trusted():
    said = [label(t, x, y) for t, x, y in (("90", 60, 152), ("60", 120, 132), ("10", 180, 182))]
    [f] = read([*NAMES, *said], [bar(60, 160), bar(120, 140), bar(180, 190)], list, 1)
    assert f.chart.status == "unchecked"


def test_stacked_bars_without_axis_are_left_as_text():
    said = [label(t, x, 180) for t, x in (("40", 60), ("60", 120), ("50", 180))]
    low = [bar(60, 160), bar(120, 140), bar(180, 150)]
    high = [bar(60, 130, 160, RED), bar(120, 120, 140, RED), bar(180, 110, 150, RED)]
    assert read([*NAMES, *said], low + high, list, 1) == []


def test_stacked_bars_with_round_ends_overlap():
    said = [label(t, x, 180) for t, x in (("40", 60), ("60", 120), ("50", 180))]
    low = [bar(60, 160), bar(120, 140), bar(180, 150)]
    high = [bar(60, 130, 166, RED), bar(120, 120, 146, RED), bar(180, 110, 156, RED)]
    assert read([*NAMES, *said], low + high, list, 1) == []


def test_small_round_bar_in_between_means_the_chart_is_half_read():
    said = [label(t, x, y) for t, x, y in (("40", 60, 152), ("60", 120, 132), ("10", 180, 182))]
    small = Bar((80, 188, 100, 200), RED, dot=True)
    assert read([*NAMES, *said], [bar(60, 160), bar(120, 140), bar(180, 190), small], list, 1) == []


def test_line_chart():
    line = [Path([(60, 100), (120, 75), (180, 170)], BLUE)]
    [f] = read([*AXIS, *NAMES], [], lambda: line, 1)
    assert f.chart.series[""] == [("North", 100.0), ("South", 125.0), ("East", 30.0)]


def test_a_numbered_table_is_not_a_chart():
    numbers = [label(str(k), 20, 50 + 20 * k) for k in range(1, 7)]
    text = [label("Some words", 100, 50 + 20 * k) for k in range(1, 7)]
    stripes = [Bar((10, 40 + 20 * k, 300, 60 + 20 * k), "ffcce0ff") for k in (1, 3, 5)]
    assert read([*numbers, *text], stripes, list, 1) == []


def test_printed_figures_keep_their_spelling():
    said = [label(t, x, y) for t, x, y in (("4,000", 60, 152), ("6,000", 120, 132), ("1,000", 180, 182))]
    [f] = read([*NAMES, *said], [bar(60, 160), bar(120, 140), bar(180, 190)], list, 1)
    assert "| North | 4,000 |" in f.chart.markdown and f.chart.series[""][0] == ("North", 4000.0)
