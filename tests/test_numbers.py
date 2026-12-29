import pytest

from parseengine.numbers import repair_page

COMMAS = ["705,886 1,511,141 3,061,809"]  # shows how this page writes numbers


@pytest.mark.parametrize("bad, good", [
    ("1.656.236", "1,656,236"), ("1.656,236", "1,656,236"), ("1.063.25", "1,063.25"),
    ("2.724.938.16", "2,724,938.16"), ("(1.260.191)", "(1,260,191)"), ("6.27.805", "6,27,805"),
    ("31.05.250", "31,05,250"), ("B86.027", "886,027"), ("B5,787", "85,787"),
    ("1.063.25 to 1.291.65", "1,063.25 to 1,291.65")])
def test_repairs(bad, good):
    assert repair_page([bad, *COMMAS])[0] == good


@pytest.mark.parametrize("ok", [
    "30.01.2017", "01.04.2025", "Section 2.10.3", "469.90 to 929.80", "14.25%", "v1.2.3", "0.125",
    "IRDA/F&A/CIR/027/01/2017", "12.50", "L67200MH2000PLC129408", "SO 5,000", "1,2,3", "10.10.10.250"])
def test_leaves_alone(ok):
    assert repair_page([ok, *COMMAS])[0] == ok


def test_lone_dot_depends_on_the_page():
    assert repair_page(["770.209", *COMMAS])[0] == "770,209"
    assert repair_page(["770.209"])[0] == "770.209"  # no evidence either way
    assert repair_page(["770.209", "3.14159", *COMMAS])[0] == "770.209"  # page uses decimals
