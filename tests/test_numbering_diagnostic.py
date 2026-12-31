import pytest

from groundwork.evaluation.numbering_diagnostic import rewrite

SOURCE = ("1. Patient aged 54\n2. Seen for dyspnea - 12 days - improving\n"
          "3. No sign of runny nose\n4. Heart rate measured at 57/min")


def test_letters_keep_the_list_but_drop_integers():
    assert rewrite(SOURCE, "letters") == (
        "a. Patient aged 54\nb. Seen for dyspnea - 12 days - improving\n"
        "c. No sign of runny nose\nd. Heart rate measured at 57/min")


def test_stripped_removes_only_leading_markers():
    assert rewrite(SOURCE, "stripped") == (
        "Patient aged 54\nSeen for dyspnea - 12 days - improving\n"
        "No sign of runny nose\nHeart rate measured at 57/min")


def test_numbers_inside_lines_are_kept():
    assert rewrite("1. Temperature 38.5 °C. 2 doses", "stripped") == "Temperature 38.5 °C. 2 doses"
    assert rewrite("1. Temperature 38.5 °C. 2 doses", "letters") == "a. Temperature 38.5 °C. 2 doses"


def test_unknown_variant_is_refused():
    with pytest.raises(ValueError):
        rewrite(SOURCE, "roman")
