from __future__ import annotations

import pytest

from omp_local_live.text import SpokenUnits, speakable, spoken

UNITS = SpokenUnits({})


@pytest.mark.parametrize("text", ["-\u00a0item", "1.\u00a0item", "#\u00a0item", "-\u3000item", "1.\u202fitem"])
def test_list_and_heading_markers_with_non_breaking_space_are_dropped(text):
    assert speakable(text, UNITS) == "item"
    assert spoken(text, "en", UNITS) == "item"


def test_marker_space_does_not_cross_a_newline():
    assert speakable("-\u00a0\nitem", UNITS) == speakable("- \nitem", UNITS)


def test_bare_marker_line_is_dropped_like_main():
    assert speakable("Intro\n-\nNext", UNITS) == "Intro Next"


def test_consecutive_bare_marker_lines_are_both_dropped():
    assert speakable("+ \n  + item", UNITS) == "item"
