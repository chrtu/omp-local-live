from __future__ import annotations

from omp_local_live.text import SpokenUnits, spoken


def test_decomposed_custom_unit_key_matches_composed_text():
    units = SpokenUnits({"Ka\u0308se": "cheese"})
    assert spoken("5 K\u00e4se", "en", units) == "5 cheese"
    assert spoken("5 Ka\u0308se", "en", units) == "5 cheese"
