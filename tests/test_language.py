from __future__ import annotations

from omp_local_live.text import detect_language


def test_decomposed_umlaut_counts_as_german():
    assert detect_language("scha\u0308tzen", "en") == "de"
