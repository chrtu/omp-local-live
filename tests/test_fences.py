from __future__ import annotations

from omp_local_live.text import SpokenUnits, agent_text, speakable

UNITS = SpokenUnits({})


def test_tilde_fence_is_dropped():
    assert agent_text("Run this:\n~~~\nls -la\n~~~\nDone.") == "Run this:\nDone."


def test_backtick_fence_closes_only_on_a_fence_at_least_as_long():
    assert agent_text("a\n````\n```\nstill code\n````\nb") == "a\nb"


def test_unclosed_fence_runs_to_the_end():
    assert agent_text("before\n```python\nprint(1)") == "before"


def test_decomposed_umlaut_survives_as_one_letter():
    decomposed = "scha\u0308tzen"
    assert speakable(decomposed, UNITS) == "schätzen"




def test_crlf_and_cr_line_ends_close_a_fence():
    assert agent_text("```python\r\ncode\r\n```\r\nAfter") == "After"
    assert agent_text("```python\rcode\r```\rAfter") == "After"


def test_indented_fence_opens_and_closes_at_any_indent_and_keeps_other_indents():
    assert agent_text("Before\n  keep this\n    ```python\nsecret\n    ```\nAfter") == "Before\n  keep this\nAfter"


def test_fence_in_list_item_is_dropped():
    assert agent_text("Before\n- ```\n  secret\n  ```\nAfter") == "Before\nAfter"
    assert agent_text("Before\n1. ```py\n   secret\n   ```\nAfter") == "Before\nAfter"


def test_fence_in_blockquote_is_dropped():
    assert agent_text("Before\n> ````\n> secret\n> ````\nAfter") == "Before\nAfter"


def test_fence_in_nested_blockquote_list_is_dropped():
    assert agent_text("Before\n> - ```\n>   secret\n> - ```\nAfter") == "Before\nAfter"
