from __future__ import annotations

import pytest

from core.context_window import context_turns_limit


@pytest.mark.parametrize(
    ("max_turns", "summarize_old_history", "summary_chunk_turns", "expected"),
    [
        (2, True, 2, 3),
        (2, True, 1, 2),
        (6, True, 3, 8),
        (2, False, 2, 2),
        (2, True, None, 2),
        (0, True, 3, 0),
        (-1, True, 3, -1),
        (None, True, 3, None),
        (2, True, 0, 2),
    ],
    ids=[
        "summary_chunk_of_two",
        "summary_chunk_of_one",
        "summary_chunk_of_three",
        "summary_off",
        "chunk_unknown",
        "no_prior_turns",
        "negative_means_no_prior_turns",
        "no_limit",
        "chunk_below_one_counts_as_one",
    ],
)
def test_context_turns_limit(max_turns, summarize_old_history, summary_chunk_turns, expected) -> None:
    assert (
        context_turns_limit(
            max_turns,
            summarize_old_history=summarize_old_history,
            summary_chunk_turns=summary_chunk_turns,
        )
        == expected
    )
