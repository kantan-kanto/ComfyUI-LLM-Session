from __future__ import annotations

from core.reasoning_tokens import ReasoningSplit, split_answer_after_reasoning

# Token ids for a toy vocabulary: control tokens decode to no text.
MODEL, TEXT, THINK, END, USER = 1, 2, 3, 4, 5
_WORDS = {10: "Q", 11: "plan", 12: " more", 13: "Ans", 14: "wer", 15: "old"}


def _detokenize(ids) -> str:
    return "".join(_WORDS.get(int(token), "") for token in ids)


def _split(token_ids, text):
    return split_answer_after_reasoning(
        token_ids,
        text,
        _detokenize,
        reasoning_marker=THINK,
        answer_header=[MODEL, TEXT],
    )


def test_split_returns_none_without_reasoning_marker() -> None:
    # A thinking-off prompt already holds the answer header; nothing to remove.
    assert _split([USER, 10, END, MODEL, TEXT, 13, 14, END], "Answer") is None


def test_split_keeps_the_text_after_the_answer_header() -> None:
    ids = [USER, 10, END, MODEL, THINK, 11, 12, END, MODEL, TEXT, 13, 14, END]

    assert _split(ids, "plan moreAnswer") == ReasoningSplit(
        answer="Answer",
        reasoning="plan more",
        from_tokens=False,
    )


def test_split_ignores_answer_headers_of_earlier_turns() -> None:
    ids = [MODEL, TEXT, 15, END, USER, 10, END, MODEL, THINK, 11, END, MODEL, TEXT, 13, END]

    assert _split(ids, "planAns").answer == "Ans"


def test_split_uses_the_last_reasoning_marker() -> None:
    ids = [MODEL, THINK, 11, END, MODEL, THINK, 12, END, MODEL, TEXT, 13, END]

    # The output text starts at the last marker's reasoning.
    assert _split(ids, " moreAns") == ReasoningSplit(answer="Ans", reasoning=" more", from_tokens=False)


def test_split_finds_an_answer_header_right_after_the_marker() -> None:
    # Empty reasoning: the model opened its answer at once.
    ids = [USER, 10, END, MODEL, THINK, MODEL, TEXT, 13, END]

    assert _split(ids, "Ans") == ReasoningSplit(answer="Ans", reasoning="", from_tokens=False)


def test_split_finds_an_answer_header_at_the_end_of_the_context() -> None:
    # The last sampled token is never evaluated, so the header can end the context.
    ids = [USER, 10, END, MODEL, THINK, 11, END, MODEL, TEXT]

    assert _split(ids, "planAns") == ReasoningSplit(answer="Ans", reasoning="plan", from_tokens=False)


def test_split_returns_empty_answer_when_reasoning_has_no_answer_header() -> None:
    # Generation stopped at max_tokens while still reasoning.
    ids = [MODEL, TEXT, 15, END, USER, 10, END, MODEL, THINK, 11, 12]

    assert _split(ids, "plan more") == ReasoningSplit(answer="", reasoning="plan more", from_tokens=False)


def test_split_decodes_the_answer_from_tokens_when_text_does_not_match() -> None:
    ids = [MODEL, THINK, 11, END, MODEL, TEXT, 13, 14, END]

    assert _split(ids, "  plan Answer") == ReasoningSplit(
        answer="Answer",
        reasoning="plan",
        from_tokens=True,
    )


def test_split_answer_header_must_be_contiguous() -> None:
    # MODEL and TEXT apart are not the header.
    ids = [MODEL, THINK, 11, MODEL, 12, TEXT, END]

    assert _split(ids, "plan more").answer == ""
