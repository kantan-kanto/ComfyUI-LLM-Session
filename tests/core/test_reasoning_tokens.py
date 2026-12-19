from __future__ import annotations

from core.reasoning_tokens import ReasoningSplit, split_answer_after_reasoning, split_answer_by_recipient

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


def _split_by_recipient(text):
    return split_answer_by_recipient(
        text,
        message_start="<|start|>assistant",
        message_body="<|message|>",
        answer_recipient="user",
    )


def test_split_answer_by_recipient_keeps_the_message_to_user():
    text = " to=self<|message|>Plan it.<|start|>assistant to=user<|message|>Answer"

    assert _split_by_recipient(text) == ReasoningSplit(
        answer="Answer",
        reasoning=" to=self<|message|>Plan it.",
        from_tokens=False,
    )


def test_split_answer_by_recipient_drops_commentary_before_the_answer():
    text = (
        " to=self<|message|>Plan.<|start|>assistant to=commentary<|message|>Working."
        "<|start|>assistant to=user<|message|>Answer"
    )

    split = _split_by_recipient(text)

    assert split.answer == "Answer"
    assert split.reasoning == " to=self<|message|>Plan.<|start|>assistant to=commentary<|message|>Working."


def test_split_answer_by_recipient_keeps_an_answer_without_thinking():
    assert _split_by_recipient(" to=user<|message|>Answer") == ReasoningSplit(
        answer="Answer",
        reasoning="",
        from_tokens=False,
    )


def test_split_answer_by_recipient_uses_the_last_message_to_user():
    text = " to=user<|message|>Draft<|start|>assistant to=user<|message|>Final"

    assert _split_by_recipient(text).answer == "Final"


def test_split_answer_by_recipient_returns_empty_answer_while_still_thinking():
    text = " to=self<|message|>Plan it."

    assert _split_by_recipient(text) == ReasoningSplit(answer="", reasoning=text, from_tokens=False)


def test_split_answer_by_recipient_leaves_output_without_a_header_alone():
    # With thinking off the prompt already names the recipient.
    assert _split_by_recipient("Answer mentions to=user<|message|> later") is None


def test_split_answer_by_recipient_ignores_a_header_after_a_headerless_start():
    # Thinking-off output is the answer itself, even if a header appears later in it.
    text = "Answer<|start|>assistant to=user<|message|>Quoted"

    assert _split_by_recipient(text) is None
