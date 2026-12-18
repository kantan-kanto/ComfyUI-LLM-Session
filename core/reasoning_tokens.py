# Separate an answer from reasoning when only control tokens delimit the two.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence


@dataclass(frozen=True)
class ReasoningSplit:
    """The answer and reasoning found in one generation.

    from_tokens is True when the generated text did not start with the decoded
    reasoning, so the answer was decoded from the token ids instead. That
    answer can miss the last token when generation stopped at max_tokens.
    """

    answer: str
    reasoning: str
    from_tokens: bool


def _find_sequence(token_ids: Sequence[int], sequence: Sequence[int], start: int) -> Optional[int]:
    width = len(sequence)
    for index in range(start, len(token_ids) - width + 1):
        if list(token_ids[index:index + width]) == list(sequence):
            return index
    return None


def split_answer_after_reasoning(
    token_ids: Sequence[int],
    text: str,
    detokenize: Callable[[Sequence[int]], str],
    *,
    reasoning_marker: int,
    answer_header: Sequence[int],
) -> Optional[ReasoningSplit]:
    """Split text, the decoded output of a generation, at its answer header.

    token_ids are the tokens the context holds after the generation: the prompt
    followed by the generated tokens. Reasoning starts at the last
    reasoning_marker and the answer after the first answer_header that follows
    it. Control tokens decode to no text, so the text before the answer is the
    decoded span from the marker to the end of the header.

    Returns None when token_ids hold no reasoning_marker, so text has no
    reasoning to remove. Returns an empty answer when reasoning has no answer
    header after it, as when generation stopped while still reasoning.
    """
    ids = list(token_ids)
    marker_indexes = [index for index, token in enumerate(ids) if token == reasoning_marker]
    if not marker_indexes:
        return None
    marker_index = marker_indexes[-1]
    header_index = _find_sequence(ids, answer_header, marker_index + 1)
    if header_index is None:
        return ReasoningSplit(answer="", reasoning=text, from_tokens=False)

    answer_start = header_index + len(answer_header)
    before_answer = detokenize(ids[marker_index:answer_start])
    if text.startswith(before_answer):
        return ReasoningSplit(
            answer=text[len(before_answer):],
            reasoning=before_answer,
            from_tokens=False,
        )
    return ReasoningSplit(
        answer=detokenize(ids[answer_start:]),
        reasoning=before_answer,
        from_tokens=True,
    )
