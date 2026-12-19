# Separate an answer from reasoning: by control tokens in the context, or by the
# recipient headers of addressed messages in the output text.
from __future__ import annotations

import re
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


def split_answer_by_recipient(
    text: str,
    *,
    message_start: str,
    message_body: str,
    answer_recipient: str,
) -> Optional[ReasoningSplit]:
    """Split text, the output after a prompt that ended at message_start.

    Such output is a list of addressed messages separated by message_start, each
    "to=<recipient>" then message_body then the message. The token that ends a
    message decodes to no text. The answer is the last message to
    answer_recipient; the reasoning is the text before that message.

    Returns None when text does not start with a recipient header, as when the
    prompt already named the recipient. Returns an empty answer when no message
    goes to answer_recipient, as when generation stopped while still reasoning.
    """
    header = re.compile(r"\s*to=(\S+?)\s*" + re.escape(message_body))
    messages = text.split(message_start)
    if header.match(messages[0]) is None:
        return None
    answer_index = None
    for index, message in enumerate(messages):
        match = header.match(message)
        if match is not None and match.group(1) == answer_recipient:
            answer_index = index
    if answer_index is None:
        return ReasoningSplit(answer="", reasoning=text, from_tokens=False)
    answer_message = messages[answer_index]
    return ReasoningSplit(
        answer=answer_message[header.match(answer_message).end():],
        reasoning=message_start.join(messages[:answer_index]),
        from_tokens=False,
    )
