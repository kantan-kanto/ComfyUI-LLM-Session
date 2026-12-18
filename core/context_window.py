# Number of past turns a prompt holds, shared by prompt building and the KV signature.
from __future__ import annotations

from typing import Optional


def context_turns_limit(
    max_turns: Optional[int],
    *,
    summarize_old_history: bool,
    summary_chunk_turns: Optional[int],
) -> Optional[int]:
    """Return how many of the newest unsummarized turns the prompt holds.

    Without summarization the prompt holds the last `max_turns` turns, so the
    oldest one leaves it every turn. With summarization, turns stay until a
    summary covers them, `summary_chunk_turns` at a time: the prompt then holds
    up to `max_turns + summary_chunk_turns - 1` turns, and its beginning changes
    only when a summary is made, so a saved KV state keeps matching the next
    turn's prompt. None means no limit; 0 or less means no past turns.
    """
    if max_turns is None:
        return None
    limit = int(max_turns)
    if limit <= 0 or not summarize_old_history or summary_chunk_turns is None:
        return limit
    return limit + max(1, int(summary_chunk_turns)) - 1
