"""Which past turns build_chat_messages puts in the prompt."""
from __future__ import annotations


def _turn(turn_id):
    return {"id": turn_id, "user": {"text": f"u{turn_id}"}, "assistant": {"text": f"a{turn_id}"}}


def _history(turn_count, covered_until=0, summary=""):
    return {
        "system_prompt": "sys",
        "summary": {"enabled": bool(summary), "text": summary, "covered_until_turn_id": covered_until},
        "turns": [_turn(i) for i in range(1, turn_count + 1)],
    }


def _messages(module, history, user_text, **kwargs):
    options = {"max_turns": 2, "summarize_old_history": True, "summary_chunk_turns": 2}
    options.update(kwargs)
    return module.build_chat_messages(history=history, user_text=user_text, **options)


def test_next_turn_prompt_starts_with_this_turn_prompt_until_a_summary_is_made(load_nodes_module):
    module = load_nodes_module()

    third = _messages(module, _history(2), "u3")
    fourth = _messages(module, _history(3), "u4")

    # Turn 1 no longer leaves the prompt one turn before a summary covers it,
    # so a KV state saved for turn 3 still matches turn 4.
    assert fourth[: len(third)] == third
    assert [m["content"] for m in fourth[1:]] == ["u1", "a1", "u2", "a2", "u3", "a3", "u4"]


def test_turns_leave_the_prompt_when_the_summary_covers_them(load_nodes_module):
    module = load_nodes_module()

    messages = _messages(module, _history(4, covered_until=2, summary="s"), "u5")

    assert messages[0]["content"] == "sys\n\nConversation summary:\ns"
    assert [m["content"] for m in messages[1:]] == ["u3", "a3", "u4", "a4", "u5"]


def test_without_summarization_only_the_last_max_turns_stay(load_nodes_module):
    module = load_nodes_module()

    messages = _messages(module, _history(3), "u4", summarize_old_history=False)

    assert [m["content"] for m in messages[1:]] == ["u2", "a2", "u3", "a3", "u4"]


def test_retry_with_fewer_turns_still_shrinks_the_prompt(load_nodes_module):
    module = load_nodes_module()

    messages = _messages(module, _history(3), "u4", max_turns=1)

    assert [m["content"] for m in messages[1:]] == ["u2", "a2", "u3", "a3", "u4"]


def test_zero_max_turns_keeps_no_prior_turns_with_summarization(load_nodes_module):
    module = load_nodes_module()

    messages = _messages(module, _history(3), "u4", max_turns=0)

    assert [m["content"] for m in messages[1:]] == ["u4"]
