"""The retry flow of run_generation_with_adaptive_retry."""
from __future__ import annotations

from generation_runner_helpers import chat_response, run_generation


class StateMismatch(Exception):
    pass


class ContextFull(Exception):
    pass


def _scripted_chat_completion(outcomes, sent):
    """Raise or return each outcome in turn and record the kwargs of every call."""
    remaining = list(outcomes)

    def create_chat_completion_robust(_llm, messages, **kwargs):
        sent.append({"messages": messages, **kwargs})
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return create_chat_completion_robust


def test_state_mismatch_recovers_cache_once_then_retries() -> None:
    error = StateMismatch("state")
    sent = []
    recovered = []

    result = run_generation(
        create_chat_completion_robust=_scripted_chat_completion([error, chat_response("ok")], sent),
        is_state_data_mismatch_error=lambda e: isinstance(e, StateMismatch),
        on_state_cache_mismatch=recovered.append,
    )

    assert result.succeeded is True
    assert result.assistant_text == "ok"
    assert result.last_err is error
    assert result.turns_limit == 5
    assert recovered == [error]
    assert len(sent) == 2


def test_state_mismatch_recovery_counts_toward_max_attempts() -> None:
    sent = []

    result = run_generation(
        max_attempts=1,
        create_chat_completion_robust=_scripted_chat_completion([StateMismatch("state"), chat_response("ok")], sent),
        is_state_data_mismatch_error=lambda e: isinstance(e, StateMismatch),
    )

    assert result.succeeded is False
    assert result.non_ctx_error is False
    assert len(sent) == 1


def test_second_state_mismatch_is_not_retried() -> None:
    sent = []
    recovered = []

    result = run_generation(
        create_chat_completion_robust=_scripted_chat_completion(
            [StateMismatch("first"), StateMismatch("second"), chat_response("unused")], sent
        ),
        is_state_data_mismatch_error=lambda e: isinstance(e, StateMismatch),
        on_state_cache_mismatch=recovered.append,
    )

    assert result.succeeded is False
    assert result.non_ctx_error is True
    assert result.assistant_text == ""
    assert result.turns_limit == 5
    assert result.completion_tokens is None
    assert result.completion_tokens_estimated is False
    assert len(recovered) == 1
    assert len(sent) == 2


def test_context_errors_shrink_max_tokens_then_turns_then_compact_summary() -> None:
    error = ContextFull("ctx")
    sent = []
    rebuilt_for = []
    compacted = []

    result = run_generation(
        max_tokens=100,
        dynamic_max_tokens=True,
        safety_margin_tokens=0,
        min_generation_tokens=32,
        initial_turns_limit=2,
        max_attempts=6,
        create_chat_completion_robust=_scripted_chat_completion([error] * 6, sent),
        is_ctx_error=lambda e: isinstance(e, ContextFull),
        rebuild_messages_for_turns_limit=lambda turns: (rebuilt_for.append(turns) or [{"turns": turns}], None),
        on_compact_summary=lambda: compacted.append(True),
    )

    assert [call["max_tokens"] for call in sent] == [100, 50, 32, 32, 32, 32]
    assert rebuilt_for == [2, 2, 1, 0, 0, 0]
    assert len(compacted) == 2
    assert result.succeeded is False
    assert result.non_ctx_error is False
    assert result.gen_tokens == 32
    assert result.turns_limit == 0
    assert result.last_err is error
    assert result.assistant_text == ""
    assert result.completion_tokens_estimated is False


def test_context_error_never_raises_max_tokens_below_minimum() -> None:
    sent = []
    rebuilt_for = []

    run_generation(
        max_tokens=20,
        dynamic_max_tokens=True,
        safety_margin_tokens=0,
        min_generation_tokens=32,
        initial_turns_limit=3,
        max_attempts=2,
        create_chat_completion_robust=_scripted_chat_completion([ContextFull("ctx")] * 2, sent),
        is_ctx_error=lambda e: isinstance(e, ContextFull),
        rebuild_messages_for_turns_limit=lambda turns: (rebuilt_for.append(turns) or [], None),
    )

    assert [call["max_tokens"] for call in sent] == [20, 20]
    assert rebuilt_for == [2, 1]


def test_context_error_retry_uses_rebuilt_messages() -> None:
    sent = []
    short_messages = [{"role": "user", "content": "short"}]

    result = run_generation(
        dynamic_max_tokens=True,
        create_chat_completion_robust=_scripted_chat_completion([ContextFull("ctx"), chat_response("ok")], sent),
        is_ctx_error=lambda e: isinstance(e, ContextFull),
        rebuild_messages_for_turns_limit=lambda _turns: (short_messages, None),
    )

    assert result.assistant_text == "ok"
    assert sent[1]["messages"] is short_messages


def test_context_error_retry_uses_rebuilt_text_chat_request() -> None:
    class CompletionLLM:
        def __init__(self):
            self.prompts = []

        def create_completion(self, **kwargs):
            self.prompts.append(kwargs["prompt"])
            if len(self.prompts) == 1:
                raise ContextFull("ctx")
            return {"choices": [{"text": "ok"}], "usage": {"completion_tokens": 1}}

    llm = CompletionLLM()

    result = run_generation(
        llm=llm,
        text_chat_request={"prompt": "long", "stop": []},
        dynamic_max_tokens=True,
        is_ctx_error=lambda e: isinstance(e, ContextFull),
        rebuild_messages_for_turns_limit=lambda _turns: ([], {"prompt": "short", "stop": []}),
    )

    assert result.assistant_text == "ok"
    assert llm.prompts == ["long", "short"]


def test_context_error_without_dynamic_max_tokens_fails_without_retry() -> None:
    sent = []
    rebuilt_for = []

    result = run_generation(
        dynamic_max_tokens=False,
        create_chat_completion_robust=_scripted_chat_completion([ContextFull("ctx"), chat_response("unused")], sent),
        is_ctx_error=lambda e: isinstance(e, ContextFull),
        rebuild_messages_for_turns_limit=lambda turns: (rebuilt_for.append(turns) or [], None),
    )

    assert result.succeeded is False
    assert result.non_ctx_error is True
    assert len(sent) == 1
    assert rebuilt_for == []


def test_generation_stops_after_max_attempts() -> None:
    sent = []

    run_generation(
        dynamic_max_tokens=True,
        max_attempts=2,
        create_chat_completion_robust=_scripted_chat_completion([ContextFull("ctx")] * 3, sent),
        is_ctx_error=lambda e: isinstance(e, ContextFull),
    )

    assert len(sent) == 2
