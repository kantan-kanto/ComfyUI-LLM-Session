"""What execute_turn passes to the KV state service before and after generation."""
from __future__ import annotations

import pytest

from core.turn_types import GenerationRunResult
from services.turn_execution_service import TurnExecutionService
from turn_execution_helpers import DummyManager, _base_deps, _make_request

_MESSAGES = [{"role": "user", "content": "hello"}]
_TEXT_CHAT_REQUEST = {"prompt": "<prompt>", "stop": ["<end>"]}


class RecordingKvStateService:
    def __init__(self, prefix_state_saved=None):
        if prefix_state_saved is not None:
            self.prefix_state_saved = prefix_state_saved
        self.restore_calls = []
        self.save_calls = []

    def restore_state(self, **kwargs):
        self.restore_calls.append(kwargs)
        return (lambda _err: False), (lambda _state: "dbg"), (lambda _history, max_turns=None: [])

    def save_state(self, **kwargs):
        self.save_calls.append(kwargs)

    def on_state_cache_mismatch(self, **_kwargs):
        raise AssertionError("no cache mismatch is expected")


def _execute(kv_state_service, *, text_chat_request=None):
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    deps, _writes = _base_deps(
        history,
        run_generation_result=GenerationRunResult(
            assistant_text="assistant reply",
            gen_tokens=64,
            turns_limit=12,
            last_err=None,
            succeeded=True,
            non_ctx_error=False,
        ),
    )
    deps["build_chat_messages"] = lambda **_kwargs: list(_MESSAGES)
    deps["build_text_chat_request"] = lambda **_kwargs: text_chat_request

    result = TurnExecutionService(kv_state_service=kv_state_service).execute_turn(
        _make_request(deps, DummyManager())
    )
    assert result.generation_succeeded is True


@pytest.mark.parametrize(
    "text_chat_request",
    [_TEXT_CHAT_REQUEST, None],
    ids=["built_prompt", "chat_messages_only"],
)
def test_kv_restore_receives_the_prompt_built_for_generation(text_chat_request) -> None:
    kv_state_service = RecordingKvStateService()

    _execute(kv_state_service, text_chat_request=text_chat_request)

    call = kv_state_service.restore_calls[0]
    assert call["messages"] == _MESSAGES
    assert call["text_chat_request"] == text_chat_request


@pytest.mark.parametrize(
    ("prefix_state_saved", "expected"),
    [(True, True), (False, False), (None, False)],
    ids=["saved", "not_saved", "service_without_flag"],
)
def test_kv_save_after_generation_learns_whether_the_prefix_was_saved(prefix_state_saved, expected) -> None:
    kv_state_service = RecordingKvStateService(prefix_state_saved=prefix_state_saved)

    _execute(kv_state_service, text_chat_request=_TEXT_CHAT_REQUEST)

    assert len(kv_state_service.save_calls) == 1
    assert kv_state_service.save_calls[0]["prefix_state_saved"] is expected
