from __future__ import annotations

from types import SimpleNamespace

from core.kv_state import (
    build_kv_state_signature,
    common_prefix_len,
    prefill_prompt_prefix,
    reusable_prefix_len,
    stable_prefix_len,
    tokenize_completion_prompt,
    try_restore_kv_state,
    try_save_kv_state,
)


class DummyLLM:
    def __init__(self, *, fail_on_load: bool = False, tokens=None, is_hybrid: bool = False) -> None:
        self.fail_on_load = fail_on_load
        self.loaded_payload = None
        self.input_ids = list(tokens or [])
        self.n_tokens = len(self.input_ids)
        self.is_hybrid = is_hybrid
        self.generate_calls = []
        self.generator_closed = False

    def generate(self, tokens):
        self.generate_calls.append(list(tokens))
        try:
            yield 0
        finally:
            self.generator_closed = True

    def load_state(self, payload):
        if self.fail_on_load:
            raise RuntimeError("Failed to set llama state data")
        self.loaded_payload = payload

    def save_state(self):
        return {"blob": "state"}


def test_build_kv_state_signature_is_stable_for_same_inputs() -> None:
    def _ctx_turns(history, max_turns=None):
        return history.get("turns", [])

    history = {"turns": [{"id": 1}], "summary": {"enabled": True, "text": "sum"}}
    sig1 = build_kv_state_signature(
        history=history,
        max_turns=3,
        summarize_old_history=True,
        system_prompt="sys",
        model_path="model.gguf",
        mmproj_path=None,
        n_ctx=4096,
        n_gpu_layers=0,
        get_context_turns=_ctx_turns,
    )
    sig2 = build_kv_state_signature(
        history=history,
        max_turns=3,
        summarize_old_history=True,
        system_prompt="sys",
        model_path="model.gguf",
        mmproj_path=None,
        n_ctx=4096,
        n_gpu_layers=0,
        get_context_turns=_ctx_turns,
    )
    assert sig1 == sig2


def _state(tokens):
    return SimpleNamespace(input_ids=list(tokens), n_tokens=len(tokens))


def _restore(llm, mem, *, prompt_tokens=None, signature="sig", cleared=None):
    try_restore_kv_state(
        session_id="sid",
        signature=signature,
        llm=llm,
        mem_kv_state=mem,
        log_prefix="[test]",
        log_level="minimal",
        model_path="model.gguf",
        n_ctx=1024,
        n_gpu_layers=0,
        clear_kv_state_for_session=lambda sid: (cleared if cleared is not None else []).append(sid),
        is_state_data_mismatch_error=lambda _e: False,
        invalidate_cache=lambda _llm, _remove_disk: None,
        kv_state_debug_info=lambda _state: "dbg",
        include_error_in_invalidate_message=False,
        prompt_tokens=prompt_tokens,
    )


def test_try_restore_kv_state_loads_after_another_session_changed_the_context() -> None:
    # The removed size precheck rejected every state saved before another
    # session ran, because the state size grows with the tokens it holds.
    saved = _state([1, 2, 3, 4])
    mem = {"sid": {"signature": "sig", "state": saved}}
    llm = DummyLLM(tokens=[9, 9])

    _restore(llm, mem)

    assert llm.loaded_payload is saved


def test_try_restore_kv_state_skips_load_when_context_already_holds_saved_tokens() -> None:
    mem = {"sid": {"signature": "sig", "state": _state([1, 2, 3])}}
    llm = DummyLLM(tokens=[1, 2, 3])

    _restore(llm, mem)

    assert llm.loaded_payload is None


def test_try_restore_kv_state_skips_load_when_signature_changed() -> None:
    mem = {"sid": {"signature": "old", "state": _state([1, 2, 3])}}
    llm = DummyLLM(tokens=[9])

    _restore(llm, mem, signature="new")

    assert llm.loaded_payload is None


def test_try_restore_kv_state_with_prompt_loads_saved_prefix_for_hybrid_model() -> None:
    # The hybrid context holds the previous answer, which the next prompt renders
    # differently, so it cannot be rolled back; the saved prefix can be reused.
    saved = _state([1, 2, 3])
    mem = {"sid": {"signature": "ignored", "state": saved}}
    llm = DummyLLM(tokens=[1, 2, 3, 7, 8], is_hybrid=True)

    _restore(llm, mem, prompt_tokens=[1, 2, 3, 4, 5, 6], signature="other")

    assert llm.loaded_payload is saved


def test_try_restore_kv_state_with_prompt_keeps_longer_attention_context() -> None:
    mem = {"sid": {"signature": "sig", "state": _state([1, 2])}}
    llm = DummyLLM(tokens=[1, 2, 3, 7], is_hybrid=False)

    _restore(llm, mem, prompt_tokens=[1, 2, 3, 4, 5])

    assert llm.loaded_payload is None


def test_try_restore_kv_state_with_prompt_skips_state_that_is_not_a_prefix() -> None:
    mem = {"sid": {"signature": "sig", "state": _state([1, 5, 6])}}
    llm = DummyLLM(tokens=[], is_hybrid=True)

    _restore(llm, mem, prompt_tokens=[1, 2, 3, 4])

    assert llm.loaded_payload is None


def test_prefix_lengths() -> None:
    assert common_prefix_len([1, 2, 3], [1, 2, 4]) == 2
    assert reusable_prefix_len([1, 2, 9], [1, 2, 3], is_hybrid=False) == 2
    assert reusable_prefix_len([1, 2, 9], [1, 2, 3], is_hybrid=True) == 0
    assert reusable_prefix_len([1, 2], [1, 2, 3], is_hybrid=True) == 2
    assert stable_prefix_len([1, 2, 3, 4], [1, 2, 5, 6, 7]) == 2
    # At least one prompt token is left for generation to evaluate.
    assert stable_prefix_len([1, 2, 3], [1, 2, 3, 4]) == 2
    assert stable_prefix_len([], [1]) == 0


def test_tokenize_completion_prompt_matches_create_completion_tokenization() -> None:
    calls = []

    class TokenizingLLM:
        def tokenize(self, text, add_bos, special):
            calls.append((text, add_bos, special))
            return [1, 2]

    assert tokenize_completion_prompt(TokenizingLLM(), "hi") == [1, 2]
    assert calls == [(b"hi", True, True)]


def test_prefill_prompt_prefix_evaluates_prefix_and_closes_generator() -> None:
    llm = DummyLLM(tokens=[1])

    prefill_prompt_prefix(llm, [1, 2, 3, 4], 3)

    assert llm.generate_calls == [[1, 2, 3]]
    assert llm.generator_closed is True


def test_prefill_prompt_prefix_skips_when_context_ends_at_prefix() -> None:
    llm = DummyLLM(tokens=[1, 2, 3])

    prefill_prompt_prefix(llm, [1, 2, 3, 4], 3)

    assert llm.generate_calls == []


def test_try_restore_kv_state_invalidates_on_load_mismatch_error() -> None:
    mem = {"sid": {"signature": "sig", "state": {"blob": "saved"}}}
    llm = DummyLLM(fail_on_load=True)
    cleared = []
    invalidated = []

    try_restore_kv_state(
        session_id="sid",
        signature="sig",
        llm=llm,
        mem_kv_state=mem,
        log_prefix="[test]",
        log_level="minimal",
        model_path="model.gguf",
        n_ctx=1024,
        n_gpu_layers=0,
        clear_kv_state_for_session=lambda sid: cleared.append(sid),
        is_state_data_mismatch_error=lambda e: "llama state" in str(e),
        invalidate_cache=lambda _llm, remove_disk_data: invalidated.append(remove_disk_data),
        kv_state_debug_info=lambda _state: "dbg",
        include_error_in_invalidate_message=False,
    )

    assert cleared == ["sid"]
    assert invalidated == [True]


def test_try_save_kv_state_persists_signature_and_state() -> None:
    mem = {}
    llm = DummyLLM()

    try_save_kv_state(
        session_id="sid",
        signature="sig2",
        llm=llm,
        mem_kv_state=mem,
        log_prefix="[test]",
        log_level="minimal",
        kv_state_debug_info=lambda _state: "dbg",
        log_saved_when_not_minimal=False,
        log_unsupported_when_not_minimal=False,
    )

    assert mem["sid"]["signature"] == "sig2"
    assert mem["sid"]["state"] == {"blob": "state"}
