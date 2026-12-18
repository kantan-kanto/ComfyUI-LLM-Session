"""What KvStateService passes to the core KV-state functions and prompt helpers."""
from __future__ import annotations

import pytest

from kv_state_service_helpers import DummyManager, PromptLLM, kv_deps, kv_prefix_deps, kv_request
from services.kv_state_service import KvStateService

_HISTORY = {"turns": [{"id": 1}]}
_MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


def _restore(service, deps, *, llm=None, request=None, **kwargs):
    return service.restore_state(
        request=request or kv_request(),
        deps=deps,
        mgr=DummyManager(),
        llm=llm if llm is not None else PromptLLM(),
        history=_HISTORY,
        model_path="model.gguf",
        mmproj_path="mmproj.gguf",
        clear_kv_state_for_session=lambda _sid: None,
        **kwargs,
    )


def _save(service, deps, *, llm, **kwargs):
    service.save_state(
        request=kv_request(),
        deps=deps,
        llm=llm,
        history=_HISTORY,
        model_path="model.gguf",
        mmproj_path="mmproj.gguf",
        kv_state_debug_info=deps["kv_state_debug_info"],
        get_context_turns=deps["get_context_turns"],
        **kwargs,
    )


def _recording_signature_deps():
    deps = kv_deps()
    signature_calls = []

    def build_kv_state_signature(**kwargs):
        signature_calls.append(kwargs)
        return "sig"

    deps["build_kv_state_signature"] = build_kv_state_signature
    return deps, signature_calls


@pytest.mark.parametrize(
    ("request_system_prompt", "effective_system_prompt", "expected_system_prompt"),
    [("sys", None, "sys"), ("sys", "effective", "effective"), (None, None, ""), ("sys", "", "")],
    ids=["request_prompt", "effective_prompt", "no_prompt", "empty_effective_prompt"],
)
def test_signature_is_built_from_request_settings(
    request_system_prompt, effective_system_prompt, expected_system_prompt
) -> None:
    deps, signature_calls = _recording_signature_deps()
    service = KvStateService()
    request = kv_request(system_prompt=request_system_prompt)

    kwargs = {} if effective_system_prompt is None else {"effective_system_prompt": effective_system_prompt}
    _restore(service, deps, request=request, **kwargs)

    assert signature_calls == [
        {
            "history": _HISTORY,
            "max_turns": 4,
            "summarize_old_history": True,
            "system_prompt": expected_system_prompt,
            "model_path": "model.gguf",
            "mmproj_path": "mmproj.gguf",
            "n_ctx": 4096,
            "n_gpu_layers": 12,
            "tensor_split": "1,1",
            "get_context_turns": deps["get_context_turns"],
            "summary_chunk_turns": 3,
        }
    ]


def test_signature_after_generation_uses_the_same_settings() -> None:
    deps, signature_calls = _recording_signature_deps()
    service = KvStateService()

    _restore(service, deps)
    _save(service, deps, llm=PromptLLM())

    assert len(signature_calls) == 2
    assert signature_calls[1] == signature_calls[0]


def test_try_restore_receives_session_model_and_logging_settings() -> None:
    restore_calls = []
    deps = kv_deps(restore_calls=restore_calls)
    llm = PromptLLM()

    _restore(KvStateService(), deps, llm=llm)

    call = dict(restore_calls[0])
    invalidate_cache = call.pop("invalidate_cache")
    assert callable(invalidate_cache)
    clear = call.pop("clear_kv_state_for_session")
    assert callable(clear)
    assert call == {
        "session_id": "sid",
        "signature": "sig:model.gguf",
        "llm": llm,
        "mem_kv_state": deps["mem_kv_state"],
        "log_prefix": "[Test]",
        "log_level": "timing",
        "model_path": "model.gguf",
        "n_ctx": 4096,
        "n_gpu_layers": 12,
        "is_state_data_mismatch_error": deps["is_state_data_mismatch_error"],
        "kv_state_debug_info": deps["kv_state_debug_info"],
        "include_error_in_invalidate_message": True,
        "prompt_tokens": None,
    }


def _expected_save_call(deps, llm):
    return {
        "session_id": "sid",
        "signature": "sig:model.gguf",
        "llm": llm,
        "mem_kv_state": deps["mem_kv_state"],
        "log_prefix": "[Test]",
        "log_level": "timing",
        "kv_state_debug_info": deps["kv_state_debug_info"],
        "log_saved_when_not_minimal": True,
        "log_unsupported_when_not_minimal": False,
    }


def test_prefix_save_before_generation_receives_session_settings() -> None:
    save_calls = []
    deps = kv_prefix_deps(restore_calls=[], save_calls=save_calls, prefill_calls=[])
    llm = PromptLLM()

    _restore(
        KvStateService(),
        deps,
        llm=llm,
        request=kv_request(text_chat_builder_overrides=None),
        messages=_MESSAGES,
        text_chat_request={"prompt": "SUG"},
    )

    assert save_calls == [_expected_save_call(deps, llm)]


def test_save_after_generation_receives_session_settings() -> None:
    save_calls = []
    deps = kv_deps(save_calls=save_calls)
    llm = PromptLLM()

    _save(KvStateService(), deps, llm=llm)

    assert save_calls == [_expected_save_call(deps, llm)]


def test_continuation_probe_uses_the_prompt_settings_and_adds_assistant_then_user() -> None:
    deps = kv_prefix_deps(restore_calls=[], save_calls=[], prefill_calls=[])
    builder_calls = []
    build = deps["build_text_chat_request"]

    def build_text_chat_request(**kwargs):
        builder_calls.append(kwargs)
        return build(**kwargs)

    deps["build_text_chat_request"] = build_text_chat_request
    overrides = {"qwen3.5": {"enable_thinking": False}}

    _restore(
        KvStateService(),
        deps,
        request=kv_request(text_chat_builder_overrides=overrides),
        messages=_MESSAGES,
        text_chat_request={"prompt": "SUG"},
    )

    assert len(builder_calls) == 1
    call = builder_calls[0]
    assert call["model_path"] == "model.gguf"
    assert call["mmproj_path"] == "mmproj.gguf"
    assert call["text_chat_builder_overrides"] is overrides
    assert call["messages"][: len(_MESSAGES)] == _MESSAGES
    assert [m["role"] for m in call["messages"][len(_MESSAGES):]] == ["assistant", "user"]


def test_prompt_tokenizer_and_prefill_receive_the_session_llm() -> None:
    deps = kv_prefix_deps(restore_calls=[], save_calls=[], prefill_calls=[])
    seen = []
    tokenize = deps["tokenize_completion_prompt"]

    def tokenize_completion_prompt(llm, prompt):
        seen.append(("tokenize", llm))
        return tokenize(llm, prompt)

    deps["tokenize_completion_prompt"] = tokenize_completion_prompt
    deps["prefill_prompt_prefix"] = lambda llm, _tokens, _n: seen.append(("prefill", llm))
    llm = PromptLLM()

    _restore(
        KvStateService(),
        deps,
        llm=llm,
        request=kv_request(text_chat_builder_overrides=None),
        messages=_MESSAGES,
        text_chat_request={"prompt": "SUG"},
    )

    assert seen == [("tokenize", llm), ("tokenize", llm), ("prefill", llm)]


def test_restore_state_skips_prefix_save_when_prompts_share_no_prefix() -> None:
    save_calls, prefill_calls = [], []
    deps = kv_prefix_deps(restore_calls=[], save_calls=save_calls, prefill_calls=prefill_calls)
    deps["stable_prefix_len"] = lambda _prompt, _continuation: 0
    service = KvStateService()

    _restore(
        service,
        deps,
        request=kv_request(text_chat_builder_overrides=None),
        messages=_MESSAGES,
        text_chat_request={"prompt": "SUG"},
    )

    assert prefill_calls == []
    assert save_calls == []
    assert service.prefix_state_saved is False


def test_restore_state_saves_a_one_token_shared_prefix() -> None:
    save_calls, prefill_calls = [], []
    deps = kv_prefix_deps(restore_calls=[], save_calls=save_calls, prefill_calls=prefill_calls)
    deps["stable_prefix_len"] = lambda _prompt, _continuation: 1
    service = KvStateService()

    _restore(
        service,
        deps,
        request=kv_request(text_chat_builder_overrides=None),
        messages=_MESSAGES,
        text_chat_request={"prompt": "SUG"},
    )

    assert [n for _tokens, n in prefill_calls] == [1]
    assert len(save_calls) == 1
    assert service.prefix_state_saved is True


class GenerateOnlyLLM:
    def generate(self, tokens):
        yield 0


@pytest.mark.parametrize(
    ("llm", "messages"),
    [(GenerateOnlyLLM(), _MESSAGES), (PromptLLM(), [])],
    ids=["no_tokenizer", "no_messages"],
)
def test_restore_state_saves_after_generation_when_prompt_prefix_cannot_be_found(llm, messages) -> None:
    restore_calls, prefill_calls = [], []
    deps = kv_prefix_deps(restore_calls=restore_calls, save_calls=[], prefill_calls=prefill_calls)
    service = KvStateService()

    _restore(
        service,
        deps,
        llm=llm,
        request=kv_request(text_chat_builder_overrides=None),
        messages=messages,
        text_chat_request={"prompt": "SUG"},
    )

    assert restore_calls[0]["prompt_tokens"] is None
    assert prefill_calls == []
    assert service.prefix_state_saved is False
