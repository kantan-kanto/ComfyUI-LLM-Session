"""Request, dependency and LLM stubs shared by KvStateService tests."""
from __future__ import annotations

from types import SimpleNamespace


class DummyManager:
    def __init__(self, *, fail_invalidate: bool = False) -> None:
        self.fail_invalidate = fail_invalidate
        self.invalidate_calls = []

    def invalidate_cache(self, llm, *, remove_disk_data: bool):
        self.invalidate_calls.append((llm, remove_disk_data))
        if self.fail_invalidate:
            raise OSError("cannot invalidate")


def kv_request(**overrides):
    values = {
        "runtime_cache": "KV_cache",
        "media": None,
        "max_turns": 4,
        "summarize_old_history": True,
        "summary_chunk_turns": 3,
        "system_prompt": "sys",
        "n_ctx": 4096,
        "n_gpu_layers": 12,
        "tensor_split": "1,1",
        "session_id": "sid",
        "log_prefix": "[Test]",
        "log_level": "timing",
        "include_error_in_invalidate_message": True,
        "kv_log_saved_when_not_minimal": True,
        "kv_log_unsupported_when_not_minimal": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def kv_deps(*, restore_calls=None, save_calls=None):
    restore_calls = restore_calls if restore_calls is not None else []
    save_calls = save_calls if save_calls is not None else []

    def _build_kv_state_signature(**kwargs):
        return "sig:" + kwargs["model_path"]

    return {
        "build_kv_state_signature": _build_kv_state_signature,
        "try_restore_kv_state": lambda **kwargs: restore_calls.append(kwargs),
        "try_save_kv_state": lambda **kwargs: save_calls.append(kwargs),
        "is_state_data_mismatch_error": lambda err: "state" in str(err),
        "kv_state_debug_info": lambda _state: "debug",
        "get_context_turns": lambda history, max_turns=None: history.get("turns", []),
        "mem_kv_state": {},
        "cache_debug_label": lambda _mgr: "cache-label",
    }


class PromptLLM:
    def generate(self, tokens):
        yield 0

    def tokenize(self, text, add_bos, special):
        return list(text)


def kv_prefix_deps(*, restore_calls, save_calls, prefill_calls):
    deps = kv_deps(restore_calls=restore_calls, save_calls=save_calls)

    def _build_text_chat_request(**kwargs):
        # One byte per message, plus "G" for the generation prompt.
        return {"prompt": "".join(m["content"] for m in kwargs["messages"]) + "G"}

    deps.update(
        {
            "build_text_chat_request": _build_text_chat_request,
            "tokenize_completion_prompt": lambda _llm, prompt: [ord(c) for c in prompt],
            "stable_prefix_len": lambda prompt, continuation: next(
                (i for i, (a, b) in enumerate(zip(prompt, continuation)) if a != b),
                min(len(prompt), len(continuation)),
            ),
            "prefill_prompt_prefix": lambda llm, tokens, n: prefill_calls.append((list(tokens), n)),
        }
    )
    return deps
