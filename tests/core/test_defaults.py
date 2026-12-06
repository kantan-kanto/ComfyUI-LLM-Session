"""Pin the literal values in core.defaults.

Saved ComfyUI workflows store choice labels and rely on input defaults, so a
change here must be deliberate. The expected values are written out instead of
read back from core.defaults, which would let a changed label pass.
"""
from __future__ import annotations

from core.defaults import (
    DEFAULT_SYSTEM_PROMPT,
    FULL_UI_DEFAULTS,
    LOG_LEVEL_OPTIONS,
    PERSISTENT_CACHE_OPTIONS,
    RUNTIME_CACHE_OPTIONS,
    SIMPLE_DEFAULTS,
    SIMPLE_WRAPPER_DEFAULTS,
    SUMMARY_HELPER_DEFAULTS,
)

_EXPECTED_SYSTEM_PROMPT = "You are a helpful assistant."

_EXPECTED_FULL_SESSION_CHAT_DEFAULTS = {
    "system_prompt": _EXPECTED_SYSTEM_PROMPT,
    "max_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9,
    "n_gpu_layers": 0,
    "n_ctx": 4096,
    "max_turns": 12,
    "summarize_old_history": True,
    "summary_chunk_turns": 3,
    "max_tokens_summary": 128,
    "summary_max_chars": 1500,
    "dynamic_max_tokens": True,
    "min_generation_tokens": 96,
    "safety_margin_tokens": 64,
    "persistent_cache": "off",
    "runtime_cache": "LlamaTrieCache",
    "repeat_penalty": 1.12,
    "repeat_last_n": 256,
    "rewrite_continue": True,
    "log_level": "timing",
    "suppress_backend_logs": True,
    "reset_session": False,
    "stream_to_console": False,
    "enable_thinking": False,
}


def test_choice_labels_match_saved_workflow_values() -> None:
    assert LOG_LEVEL_OPTIONS == ("minimal", "timing", "debug")
    assert PERSISTENT_CACHE_OPTIONS == ("LlamaDiskCache", "off")
    assert RUNTIME_CACHE_OPTIONS == ("KV_cache", "LlamaRAMCache", "LlamaTrieCache", "off")


def test_default_system_prompt_value() -> None:
    assert DEFAULT_SYSTEM_PROMPT == _EXPECTED_SYSTEM_PROMPT


def test_simple_defaults_values() -> None:
    assert SIMPLE_DEFAULTS == {
        "schema_version": 1,
        "system_prompt": _EXPECTED_SYSTEM_PROMPT,
        "max_tokens": 512,
        "temperature": 0.7,
        "top_p": 0.9,
        "n_gpu_layers": 0,
        "tensor_split": None,
        "n_ctx": 4096,
        "max_turns": 6,
        "summarize_old_history": True,
        "summary_chunk_turns": 6,
        "max_tokens_summary": 128,
        "summary_max_chars": 1500,
        "dynamic_max_tokens": True,
        "min_generation_tokens": 96,
        "safety_margin_tokens": 64,
        "persistent_cache": "off",
        "runtime_cache": "LlamaTrieCache",
        "log_level": "timing",
        "suppress_backend_logs": True,
        "repeat_penalty": 1.12,
        "repeat_last_n": 256,
        "rewrite_continue": True,
        "reset_session": False,
        "stream_to_console": False,
        "system_prompt_A": "",
        "system_prompt_B": "",
    }


def test_full_ui_defaults_values() -> None:
    assert FULL_UI_DEFAULTS == {
        "session_chat": _EXPECTED_FULL_SESSION_CHAT_DEFAULTS,
        "dialogue_cycle": {
            **_EXPECTED_FULL_SESSION_CHAT_DEFAULTS,
            "cycles": 1,
            "system_prompt_A": "",
            "system_prompt_B": "",
        },
    }


def test_summary_helper_defaults_values() -> None:
    assert SUMMARY_HELPER_DEFAULTS == {
        "temperature": 0.2,
        "suppress_logs": False,
        "min_summary_max_chars": 200,
    }


def test_simple_wrapper_defaults_values() -> None:
    assert SIMPLE_WRAPPER_DEFAULTS == {
        "config_path": "",
        "stream_to_console": True,
        "force_text_only": False,
        "reset_session": False,
    }
