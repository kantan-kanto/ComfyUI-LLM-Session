"""Request, generation result and dependency stubs shared by HistoryPersistenceService tests."""
from __future__ import annotations

from types import SimpleNamespace


class FakeImageBatch:
    shape = (2, 4, 4, 3)


def history_request(**overrides):
    values = {
        "max_tokens": 128,
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "repeat_last_n": 64,
        "dynamic_max_tokens": True,
        "include_media_and_stream_in_turn_params": True,
        "media": None,
        "stream_to_console": False,
        "advanced_generation_kwargs": {},
        "advanced_summary_generation_kwargs": {},
        "advanced_backend_kwargs": {},
        "user_text": "hello",
        "persistent_cache": "off",
        "runtime_cache": "off",
        "max_turns": 12,
        "summarize_old_history": False,
        "summary_chunk_turns": 3,
        "max_tokens_summary": 256,
        "summary_max_chars": 1200,
        "system_prompt": "sys",
        "log_level": "timing",
        "text_chat_builder_overrides": {},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def generation_result(**overrides):
    values = {"gen_tokens": 11, "turns_limit": 4}
    values.update(overrides)
    return SimpleNamespace(**values)


def history_deps(*, writes=None, summarize_calls=None):
    writes = writes if writes is not None else []
    summarize_calls = summarize_calls if summarize_calls is not None else []

    def _maybe_summarize_history(**kwargs):
        summarize_calls.append(kwargs)
        history = dict(kwargs["history"])
        history["summary"] = {"enabled": True, "text": "summary"}
        return history

    return {
        "next_turn_id": lambda history: len(history.get("turns", [])) + 1,
        "now_iso": lambda: "2026-07-05T12:00:00+09:00",
        "maybe_summarize_history": _maybe_summarize_history,
        "atomic_write_json": lambda path, history: writes.append((path, history)),
    }
