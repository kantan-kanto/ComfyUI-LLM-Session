"""Shared call setup for run_generation_with_adaptive_retry tests."""
from __future__ import annotations

import contextlib
from typing import Any, Dict, List

from core.generation_runner import run_generation_with_adaptive_retry
from core.turn_types import GenerationRunResult

USER_MESSAGES: List[Dict[str, Any]] = [{"role": "user", "content": "hello"}]


def chat_response(content: str, completion_tokens: int = 3) -> Dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"completion_tokens": completion_tokens},
    }


def run_generation(**overrides: Any) -> GenerationRunResult:
    """Call run_generation_with_adaptive_retry with boring defaults and the given overrides."""
    kwargs: Dict[str, Any] = {
        "llm": object(),
        "messages": USER_MESSAGES,
        "text_chat_request": None,
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.0,
        "repeat_last_n": 0,
        "dynamic_max_tokens": False,
        "min_generation_tokens": 32,
        "safety_margin_tokens": 8,
        "initial_turns_limit": 5,
        "stream_to_console": False,
        "max_attempts": 3,
        "is_ctx_error": lambda _e: False,
        "is_state_data_mismatch_error": lambda _e: False,
        "on_state_cache_mismatch": lambda _e: None,
        "on_compact_summary": lambda: None,
        "rebuild_messages_for_turns_limit": lambda _turns: (USER_MESSAGES, None),
        "attempt_logger": None,
        "debug_traceback": False,
        "traceback_print_exc": lambda: None,
        "suppress_backend_logs_ctx_factory": contextlib.nullcontext,
        "iter_chat_completion_robust": lambda *_a, **_k: iter(()),
        "create_chat_completion_robust": lambda *_a, **_k: chat_response("ok"),
        "extract_stream_content": lambda _chunk: "",
        "retry_kwargs_with_repeat_last_n_fallback": lambda kwargs, _n: dict(kwargs),
    }
    kwargs.update(overrides)
    return run_generation_with_adaptive_retry(**kwargs)
