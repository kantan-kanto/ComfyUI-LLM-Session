# KV state signature/restore/save helpers shared by chat and cycle flows.
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Dict, Optional, Sequence

from .context_window import context_turns_limit
from .logging_utils import (
    LOG_LEVEL_DEBUG,
    LOG_LEVEL_MINIMAL,
    LOG_LEVEL_TIMING,
    get_module_logger,
    log_error_safely,
    set_module_log_level,
)


def build_kv_state_signature(
    *,
    history: Dict[str, Any],
    max_turns: Optional[int],
    summarize_old_history: bool,
    system_prompt: str,
    model_path: str,
    mmproj_path: Optional[str],
    n_ctx: int,
    n_gpu_layers: int,
    tensor_split: Optional[list[float]] = None,
    get_context_turns: Callable[..., Any],
    summary_chunk_turns: Optional[int] = None,
) -> str:
    turns_ctx = get_context_turns(
        history,
        max_turns=context_turns_limit(
            max_turns,
            summarize_old_history=bool(summarize_old_history),
            summary_chunk_turns=summary_chunk_turns,
        ),
    )
    summary_txt = ""
    if bool(summarize_old_history) and history.get("summary", {}).get("enabled", False):
        summary_txt = history.get("summary", {}).get("text", "") or ""
    effective_system = (system_prompt or history.get("system_prompt", "") or "").strip()
    kv_prefix_material = json.dumps(
        {
            "model_path": os.path.abspath(model_path) if model_path else "",
            "mmproj_path": os.path.abspath(mmproj_path) if mmproj_path else "",
            "n_ctx": int(n_ctx) if n_ctx is not None else None,
            "n_gpu_layers": int(n_gpu_layers) if n_gpu_layers is not None else None,
            "tensor_split": [float(x) for x in tensor_split] if tensor_split is not None else None,
            "system": effective_system,
            "summary": summary_txt,
            "turns": turns_ctx,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(kv_prefix_material.encode("utf-8")).hexdigest()


def _token_list(ids: Any, n_tokens: Any) -> Optional[list[int]]:
    try:
        count = int(n_tokens)
        return [int(token) for token in list(ids[:count])]
    except Exception:
        # Token ids are only an optimization hint; callers treat None as unknown.
        return None


def state_token_ids(state: Any) -> Optional[list[int]]:
    """Return the prompt tokens a saved llama state holds, or None when unknown."""
    return _token_list(getattr(state, "input_ids", None), getattr(state, "n_tokens", None))


def context_token_ids(llm: Any) -> Optional[list[int]]:
    """Return the tokens currently held in the model context, or None when unknown."""
    return _token_list(getattr(llm, "input_ids", None), getattr(llm, "n_tokens", None))


def common_prefix_len(first: Sequence[int], second: Sequence[int]) -> int:
    count = 0
    for left, right in zip(first, second):
        if left != right:
            break
        count += 1
    return count


def reusable_prefix_len(cached: Sequence[int], prompt: Sequence[int], *, is_hybrid: bool) -> int:
    """Number of prompt tokens a context holding `cached` can skip evaluating.

    Attention-only contexts can be truncated to the common prefix. Hybrid and
    recurrent contexts cannot be rolled back without a checkpoint, so they reuse
    nothing unless the whole cached sequence is a prefix of the prompt.
    """
    common = common_prefix_len(cached, prompt)
    if is_hybrid and common < len(cached):
        return 0
    return common


def stable_prefix_len(prompt_tokens: Sequence[int], continuation_tokens: Sequence[int]) -> int:
    """Length of the prompt prefix that the next turn's prompt will also start with.

    `continuation_tokens` is the same conversation with one more assistant and
    user message. The generation prompt that follows the prefix differs from how
    the template renders a finished assistant message, so it is excluded. At
    least one prompt token is always left for generation to evaluate.
    """
    if not prompt_tokens:
        return 0
    return min(common_prefix_len(prompt_tokens, continuation_tokens), len(prompt_tokens) - 1)


def tokenize_completion_prompt(llm: Any, prompt: str) -> list[int]:
    """Tokenize a prompt string the way llama-cpp-python create_completion does."""
    return [int(token) for token in llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=True)]


def prefill_prompt_prefix(llm: Any, prompt_tokens: Sequence[int], prefix_len: int) -> None:
    """Evaluate `prompt_tokens[:prefix_len]` so the context ends exactly there.

    Llama.generate reuses the matching part of the current context, evaluates the
    rest and samples one token without evaluating it. Closing the generator at
    that point leaves the context holding exactly the prefix.
    """
    prefix = [int(token) for token in prompt_tokens[:prefix_len]]
    if not prefix:
        return
    current = context_token_ids(llm)
    if current is not None and current == prefix:
        return
    generator = llm.generate(prefix)
    try:
        next(generator, None)
    finally:
        generator.close()


def try_restore_kv_state(
    *,
    session_id: str,
    signature: str,
    llm: Any,
    mem_kv_state: Dict[str, Any],
    log_prefix: str,
    log_level: str,
    model_path: str,
    n_ctx: int,
    n_gpu_layers: int,
    clear_kv_state_for_session: Callable[[str], None],
    is_state_data_mismatch_error: Callable[[Exception], bool],
    invalidate_cache: Callable[[Any, bool], None],
    kv_state_debug_info: Callable[[Any], str],
    include_error_in_invalidate_message: bool,
    prompt_tokens: Optional[Sequence[int]] = None,
) -> None:
    """Load the session's saved state when it lets the next prompt skip more tokens.

    With `prompt_tokens`, the decision compares tokens: the saved state is loaded
    only when it shares a longer reusable prefix with the prompt than the current
    context does. Without them, the saved signature must match and the state is
    loaded unless the context already holds the same tokens.
    """
    set_module_log_level("KVState", log_level)
    log = get_module_logger("KVState")
    entry = mem_kv_state.get(session_id)
    if not entry or not hasattr(llm, "load_state"):
        log(f"{log_prefix} KV state: MISS (no state)", LOG_LEVEL_TIMING)
        return

    state_payload = entry.get("state")
    saved_ids = state_token_ids(state_payload)
    current_ids = context_token_ids(llm)

    if prompt_tokens is not None and saved_ids is not None:
        is_hybrid = bool(getattr(llm, "is_hybrid", False))
        saved_reuse = reusable_prefix_len(saved_ids, prompt_tokens, is_hybrid=is_hybrid)
        current_reuse = reusable_prefix_len(current_ids or [], prompt_tokens, is_hybrid=is_hybrid)
        if saved_reuse == 0:
            log(f"{log_prefix} KV state: MISS (prefix changed)", LOG_LEVEL_TIMING)
            log(
                f"{log_prefix} KV miss details: session_id={session_id}, "
                f"saved_tokens={len(saved_ids)}, prompt_tokens={len(prompt_tokens)}, "
                f"hybrid={is_hybrid}",
                LOG_LEVEL_DEBUG,
            )
            return
        if saved_reuse <= current_reuse:
            log(f"{log_prefix} KV state: HIT (already in context, {current_reuse} tokens)", LOG_LEVEL_TIMING)
            return
        reuse_note = f"{saved_reuse}/{len(prompt_tokens)} prompt tokens"
    else:
        if entry.get("signature") != signature:
            log(f"{log_prefix} KV state: MISS (prefix changed)", LOG_LEVEL_TIMING)
            log(
                f"{log_prefix} KV miss details: "
                f"session_id={session_id}, stored_sig={str(entry.get('signature', ''))[:12]}, "
                f"current_sig={signature[:12]}, {kv_state_debug_info(state_payload)}",
                LOG_LEVEL_DEBUG,
            )
            return
        if saved_ids is not None and current_ids == saved_ids:
            log(f"{log_prefix} KV state: HIT (already in context)", LOG_LEVEL_TIMING)
            return
        reuse_note = "signature match"

    try:
        log(
            f"{log_prefix} KV load attempt: "
            f"session_id={session_id}, sig={signature[:12]}, "
            f"{kv_state_debug_info(state_payload)}, "
            f"model={os.path.basename(model_path)}, n_ctx={int(n_ctx)}, n_gpu_layers={int(n_gpu_layers)}",
            LOG_LEVEL_DEBUG,
        )
        llm.load_state(state_payload)
        log(f"{log_prefix} KV state: HIT (memory, {reuse_note})", LOG_LEVEL_TIMING)
    except Exception as e:
        clear_kv_state_for_session(session_id)
        if is_state_data_mismatch_error(e):
            try:
                invalidate_cache(llm, True)
            except Exception as invalidate_err:
                # P1: Log cache invalidation failure on state mismatch
                log_error_safely("KVState", invalidate_err, "Failed to invalidate cache on state mismatch", LOG_LEVEL_MINIMAL)
        if include_error_in_invalidate_message:
            log(f"{log_prefix} KV state: INVALIDATED (load failed: {e})", LOG_LEVEL_TIMING)
        else:
            log(f"{log_prefix} KV state: INVALIDATED (load failed)", LOG_LEVEL_TIMING)
        log(
            f"{log_prefix} KV load context: "
            f"session_id={session_id}, sig={signature[:12]}, "
            f"model={os.path.basename(model_path)}, n_ctx={int(n_ctx)}, n_gpu_layers={int(n_gpu_layers)}",
            LOG_LEVEL_DEBUG,
        )
        if not include_error_in_invalidate_message:
            log(f"{log_prefix} KV state load failed: {e}", LOG_LEVEL_DEBUG)


def try_save_kv_state(
    *,
    session_id: str,
    signature: str,
    llm: Any,
    mem_kv_state: Dict[str, Any],
    log_prefix: str,
    log_level: str,
    kv_state_debug_info: Callable[[Any], str],
    log_saved_when_not_minimal: bool,
    log_unsupported_when_not_minimal: bool,
) -> None:
    if not hasattr(llm, "save_state"):
        if log_unsupported_when_not_minimal and log_level != "minimal":
            print(f"{log_prefix} KV state: UNSUPPORTED (no save_state)")
        return

    saved_state = llm.save_state()
    mem_kv_state[session_id] = {"signature": signature, "state": saved_state}

    should_log_saved = False
    if log_saved_when_not_minimal and log_level != "minimal":
        should_log_saved = True
    if log_level == "debug":
        should_log_saved = True
    if should_log_saved:
        print(
            f"{log_prefix} KV state: SAVED (memory) "
            f"session_id={session_id}, sig={signature[:12]}, "
            f"{kv_state_debug_info(saved_state)}"
        )
