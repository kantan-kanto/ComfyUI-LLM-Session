# Service for KV cache state restore/save and mismatch recovery orchestration.
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

try:
    from ..core.logging_utils import log_error_safely, LOG_LEVEL_MINIMAL
except Exception:
    from core.logging_utils import log_error_safely, LOG_LEVEL_MINIMAL


# Appended to a conversation to find where the next turn's prompt diverges from
# this one. The text itself never reaches the model.
_CONTINUATION_PROBE_MESSAGES = (
    {"role": "assistant", "content": "\u2026"},
    {"role": "user", "content": "\u2026"},
)


class KvStateService:
    def _dep(self, deps: Mapping[str, Any], key: str) -> Any:
        if key not in deps:
            raise KeyError(f"Missing dependency: {key}")
        return deps[key]

    def _build_kv_signature(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        history: Dict[str, Any],
        model_path: str,
        mmproj_path: Optional[str],
        effective_system_prompt: Optional[str],
    ) -> str:
        build_kv_state_signature = self._dep(deps, "build_kv_state_signature")
        return build_kv_state_signature(
            history=history,
            max_turns=request.max_turns,
            summarize_old_history=bool(request.summarize_old_history),
            system_prompt=(request.system_prompt or "") if effective_system_prompt is None else effective_system_prompt,
            model_path=model_path,
            mmproj_path=mmproj_path,
            n_ctx=int(request.n_ctx),
            n_gpu_layers=int(request.n_gpu_layers),
            tensor_split=getattr(request, "tensor_split", None),
            get_context_turns=self._dep(deps, "get_context_turns"),
            summary_chunk_turns=request.summary_chunk_turns,
        )

    def _prompt_prefix_plan(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        llm: Any,
        model_path: str,
        mmproj_path: Optional[str],
        messages: Optional[List[Dict[str, Any]]],
        text_chat_request: Optional[Dict[str, Any]],
    ) -> Optional[Tuple[List[int], int]]:
        """Return the prompt tokens and the length of the prefix the next turn shares.

        Only prompts the node builds itself are known exactly before generation.
        None means the turn falls back to saving the state after generation.
        """
        if not isinstance(text_chat_request, dict) or not isinstance(text_chat_request.get("prompt"), str):
            return None
        if not messages or not hasattr(llm, "generate") or not hasattr(llm, "tokenize"):
            return None
        build_text_chat_request = self._dep(deps, "build_text_chat_request")
        tokenize_completion_prompt = self._dep(deps, "tokenize_completion_prompt")
        stable_prefix_len = self._dep(deps, "stable_prefix_len")
        continuation_request = build_text_chat_request(
            model_path=model_path,
            mmproj_path=mmproj_path,
            messages=list(messages) + list(_CONTINUATION_PROBE_MESSAGES),
            text_chat_builder_overrides=getattr(request, "text_chat_builder_overrides", None),
        )
        if not isinstance(continuation_request, dict) or not isinstance(continuation_request.get("prompt"), str):
            return None
        prompt_tokens = tokenize_completion_prompt(llm, text_chat_request["prompt"])
        continuation_tokens = tokenize_completion_prompt(llm, continuation_request["prompt"])
        return prompt_tokens, stable_prefix_len(prompt_tokens, continuation_tokens)

    def restore_state(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        mgr: Any,
        llm: Any,
        history: Dict[str, Any],
        model_path: str,
        mmproj_path: Optional[str],
        clear_kv_state_for_session: Callable[[str], None],
        effective_system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        text_chat_request: Optional[Dict[str, Any]] = None,
    ) -> tuple[Any, Any, Any]:
        """Restore the session's KV state before generation.

        For prompts the node builds itself, this also evaluates the prefix that
        the next turn's prompt will share and saves the state there, so hybrid
        models such as Qwen3.5 and Qwen4 can resume without re-evaluating the
        whole conversation. Sets `prefix_state_saved`, which the caller reads
        right after this call and passes to `save_state`. Returns the callbacks
        generation needs.
        """
        try_restore_kv_state = self._dep(deps, "try_restore_kv_state")
        is_state_data_mismatch_error = self._dep(deps, "is_state_data_mismatch_error")
        kv_state_debug_info = self._dep(deps, "kv_state_debug_info")
        get_context_turns = self._dep(deps, "get_context_turns")
        self.prefix_state_saved = False

        if (request.runtime_cache or "off") == "KV_cache" and request.media is None:
            kv_sig = ""
            plan = None
            try:
                kv_sig = self._build_kv_signature(
                    request=request,
                    deps=deps,
                    history=history,
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                    effective_system_prompt=effective_system_prompt,
                )
                try:
                    plan = self._prompt_prefix_plan(
                        request=request,
                        deps=deps,
                        llm=llm,
                        model_path=model_path,
                        mmproj_path=mmproj_path,
                        messages=messages,
                        text_chat_request=text_chat_request,
                    )
                except Exception as e:
                    plan = None
                    log_error_safely(
                        "TurnExecutionService",
                        e,
                        "Failed to find the reusable prompt prefix; saving KV state after generation",
                        LOG_LEVEL_MINIMAL,
                    )
                try_restore_kv_state(
                    session_id=request.session_id,
                    signature=kv_sig,
                    llm=llm,
                    mem_kv_state=self._dep(deps, "mem_kv_state"),
                    log_prefix=request.log_prefix,
                    log_level=request.log_level,
                    model_path=model_path,
                    n_ctx=int(request.n_ctx),
                    n_gpu_layers=int(request.n_gpu_layers),
                    clear_kv_state_for_session=clear_kv_state_for_session,
                    is_state_data_mismatch_error=is_state_data_mismatch_error,
                    invalidate_cache=lambda _llm, remove_disk_data: mgr.invalidate_cache(
                        _llm, remove_disk_data=remove_disk_data
                    ),
                    kv_state_debug_info=kv_state_debug_info,
                    include_error_in_invalidate_message=bool(request.include_error_in_invalidate_message),
                    prompt_tokens=plan[0] if plan is not None else None,
                )
            except Exception as e:
                # P1: Log KV state restore failure for debugging
                log_error_safely("TurnExecutionService", e, "Failed to restore KV state", LOG_LEVEL_MINIMAL)

            if plan is not None and plan[1] > 0:
                try:
                    prompt_tokens, prefix_len = plan
                    self._dep(deps, "prefill_prompt_prefix")(llm, prompt_tokens, prefix_len)
                    self._dep(deps, "try_save_kv_state")(
                        session_id=request.session_id,
                        signature=kv_sig,
                        llm=llm,
                        mem_kv_state=self._dep(deps, "mem_kv_state"),
                        log_prefix=request.log_prefix,
                        log_level=request.log_level,
                        kv_state_debug_info=kv_state_debug_info,
                        log_saved_when_not_minimal=bool(request.kv_log_saved_when_not_minimal),
                        log_unsupported_when_not_minimal=bool(request.kv_log_unsupported_when_not_minimal),
                    )
                    self.prefix_state_saved = True
                except Exception as e:
                    # P1: Fall back to saving after generation when prefill fails
                    log_error_safely(
                        "TurnExecutionService",
                        e,
                        "Failed to save the KV state of the reusable prompt prefix; saving after generation",
                        LOG_LEVEL_MINIMAL,
                    )

        return is_state_data_mismatch_error, kv_state_debug_info, get_context_turns

    def save_state(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        llm: Any,
        history: Dict[str, Any],
        model_path: str,
        mmproj_path: Optional[str],
        kv_state_debug_info: Any,
        get_context_turns: Any,
        effective_system_prompt: Optional[str] = None,
        prefix_state_saved: bool = False,
    ) -> None:
        """Save the KV state after generation unless the prompt prefix was saved before it."""
        if (request.runtime_cache or "off") != "KV_cache" or request.media is not None:
            return
        if prefix_state_saved:
            return

        try:
            kv_sig2 = self._build_kv_signature(
                request=request,
                deps=deps,
                history=history,
                model_path=model_path,
                mmproj_path=mmproj_path,
                effective_system_prompt=effective_system_prompt,
            )
            try_save_kv_state = self._dep(deps, "try_save_kv_state")
            try_save_kv_state(
                session_id=request.session_id,
                signature=kv_sig2,
                llm=llm,
                mem_kv_state=self._dep(deps, "mem_kv_state"),
                log_prefix=request.log_prefix,
                log_level=request.log_level,
                kv_state_debug_info=kv_state_debug_info,
                log_saved_when_not_minimal=bool(request.kv_log_saved_when_not_minimal),
                log_unsupported_when_not_minimal=bool(request.kv_log_unsupported_when_not_minimal),
            )
        except Exception as e:
            # P1: Log KV state save failure for debugging
            log_error_safely("TurnExecutionService", e, "Failed to save KV state", LOG_LEVEL_MINIMAL)

    def on_state_cache_mismatch(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        clear_kv_state_for_session: Callable[[str], None],
        mgr: Any,
        llm: Any,
        err: Exception,
    ) -> None:
        clear_kv_state_for_session(request.session_id)
        if request.log_level != "minimal":
            cache_debug_label = self._dep(deps, "cache_debug_label")
            print(
                f"{request.log_prefix} Cache mismatch details: "
                f"session_id={request.session_id}, cache={cache_debug_label(mgr)}, error={err}"
            )
        try:
            mgr.invalidate_cache(llm, remove_disk_data=True)
        except Exception as e:
            # P1: Log cache invalidation failure on cache mismatch
            log_error_safely("TurnExecutionService", e, "Failed to invalidate cache on mismatch", LOG_LEVEL_MINIMAL)
        if request.log_level != "minimal":
            print(f"{request.log_prefix} Detected incompatible cache state; cache invalidated and retrying once.")
