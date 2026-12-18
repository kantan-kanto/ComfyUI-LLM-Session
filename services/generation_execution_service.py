# Service for generation execution orchestration and output normalization.
from __future__ import annotations

import os
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

try:
    from ..core.logging_utils import get_module_logger, LOG_LEVEL_DEBUG
except Exception:
    from core.logging_utils import get_module_logger, LOG_LEVEL_DEBUG


@dataclass(frozen=True)
class GenerationExecutionOutcome:
    generation_result: Any
    assistant_text: str
    failed: bool
    error: Optional[Exception]


class GenerationExecutionService:
    def _dep(self, deps: Mapping[str, Any], key: str) -> Any:
        if key not in deps:
            raise KeyError(f"Missing dependency: {key}")
        return deps[key]

    @staticmethod
    def _is_ctx_error(err: Exception) -> bool:
        s = str(err)
        s_lower = s.lower()
        return (
            ("exceeds n_ctx" in s)
            or ("Prompt exceeds n_ctx" in s)
            or ("n_ctx" in s and "exceed" in s_lower)
            or ("context window" in s_lower and "exceed" in s_lower)
        )

    def _build_attempt_logger(self, request: Any) -> Optional[Callable[..., None]]:
        if not request.enable_attempt_logging:
            return None

        def _attempt_details(
            *,
            token_limit: int,
            turns: Optional[int],
            elapsed: float,
            completion_tokens: Optional[int] = None,
            completion_tokens_estimated: bool = False,
        ) -> str:
            parts = [f"token_limit={int(token_limit)}"]
            if completion_tokens is not None:
                token_label = "completion_tokens_est" if completion_tokens_estimated else "completion_tokens"
                tps_label = "tokens_per_second_est" if completion_tokens_estimated else "tokens_per_second"
                parts.append(f"{token_label}={int(completion_tokens)}")
                if elapsed > 0:
                    parts.append(f"{tps_label}={float(completion_tokens) / float(elapsed):.2f}")
            parts.append(f"turns_limit={turns}")
            return ", ".join(parts)

        def _attempt_logger(
            ok: bool,
            attempt_no: int,
            elapsed: float,
            token_limit: int,
            turns: Optional[int],
            err: Optional[Exception],
            completion_tokens: Optional[int] = None,
            completion_tokens_estimated: bool = False,
        ) -> None:
            details = _attempt_details(
                token_limit=int(token_limit),
                turns=turns,
                elapsed=float(elapsed),
                completion_tokens=completion_tokens,
                completion_tokens_estimated=completion_tokens_estimated,
            )
            if ok:
                print(
                    f"{request.log_prefix} Generation attempt {attempt_no} succeeded in {elapsed:.2f} seconds "
                    f"({details})"
                )
                return
            print(
                f"{request.log_prefix} Generation attempt {attempt_no} failed in {elapsed:.2f} seconds "
                f"({details}): {err}"
            )

        return _attempt_logger

    @staticmethod
    def _format_current_exception_summary() -> str:
        exc_type, exc_value, exc_tb = sys.exc_info()
        err_name = exc_type.__name__ if exc_type is not None else "Exception"
        err_msg = str(exc_value) if exc_value is not None else ""
        if exc_tb is None:
            return f"{err_name}: {err_msg}".strip()

        frames = traceback.extract_tb(exc_tb)
        if not frames:
            return f"{err_name}: {err_msg}".strip()

        last = frames[-1]
        file_name = os.path.basename(last.filename)
        return f"{err_name} at {file_name}:{last.lineno} in {last.name}: {err_msg}".strip()

    def _build_retry_error_logger(self, request: Any) -> Callable[[], None]:
        def _retry_error_logger() -> None:
            summary = self._format_current_exception_summary()
            print(f"{request.log_prefix} Generation exception summary: {summary}")

        return _retry_error_logger

    def _build_heartbeat_logger(self, request: Any) -> Optional[Callable[[float, int], None]]:
        if request.log_level != "debug" or bool(request.stream_to_console):
            return None
        module_logger = get_module_logger("TurnExecutionService")

        def _heartbeat_logger(elapsed: float, _attempt_no: int) -> None:
            module_logger(
                f"{request.log_prefix} Generation still running... "
                f"elapsed={elapsed:.1f}s",
                LOG_LEVEL_DEBUG,
            )

        return _heartbeat_logger

    def execute(
        self,
        *,
        request: Any,
        deps: Mapping[str, Any],
        llm: Any,
        messages: Any,
        text_chat_request: Any,
        is_state_data_mismatch_error: Callable[[Exception], bool],
        on_state_cache_mismatch: Callable[[Exception], None],
        on_compact_summary: Callable[[], None],
        rebuild_messages_for_turns_limit: Callable[[Optional[int]], tuple[Any, Any]],
    ) -> GenerationExecutionOutcome:
        run_generation_with_adaptive_retry = self._dep(deps, "run_generation_with_adaptive_retry")
        make_suppress_backend_logs = self._dep(deps, "make_suppress_backend_logs")
        attempt_logger = self._build_attempt_logger(request)
        heartbeat_logger = self._build_heartbeat_logger(request)
        if request.log_level == "debug":
            module_logger = get_module_logger("TurnExecutionService")
            module_logger(
                f"{request.log_prefix} Generation started: "
                f"stream_to_console={bool(request.stream_to_console)}, "
                f"max_tokens={int(request.max_tokens)}, "
                f"turns_limit={(int(request.max_turns) if request.max_turns is not None else None)}",
                LOG_LEVEL_DEBUG,
            )

        generation_result = run_generation_with_adaptive_retry(
            llm=llm,
            messages=messages,
            text_chat_request=text_chat_request,
            max_tokens=int(request.max_tokens),
            temperature=float(request.temperature),
            top_p=float(request.top_p),
            repeat_penalty=float(request.repeat_penalty),
            repeat_last_n=int(request.repeat_last_n),
            dynamic_max_tokens=bool(request.dynamic_max_tokens),
            min_generation_tokens=int(request.min_generation_tokens),
            safety_margin_tokens=int(request.safety_margin_tokens),
            initial_turns_limit=(int(request.max_turns) if request.max_turns is not None else None),
            stream_to_console=bool(request.stream_to_console),
            max_attempts=6,
            is_ctx_error=self._is_ctx_error,
            is_state_data_mismatch_error=is_state_data_mismatch_error,
            on_state_cache_mismatch=on_state_cache_mismatch,
            on_compact_summary=on_compact_summary,
            rebuild_messages_for_turns_limit=rebuild_messages_for_turns_limit,
            attempt_logger=attempt_logger,
            debug_traceback=(request.log_level in {"debug", "timing"}),
            traceback_print_exc=self._build_retry_error_logger(request),
            advanced_generation_kwargs=request.advanced_generation_kwargs,
            suppress_backend_logs_ctx_factory=lambda: make_suppress_backend_logs(
                bool(request.suppress_backend_logs) and (request.log_level != "debug")
            ),
            iter_chat_completion_robust=self._dep(deps, "iter_chat_completion_robust"),
            create_chat_completion_robust=self._dep(deps, "create_chat_completion_robust"),
            extract_stream_content=self._dep(deps, "extract_stream_content"),
            retry_kwargs_with_repeat_last_n_fallback=self._dep(deps, "retry_kwargs_with_repeat_last_n_fallback"),
            processing_interrupted=deps.get("processing_interrupted", lambda: False),
            throw_if_processing_interrupted=deps.get("throw_if_processing_interrupted", lambda: None),
            is_interrupt_error=deps.get("is_interrupt_error", lambda _err: False),
            heartbeat_logger=heartbeat_logger,
            heartbeat_interval=30.0,
        )

        assistant_text = generation_result.assistant_text
        # Runs first: it matches the text against the context tokens as generated.
        separate_token_reasoning = self._dep(deps, "separate_token_reasoning")
        assistant_text = separate_token_reasoning(llm, assistant_text)
        if request.strip_assistant_before_reasoning_filter:
            assistant_text = assistant_text.strip()

        if generation_result.non_ctx_error:
            return GenerationExecutionOutcome(
                generation_result=generation_result,
                assistant_text="",
                failed=True,
                error=generation_result.last_err,
            )

        strip_reasoning_output = self._dep(deps, "strip_reasoning_output")
        assistant_text = strip_reasoning_output(assistant_text)
        if not assistant_text:
            return GenerationExecutionOutcome(
                generation_result=generation_result,
                assistant_text="",
                failed=True,
                error=generation_result.last_err,
            )

        return GenerationExecutionOutcome(
            generation_result=generation_result,
            assistant_text=assistant_text,
            failed=False,
            error=None,
        )
