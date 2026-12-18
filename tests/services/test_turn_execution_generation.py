from __future__ import annotations

from dataclasses import replace

from core.turn_types import GenerationRunResult
from services.generation_execution_service import GenerationExecutionService
from services.turn_execution_service import (
    SessionChatNodeExecutionDependencies,
    SessionChatNodeExecutionRequest,
    SessionChatNodeExecutionService,
    TurnExecutionRequest,
    TurnExecutionResult,
    TurnExecutionService,
)
from turn_execution_helpers import (
    DummyManager,
    DummyLogRequest,
    _base_deps,
    _capture_generation_kwargs,
    _make_request,
)
import pytest


def test_execute_turn_success_updates_history_and_writes_file() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    deps, writes = _base_deps(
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

    result = service.execute_turn(_make_request(deps, mgr))

    assert result.generation_succeeded is True
    assert result.assistant_text == "assistant reply"
    assert len(history["turns"]) == 1
    assert writes and writes[0][0] == "hist.json"


def test_execute_turn_passes_image_max_pixels_to_initial_and_retry_messages() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed_image_max_pixels = []
    deps["build_chat_messages"] = lambda **kwargs: (
        observed_image_max_pixels.append(kwargs["image_max_pixels"])
        or [{"role": "user", "content": "hello"}]
    )
    observed_generation = _capture_generation_kwargs(deps)
    request = replace(_make_request(deps, mgr), image_max_pixels=1048576)

    result = service.execute_turn(request)
    observed_generation["rebuild_messages_for_turns_limit"](3)

    assert result.generation_succeeded is True
    assert observed_image_max_pixels == [1048576, 1048576]


def test_execute_turn_passes_summary_chunk_turns_to_initial_and_retry_messages() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed_windows = []
    deps["build_chat_messages"] = lambda **kwargs: (
        observed_windows.append((kwargs["max_turns"], kwargs["summary_chunk_turns"]))
        or [{"role": "user", "content": "hello"}]
    )
    observed_generation = _capture_generation_kwargs(deps)
    request = replace(_make_request(deps, mgr), max_turns=2, summary_chunk_turns=5)

    result = service.execute_turn(request)
    observed_generation["rebuild_messages_for_turns_limit"](1)

    assert result.generation_succeeded is True
    assert observed_windows == [(2, 5), (1, 5)]


def test_execute_turn_uses_effective_system_prompt_for_initial_retry_and_kv_signature() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed_system_prompts = []
    observed_kv_prompts = []
    deps["build_effective_system_prompt"] = lambda **_kwargs: "effort instruction\n\nuser system"
    deps["build_chat_messages"] = lambda **kwargs: (
        observed_system_prompts.append(kwargs["system_prompt"])
        or [{"role": "system", "content": kwargs["system_prompt"]}]
    )
    deps["build_kv_state_signature"] = lambda **kwargs: (
        observed_kv_prompts.append(kwargs["system_prompt"]) or "kvsig"
    )
    observed_generation = _capture_generation_kwargs(deps)
    request = replace(
        _make_request(deps, mgr),
        runtime_cache="KV_cache",
        enable_thinking=True,
        reasoning_effort="xhigh",
    )

    result = service.execute_turn(request)
    observed_generation["rebuild_messages_for_turns_limit"](3)

    assert result.generation_succeeded is True
    assert observed_system_prompts == [
        "effort instruction\n\nuser system",
        "effort instruction\n\nuser system",
    ]
    assert observed_kv_prompts == [
        "effort instruction\n\nuser system",
        "effort instruction\n\nuser system",
    ]
    assert history["system_prompt"] == "sys"
    assert history["turns"][0]["params"]["reasoning_effort"] == "xhigh"


def test_execute_turn_does_not_enable_heartbeat_for_timing_log_level() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed = _capture_generation_kwargs(deps)

    result = service.execute_turn(_make_request(deps, mgr, log_level="timing"))

    assert result.generation_succeeded is True
    assert observed["heartbeat_logger"] is None


def test_execute_turn_enables_heartbeat_for_debug_log_level() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed = _capture_generation_kwargs(deps)

    result = service.execute_turn(_make_request(deps, mgr, log_level="debug"))

    assert result.generation_succeeded is True
    assert callable(observed["heartbeat_logger"])


def test_execute_turn_disables_heartbeat_for_debug_stream_to_console() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    observed = _capture_generation_kwargs(deps)
    request = TurnExecutionRequest(
        **{
            **_make_request(deps, mgr, log_level="debug").__dict__,
            "stream_to_console": True,
        }
    )

    result = service.execute_turn(request)

    assert result.generation_succeeded is True
    assert observed["heartbeat_logger"] is None


def test_attempt_logger_reports_token_limit_and_exact_completion_tokens(capsys) -> None:
    logger = GenerationExecutionService()._build_attempt_logger(DummyLogRequest())
    assert logger is not None

    logger(True, 1, 2.0, 64, 12, None, 10, False)

    out = capsys.readouterr().out
    assert "max_tokens=" not in out
    assert "token_limit=64" in out
    assert "completion_tokens=10" in out
    assert "tokens_per_second=5.00" in out
    assert "turns_limit=12" in out


def test_attempt_logger_reports_estimated_completion_tokens(capsys) -> None:
    logger = GenerationExecutionService()._build_attempt_logger(DummyLogRequest())
    assert logger is not None

    logger(True, 1, 4.0, 64, 12, None, 10, True)

    out = capsys.readouterr().out
    assert "completion_tokens_est=10" in out
    assert "tokens_per_second_est=2.50" in out


def test_execute_turn_passes_advanced_generation_kwargs() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    observed: dict[str, object] = {}
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    generation_result = GenerationRunResult(
        assistant_text="assistant reply",
        gen_tokens=64,
        turns_limit=12,
        last_err=None,
        succeeded=True,
        non_ctx_error=False,
    )
    deps, _writes = _base_deps(history, run_generation_result=generation_result)
    deps["run_generation_with_adaptive_retry"] = lambda **kwargs: observed.update(kwargs) or generation_result
    request = TurnExecutionRequest(
        **{
            **_make_request(deps, mgr).__dict__,
            "advanced_generation_kwargs": {
                "seed": 123,
                "top_k": 20,
                "min_p": 0.0,
                "present_penalty": 1.5,
            },
        }
    )

    result = service.execute_turn(request)

    assert result.generation_succeeded is True
    assert observed["advanced_generation_kwargs"] == {
        "seed": 123,
        "top_k": 20,
        "min_p": 0.0,
        "present_penalty": 1.5,
    }


def test_execute_turn_passes_advanced_summary_seed_kwargs() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    observed: dict[str, object] = {}
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    generation_result = GenerationRunResult(
        assistant_text="assistant reply",
        gen_tokens=64,
        turns_limit=12,
        last_err=None,
        succeeded=True,
        non_ctx_error=False,
    )
    deps, _writes = _base_deps(history, run_generation_result=generation_result)
    deps["maybe_summarize_history"] = lambda **kwargs: observed.update(kwargs) or history
    request = TurnExecutionRequest(
        **{
            **_make_request(deps, mgr).__dict__,
            "advanced_summary_generation_kwargs": {"seed": 456},
        }
    )

    result = service.execute_turn(request)

    assert result.generation_succeeded is True
    assert observed["advanced_generation_kwargs"] == {"seed": 456}


def test_execute_turn_records_advanced_generation_kwargs_in_history_params() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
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
    request = TurnExecutionRequest(
        **{
            **_make_request(deps, mgr).__dict__,
            "advanced_generation_kwargs": {
                "seed": 123,
                "top_k": 20,
                "min_p": 0.0,
                "present_penalty": 1.5,
            },
            "advanced_summary_generation_kwargs": {"seed": 456},
            "official_sampling_profile": "qwen3.8-non-thinking",
        }
    )

    result = service.execute_turn(request)

    assert result.generation_succeeded is True
    params = history["turns"][0]["params"]
    assert params["advanced_generation_kwargs"] == {
        "seed": 123,
        "top_k": 20,
        "min_p": 0.0,
        "present_penalty": 1.5,
    }
    assert params["advanced_summary_generation_kwargs"] == {"seed": 456}
    assert params["official_sampling_profile"] == "qwen3.8-non-thinking"


def test_execute_turn_returns_failure_on_non_ctx_error() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    deps, _writes = _base_deps(
        history,
        run_generation_result=GenerationRunResult(
            assistant_text="",
            gen_tokens=32,
            turns_limit=8,
            last_err=RuntimeError("backend failed"),
            succeeded=False,
            non_ctx_error=True,
        ),
    )

    result = service.execute_turn(_make_request(deps, mgr))

    assert result.generation_succeeded is False
    assert result.assistant_text == ""
    assert isinstance(result.error, RuntimeError)


def _generation_result(text: str) -> GenerationRunResult:
    return GenerationRunResult(
        assistant_text=text,
        gen_tokens=64,
        turns_limit=12,
        last_err=None,
        succeeded=True,
        non_ctx_error=False,
    )


def test_execute_turn_separates_token_reasoning_on_the_loaded_model_before_stripping() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    deps, _writes = _base_deps(history, run_generation_result=_generation_result("plan Answer"))
    calls = []

    def separate(llm, text):
        calls.append(("separate", llm, text))
        return text.replace("plan ", "")

    def strip(text):
        calls.append(("strip", text))
        return text

    deps["separate_token_reasoning"] = separate
    deps["strip_reasoning_output"] = strip

    result = service.execute_turn(_make_request(deps, mgr))

    assert calls == [("separate", mgr.model, "plan Answer"), ("strip", "Answer")]
    assert result.assistant_text == "Answer"
    assert history["turns"][0]["assistant"] == {"text": "Answer"}


def test_execute_turn_fails_when_token_reasoning_leaves_no_answer() -> None:
    service = TurnExecutionService()
    mgr = DummyManager()
    history = {"turns": [], "summary": {"enabled": False, "text": ""}, "meta": {}}
    deps, writes = _base_deps(history, run_generation_result=_generation_result("plan only"))
    deps["separate_token_reasoning"] = lambda _llm, _text: ""

    result = service.execute_turn(_make_request(deps, mgr))

    assert result.generation_succeeded is False
    assert result.assistant_text == ""
    assert history["turns"] == []
