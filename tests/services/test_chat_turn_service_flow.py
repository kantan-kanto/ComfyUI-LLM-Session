"""What the Dialogue Cycle services pass along and how a cycle runs turn by turn."""
from __future__ import annotations

import pytest

from services.chat_turn_service import (
    ChatTurnService,
    DialogueCycleNodeExecutionDependencies,
    DialogueCycleNodeExecutionRequest,
    DialogueCycleNodeExecutionService,
)

_NOW = "2026-03-21T12:00:00+09:00"

_COMMON_SETTINGS = {
    "max_tokens": 64,
    "temperature": 0.7,
    "top_p": 0.9,
    "n_gpu_layers": 12,
    "tensor_split": [1.0, 2.0],
    "n_ctx": 1024,
    "max_turns": 12,
    "summarize_old_history": True,
    "summary_chunk_turns": 3,
    "max_tokens_summary": 128,
    "summary_max_chars": 1500,
    "dynamic_max_tokens": True,
    "min_generation_tokens": 96,
    "safety_margin_tokens": 32,
    "persistent_cache": "LlamaDiskCache",
    "runtime_cache": "KV_cache",
    "repeat_penalty": 1.12,
    "repeat_last_n": 256,
    "rewrite_continue": True,
    "log_level": "debug",
    "suppress_backend_logs": True,
    "chat_handler_overrides": {"qwen": {"a": 1}},
    "text_chat_builder_overrides": {"qwen3.5": {"enable_thinking": False}},
}

_OPTIONAL_SETTINGS = {
    "enable_thinking": True,
    "reasoning_effort": "high",
    "advanced_generation_kwargs": {"seed": 1},
    "advanced_summary_generation_kwargs": {"seed": 2},
    "advanced_backend_kwargs": {"n_ubatch": 512},
    "lora_adapters_by_family": {"qwen4": [{"path": "lora.gguf", "scale": 1.0}]},
    "official_sampling_overrides": {"qwen": True},
}

_CYCLE_SETTINGS = {
    "initial_user_text": "hello",
    "session_id": "sid",
    "cycles": 2,
    "system_prompt": "sys",
    "system_prompt_A": "sysA",
    "system_prompt_B": "sysB",
    "runtime_cache": "KV_cache",
    "stream_to_console": True,
    "reset_session": True,
    "history_dir": "hist",
}


def _node_request(**optional):
    return DialogueCycleNodeExecutionRequest(
        modelA="ma",
        mmprojA="a.mmproj",
        modelB="mb",
        mmprojB="b.mmproj",
        **_CYCLE_SETTINGS,
        **{k: v for k, v in _COMMON_SETTINGS.items() if k != "runtime_cache"},
        **optional,
    )


def _run_node(request):
    calls = {}
    dialogue_request = object()
    dialogue_dependencies = object()

    def build_common_turn_kwargs(**kwargs):
        calls["common"] = kwargs
        return {"common": True}

    def build_dialogue_cycle_request(**kwargs):
        calls["request"] = kwargs
        return dialogue_request

    def run_dialogue_cycle_with_dependencies(*, request, dependencies):
        calls["runner"] = (request, dependencies)
        return "transcript"

    result = DialogueCycleNodeExecutionService().run(
        request=request,
        dependencies=DialogueCycleNodeExecutionDependencies(
            build_common_turn_kwargs=build_common_turn_kwargs,
            build_dialogue_cycle_request=build_dialogue_cycle_request,
            build_dialogue_cycle_dependencies=lambda: dialogue_dependencies,
            run_dialogue_cycle_with_dependencies=run_dialogue_cycle_with_dependencies,
        ),
    )
    assert result == "transcript"
    assert calls["runner"] == (dialogue_request, dialogue_dependencies)
    return calls


def test_node_execution_passes_every_turn_setting_to_common_turn_kwargs() -> None:
    calls = _run_node(_node_request(**_OPTIONAL_SETTINGS))

    assert calls["common"] == {**_COMMON_SETTINGS, **_OPTIONAL_SETTINGS}


def test_node_execution_passes_defaults_for_optional_turn_settings() -> None:
    calls = _run_node(_node_request())

    assert {key: calls["common"][key] for key in _OPTIONAL_SETTINGS} == {
        "enable_thinking": False,
        "reasoning_effort": "medium",
        "advanced_generation_kwargs": None,
        "advanced_summary_generation_kwargs": None,
        "advanced_backend_kwargs": None,
        "lora_adapters_by_family": None,
        "official_sampling_overrides": None,
    }


def test_node_execution_passes_cycle_settings_and_models_to_the_dialogue_request() -> None:
    calls = _run_node(_node_request())

    assert calls["request"] == {
        **_CYCLE_SETTINGS,
        "common_turn_kwargs": {"common": True},
        "model_a": "ma",
        "mmproj_a": "a.mmproj",
        "model_b": "mb",
        "mmproj_b": "b.mmproj",
    }


class Manager:
    def __init__(self, role):
        self.role = role


class Recorder:
    def __init__(self, replies=None, unload_error=None):
        self.replies = list(replies or [])
        self.unload_error = unload_error
        self.turns = []
        self.appended = []
        self.cleared = []
        self.transcript_paths = []
        self.unloaded = []

    def run(self, **overrides):
        settings = {
            "initial_user_text": "hello",
            "session_id": "sid",
            "cycles": 1,
            "system_prompt": "sys",
            "system_prompt_A": "",
            "system_prompt_B": "",
            "runtime_cache": "off",
            "stream_to_console": False,
            "reset_session": False,
            "history_dir": "",
            "turn_kwargs_A": {"model": "ma"},
            "turn_kwargs_B": {"model": "mb"},
            **overrides,
        }
        return ChatTurnService().run_dialogue_cycle(
            now_iso=lambda: _NOW,
            transcript_path=self.transcript_path,
            append_transcript_lines=lambda path, lines: self.appended.append((path, list(lines))),
            clear_kv_state_for_session=self.cleared.append,
            get_or_create_model_manager=Manager,
            unload_model=self.unload,
            chat_one_turn=self.chat_one_turn,
            **settings,
        )

    def transcript_path(self, base_id, history_dir):
        self.transcript_paths.append((base_id, history_dir))
        return "transcript.txt"

    def unload(self, manager):
        self.unloaded.append(manager.role)
        if self.unload_error is not None:
            raise self.unload_error

    def chat_one_turn(self, **kwargs):
        self.turns.append(kwargs)
        if self.replies:
            return self.replies.pop(0)
        return f"reply{len(self.turns)}"


def test_each_side_gets_its_own_session_prompt_manager_and_turn_kwargs() -> None:
    recorder = Recorder()

    recorder.run(
        system_prompt_A="sysA",
        system_prompt_B="sysB",
        stream_to_console=True,
        history_dir="hist",
        reset_session=True,
    )

    turn_a, turn_b = recorder.turns
    manager_a = turn_a.pop("model_manager")
    manager_b = turn_b.pop("model_manager")
    assert (manager_a.role, manager_b.role) == ("A", "B")
    assert turn_a == {
        "user_text": "hello",
        "session_id": "sid_A",
        "system_prompt": "sysA",
        "history_dir": "hist",
        "reset_session": True,
        "stream_to_console": True,
        "log_prefix_override": "[LLM Dialogue Cycle A/1]",
        "model": "ma",
    }
    assert turn_b == {
        "user_text": "reply1",
        "session_id": "sid_B",
        "system_prompt": "sysB",
        "history_dir": "hist",
        "reset_session": True,
        "stream_to_console": True,
        "log_prefix_override": "[LLM Dialogue Cycle B/1]",
        "model": "mb",
    }


@pytest.mark.parametrize(
    ("system_prompt_A", "system_prompt_B", "system_prompt", "expected"),
    [
        (" a ", " b ", "sys", ("a", "b")),
        ("", "  ", "sys", ("sys", "sys")),
        (None, None, "sys", ("sys", "sys")),
        ("a", None, None, ("a", "")),
        (None, "b", None, ("", "b")),
    ],
    ids=["own_prompts_stripped", "blank_uses_shared", "none_uses_shared", "no_shared_for_b", "no_shared_for_a"],
)
def test_side_prompt_falls_back_to_shared_system_prompt(
    system_prompt_A, system_prompt_B, system_prompt, expected
) -> None:
    recorder = Recorder()

    recorder.run(system_prompt_A=system_prompt_A, system_prompt_B=system_prompt_B, system_prompt=system_prompt)

    assert tuple(turn["system_prompt"] for turn in recorder.turns) == expected


@pytest.mark.parametrize(
    ("session_id", "history_dir", "expected_path_args", "expected_session_ids"),
    [
        (" chat ", "hist", ("chat", "hist"), ["chat_A", "chat_B"]),
        (None, "", ("default", None), ["default_A", "default_B"]),
        ("  ", None, ("default", None), ["default_A", "default_B"]),
    ],
    ids=["stripped", "none", "blank"],
)
def test_session_id_and_history_dir_name_the_transcript_and_sessions(
    session_id, history_dir, expected_path_args, expected_session_ids
) -> None:
    recorder = Recorder()

    recorder.run(session_id=session_id, history_dir=history_dir)

    assert recorder.transcript_paths == [expected_path_args]
    assert [turn["session_id"] for turn in recorder.turns] == expected_session_ids


@pytest.mark.parametrize(("reset_session", "expected"), [(True, ["sid_A", "sid_B"]), (False, [])])
def test_reset_clears_kv_state_of_both_sessions(reset_session, expected) -> None:
    recorder = Recorder()

    recorder.run(reset_session=reset_session)

    assert recorder.cleared == expected


def test_reset_reaches_only_the_first_cycle_and_later_turns_get_false() -> None:
    recorder = Recorder()

    recorder.run(reset_session=True, cycles=2)

    assert [turn["reset_session"] for turn in recorder.turns] == [True, True, False, False]
    assert all(type(turn["reset_session"]) is bool for turn in recorder.turns)


@pytest.mark.parametrize(("cycles", "turns"), [(0, 2), (1, 2), (3, 6)])
def test_cycles_below_one_still_run_one_cycle(cycles, turns) -> None:
    recorder = Recorder()

    recorder.run(cycles=cycles)

    assert len(recorder.turns) == turns


def test_empty_replies_and_initial_text_pass_on_as_empty_text() -> None:
    recorder = Recorder(replies=[None, None, "a2", "b2"])

    transcript = recorder.run(initial_user_text=None, cycles=2)

    assert [turn["user_text"] for turn in recorder.turns] == ["", "", "", "a2"]
    assert transcript.splitlines()[0] == f"[{_NOW}] USER → A: "


def test_transcript_joins_every_line_written_to_the_file() -> None:
    recorder = Recorder()

    transcript = recorder.run()

    assert recorder.appended == [
        ("transcript.txt", [f"[{_NOW}] USER → A: hello"]),
        ("transcript.txt", [f"[{_NOW}] A: reply1"]),
        ("transcript.txt", [f"[{_NOW}] B: reply2"]),
    ]
    assert transcript == "\n".join(lines[0] for _path, lines in recorder.appended)


@pytest.mark.parametrize("runtime_cache", [None, "off"], ids=["none", "off"])
def test_cycle_without_keep_loaded_cache_unloads_after_each_turn(runtime_cache) -> None:
    recorder = Recorder()

    recorder.run(runtime_cache=runtime_cache)

    assert recorder.unloaded == ["A", "B", "A", "B"]


def test_unload_failure_does_not_stop_the_cycle() -> None:
    recorder = Recorder(unload_error=RuntimeError("unload failed"))

    transcript = recorder.run(cycles=2)

    assert len(recorder.turns) == 4
    assert recorder.unloaded == ["A", "B", "A", "B", "A", "B"]
    assert transcript.endswith("B: reply4")
