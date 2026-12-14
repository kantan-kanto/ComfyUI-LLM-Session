"""The turn record, meta and summary call that HistoryPersistenceService writes."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from history_persistence_helpers import generation_result, history_deps, history_request
from services.history_persistence_service import HistoryPersistenceService

_NOW = "2026-07-05T12:00:00+09:00"
_AUDIO = {"waveform": object(), "sample_rate": 16000}


def _persist(*, request=None, deps=None, history=None, result=None, assistant_text="answer", mmproj_path=None):
    return HistoryPersistenceService().persist_history_and_summary(
        request=request or history_request(),
        deps=deps or history_deps(),
        history={"turns": []} if history is None else history,
        assistant_text=assistant_text,
        generation_result=result or generation_result(),
        llm="llm",
        hist_path="history.json",
        model_path="model.gguf",
        mmproj_path=mmproj_path,
    )


def _params(**request_overrides):
    return _persist(request=history_request(**request_overrides)).history["turns"][0]["params"]


def test_turn_record_and_meta_hold_the_request_settings() -> None:
    result = _persist(request=history_request(persistent_cache="LlamaDiskCache", runtime_cache="KV_cache"))

    assert result.history["turns"] == [
        {
            "id": 1,
            "t": _NOW,
            "user": {"text": "hello", "image_note": "", "audio_note": ""},
            "assistant": {"text": "answer"},
            "params": {
                "max_tokens_req": 128,
                "temperature": 0.7,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
                "repeat_last_n": 64,
                "dynamic_max_tokens": True,
                "max_tokens_used": 11,
                "turns_limit_used": 4,
                "reasoning_effort": "medium",
                "image_used": False,
                "image_count": 0,
                "audio_used": False,
                "audio_format": "",
                "streamed": False,
            },
        }
    ]
    assert result.history["meta"] == {
        "updated_at": _NOW,
        "last_params": {
            "persistent_cache": "LlamaDiskCache",
            "runtime_cache": "KV_cache",
            "max_turns": 12,
            "summarize_old_history": False,
            "summary_chunk_turns": 3,
            "max_tokens_summary": 256,
            "summary_max_chars": 1200,
            "saved_at": _NOW,
        },
    }
    assert result.history["system_prompt"] == "sys"


def test_turn_record_keeps_unset_values_as_none_or_empty() -> None:
    result = _persist(
        request=history_request(
            repeat_penalty=None,
            repeat_last_n=None,
            max_turns=None,
            user_text=None,
            persistent_cache=None,
            runtime_cache=None,
            system_prompt=None,
        ),
        history={"turns": [], "system_prompt": "saved"},
        result=generation_result(turns_limit=None),
        assistant_text=None,
    )

    turn = result.history["turns"][0]
    assert turn["params"]["repeat_penalty"] is None
    assert turn["params"]["repeat_last_n"] is None
    assert turn["params"]["turns_limit_used"] is None
    assert turn["user"]["text"] == ""
    assert turn["assistant"]["text"] == ""
    last_params = result.history["meta"]["last_params"]
    assert last_params["max_turns"] is None
    assert last_params["persistent_cache"] == "off"
    assert last_params["runtime_cache"] == "off"
    assert result.history["system_prompt"] == "saved"


def test_history_without_turns_meta_or_system_prompt_gets_them() -> None:
    result = _persist(request=history_request(system_prompt=None), history={})

    assert len(result.history["turns"]) == 1
    assert result.history["meta"]["updated_at"] == _NOW
    assert result.history["system_prompt"] == ""


def test_media_and_stream_are_not_recorded_when_request_excludes_them() -> None:
    params = _params(include_media_and_stream_in_turn_params=False, stream_to_console=True)

    assert not {"image_used", "image_count", "audio_used", "audio_format", "streamed"} & set(params)


@pytest.mark.parametrize(
    ("reasoning_effort", "expected"),
    [("high", "high"), ("", "medium"), (None, "medium")],
    ids=["set", "empty", "none"],
)
def test_reasoning_effort_without_resolver_records_request_value_or_medium(reasoning_effort, expected) -> None:
    assert _params(reasoning_effort=reasoning_effort)["reasoning_effort"] == expected


def test_reasoning_effort_without_resolver_or_request_value_records_medium() -> None:
    assert _params()["reasoning_effort"] == "medium"


def test_reasoning_effort_resolver_gets_none_for_settings_the_request_lacks() -> None:
    calls = []
    deps = history_deps()
    deps["resolve_recorded_reasoning_effort"] = lambda **kwargs: calls.append(kwargs) or "low"
    request = SimpleNamespace(**{k: v for k, v in vars(history_request()).items() if k != "text_chat_builder_overrides"})
    request.media = None

    _persist(request=request, deps=deps, mmproj_path="mmproj.gguf")

    assert calls == [
        {
            "model_path": "model.gguf",
            "mmproj_path": "mmproj.gguf",
            "media_used": False,
            "reasoning_effort": None,
            "chat_handler_overrides": None,
            "text_chat_builder_overrides": None,
        }
    ]


@pytest.mark.parametrize("profile", [None, ""], ids=["none", "empty"])
def test_empty_official_sampling_profile_is_not_recorded(profile) -> None:
    assert "official_sampling_profile" not in _params(official_sampling_profile=profile)


def test_advanced_kwargs_are_recorded_separately_by_purpose() -> None:
    params = _params(
        advanced_generation_kwargs={"seed": 1},
        advanced_summary_generation_kwargs={"seed": 2},
        advanced_backend_kwargs={"n_ubatch": 512},
    )

    assert params["advanced_generation_kwargs"] == {"seed": 1}
    assert params["advanced_summary_generation_kwargs"] == {"seed": 2}
    assert params["advanced_backend_kwargs"] == {"n_ubatch": 512}


@pytest.mark.parametrize("value", [{}, None], ids=["empty", "none"])
def test_empty_advanced_kwargs_are_not_recorded(value) -> None:
    params = _params(
        advanced_generation_kwargs=value,
        advanced_summary_generation_kwargs=value,
        advanced_backend_kwargs=value,
    )

    assert not {
        "advanced_generation_kwargs",
        "advanced_summary_generation_kwargs",
        "advanced_backend_kwargs",
    } & set(params)


def test_lora_adapters_of_the_model_family_are_recorded() -> None:
    by_family = {"qwen4": [{"path": "lora.gguf", "scale": 0.7}]}
    seen = []

    def resolve_lora_adapters(model_path, lora_adapters_by_family):
        seen.append((model_path, lora_adapters_by_family))
        return [{"path": "lora.gguf", "scale": 0.7}]

    deps = {**history_deps(), "resolve_lora_adapters": resolve_lora_adapters}
    result = _persist(request=history_request(lora_adapters_by_family=by_family), deps=deps)

    assert result.history["turns"][0]["params"]["lora_adapters"] == [{"path": "lora.gguf", "scale": 0.7}]
    assert seen == [("model.gguf", by_family)]


@pytest.mark.parametrize("inject_resolver", [True, False], ids=["family-without-lora", "no-resolver"])
def test_lora_adapters_are_not_recorded_when_none_apply(inject_resolver) -> None:
    deps = history_deps()
    if inject_resolver:
        deps["resolve_lora_adapters"] = lambda _model_path, _by_family: []

    params = _persist(request=history_request(lora_adapters_by_family=None), deps=deps).history["turns"][0]["params"]

    assert "lora_adapters" not in params


class Shaped:
    def __init__(self, shape):
        self.shape = shape


@pytest.mark.parametrize(
    ("media", "image_count"),
    [
        (Shaped((2, 4, 4, 1)), 2),
        (Shaped((2, 4, 4, 4)), 2),
        (Shaped((2, 4, 4, 2)), 0),
        (Shaped((2, 4, 4, 5)), 0),
        (Shaped((2, 3, 8, 8)), 0),
        (Shaped((0, 4, 4, 3)), 0),
        (Shaped((4, 4, 3)), 1),
        (Shaped((4, 4, 1)), 1),
        (Shaped((4, 4, 4)), 1),
        (Shaped((4, 4, 2)), 0),
        (Shaped((4, 4, 5)), 0),
        (Shaped((4, 3)), 0),
        (Shaped(5), 0),
        ([None, Shaped((4, 4, 3))], 1),
        ([_AUDIO, Shaped((4, 4, 3))], 1),
    ],
    ids=[
        "batch_gray",
        "batch_rgba",
        "batch_two_channels",
        "batch_five_channels",
        "batch_channels_first",
        "empty_batch",
        "single_rgb",
        "single_gray",
        "single_rgba",
        "single_two_channels",
        "single_five_channels",
        "two_dimensions",
        "shape_not_iterable",
        "none_then_image",
        "audio_then_image",
    ],
)
def test_media_description_counts_images_by_shape(media, image_count) -> None:
    params = _params(media=media)

    assert params["image_count"] == image_count
    assert params["image_used"] is (image_count > 0)


@pytest.mark.parametrize(
    ("media", "audio_used", "audio_format"),
    [(_AUDIO, True, "wav"), ([Shaped((4, 4, 3))], False, "")],
    ids=["audio", "image_only"],
)
def test_media_description_records_audio_format(media, audio_used, audio_format) -> None:
    params = _params(media=media)

    assert params["audio_used"] is audio_used
    assert params["audio_format"] == audio_format


def test_summary_is_requested_with_summary_settings() -> None:
    summarize_calls = []
    history = {"turns": []}
    overrides = {"qwen3.5": {"enable_thinking": False}}

    result = _persist(
        request=history_request(
            summarize_old_history=True,
            max_turns=2,
            text_chat_builder_overrides=overrides,
            advanced_generation_kwargs={"seed": 1},
            advanced_summary_generation_kwargs={"seed": 2},
        ),
        deps=history_deps(summarize_calls=summarize_calls),
        history=history,
        mmproj_path="mmproj.gguf",
    )

    call = dict(summarize_calls[0])
    assert call.pop("history") is history
    assert call == {
        "model": "llm",
        "max_turns": 2,
        "summarize_old_history": True,
        "summary_chunk_turns": 3,
        "temperature": 0.2,
        "max_tokens_summary": 256,
        "summary_max_chars": 1200,
        "suppress_logs": True,
        "model_path": "model.gguf",
        "mmproj_path": "mmproj.gguf",
        "text_chat_builder_overrides": overrides,
        "advanced_generation_kwargs": {"seed": 2},
    }
    assert result.history["meta"]["last_params"]["summarize_old_history"] is True


@pytest.mark.parametrize(
    ("summarize_old_history", "max_turns"),
    [(True, None), (False, 2)],
    ids=["no_max_turns", "summary_off"],
)
def test_summary_is_not_requested_without_summary_and_max_turns(summarize_old_history, max_turns) -> None:
    summarize_calls = []

    _persist(
        request=history_request(summarize_old_history=summarize_old_history, max_turns=max_turns),
        deps=history_deps(summarize_calls=summarize_calls),
    )

    assert summarize_calls == []


def test_summary_failure_still_writes_history() -> None:
    writes = []
    deps = history_deps(writes=writes)

    def failing_summary(**_kwargs):
        raise RuntimeError("summary failed")

    deps["maybe_summarize_history"] = failing_summary

    result = _persist(request=history_request(summarize_old_history=True, max_turns=2), deps=deps)

    assert result.persistence_succeeded is True
    assert writes == [("history.json", result.history)]
    assert "summary" not in result.history
