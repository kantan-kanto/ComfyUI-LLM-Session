"""What run_generation_with_adaptive_retry sends to the backend and reads back."""
from __future__ import annotations

import io

import pytest

import core.generation_runner as generation_runner
from generation_runner_helpers import chat_response, run_generation

_TEXT_CHAT_REQUEST = {"prompt": "<prompt>", "stop": ["<end>"]}


class CompletionLLM:
    """Records create_completion calls, which the built-prompt path uses."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _unused_chat_completion(*_args, **_kwargs):
    raise AssertionError("built prompts must not go through the chat completion path")


def test_built_prompt_is_sent_to_create_completion_with_its_stop_strings() -> None:
    llm = CompletionLLM({"choices": [{"text": "answer"}, {"text": "other"}], "usage": {"completion_tokens": 2}})

    result = run_generation(
        llm=llm,
        text_chat_request=_TEXT_CHAT_REQUEST,
        create_chat_completion_robust=_unused_chat_completion,
    )

    assert result.succeeded is True
    assert result.assistant_text == "answer"
    assert llm.calls == [
        {"prompt": "<prompt>", "stop": ["<end>"], "temperature": 0.7, "top_p": 0.9, "max_tokens": 100}
    ]


def test_built_prompt_with_empty_text_returns_empty_answer() -> None:
    llm = CompletionLLM({"choices": [{"text": None}], "usage": {"completion_tokens": 0}})

    result = run_generation(llm=llm, text_chat_request=_TEXT_CHAT_REQUEST)

    assert result.assistant_text == ""


def test_built_prompt_streams_through_create_completion(monkeypatch) -> None:
    monkeypatch.setattr(generation_runner.sys, "__stdout__", io.StringIO())
    llm = CompletionLLM(iter([{"choices": [{"text": "hel"}]}, {"choices": [{"text": "lo"}]}]))

    result = run_generation(
        llm=llm,
        text_chat_request=_TEXT_CHAT_REQUEST,
        stream_to_console=True,
        iter_chat_completion_robust=_unused_chat_completion,
        extract_stream_content=lambda chunk: chunk["choices"][0]["text"],
    )

    assert result.assistant_text == "hello"
    assert llm.calls == [
        {
            "prompt": "<prompt>",
            "stop": ["<end>"],
            "stream": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 100,
        }
    ]


def test_chat_stream_receives_llm_and_messages(monkeypatch) -> None:
    monkeypatch.setattr(generation_runner.sys, "__stdout__", io.StringIO())
    llm = object()
    messages = [{"role": "user", "content": "hi"}]
    calls = []

    def iter_chat_completion_robust(call_llm, call_messages, **_kwargs):
        calls.append((call_llm, call_messages))
        return iter([{"t": "ok"}])

    result = run_generation(
        llm=llm,
        messages=messages,
        stream_to_console=True,
        iter_chat_completion_robust=iter_chat_completion_robust,
        extract_stream_content=lambda chunk: chunk["t"],
    )

    assert result.assistant_text == "ok"
    assert calls == [(llm, messages)]


def test_streamed_answer_reports_estimated_completion_tokens(monkeypatch) -> None:
    monkeypatch.setattr(generation_runner.sys, "__stdout__", io.StringIO())

    class TokenizingLLM:
        def tokenize(self, data, add_bos=False):
            return list(data)

    result = run_generation(
        llm=TokenizingLLM(),
        stream_to_console=True,
        iter_chat_completion_robust=lambda *_a, **_k: iter([{"t": "abc"}]),
        extract_stream_content=lambda chunk: chunk["t"],
    )

    assert result.completion_tokens == 3
    assert result.completion_tokens_estimated is True


def test_chat_answer_reads_first_choice_message_content() -> None:
    response = {
        "choices": [{"message": {"content": "first"}}, {"message": {"content": "second"}}],
        "usage": {"completion_tokens": 1},
    }

    result = run_generation(create_chat_completion_robust=lambda *_a, **_k: response)

    assert result.assistant_text == "first"


def test_chat_answer_with_no_content_returns_empty_answer() -> None:
    response = {"choices": [{"message": {"content": None}}], "usage": {"completion_tokens": 0}}

    result = run_generation(create_chat_completion_robust=lambda *_a, **_k: response)

    assert result.assistant_text == ""


def _sent_kwargs(**overrides):
    sent = []

    def create_chat_completion_robust(_llm, _messages, **kwargs):
        sent.append(kwargs)
        return chat_response("ok")

    run_generation(create_chat_completion_robust=create_chat_completion_robust, **overrides)
    return sent[0]


def test_sampling_kwargs_omit_repeat_options_that_change_nothing() -> None:
    assert _sent_kwargs(repeat_penalty=1.0, repeat_last_n=0) == {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 100,
    }


def test_sampling_kwargs_include_repeat_options_when_set() -> None:
    assert _sent_kwargs(repeat_penalty=1.12, repeat_last_n=256) == {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 100,
        "penalty_last_n": 256,
        "repeat_penalty": 1.12,
    }


def test_advanced_generation_kwargs_override_sampling_kwargs() -> None:
    sent = _sent_kwargs(advanced_generation_kwargs={"temperature": 0.1, "top_k": 20})

    assert sent["temperature"] == 0.1
    assert sent["top_k"] == 20


@pytest.mark.parametrize(
    ("dynamic_max_tokens", "safety_margin_tokens", "expected_max_tokens"),
    [(False, 8, 100), (True, 8, 92), (True, 500, 1), (True, -5, 100)],
    ids=["static", "margin", "margin_larger_than_max", "negative_margin"],
)
def test_dynamic_max_tokens_subtracts_safety_margin(
    dynamic_max_tokens, safety_margin_tokens, expected_max_tokens
) -> None:
    sent = _sent_kwargs(
        max_tokens=100,
        dynamic_max_tokens=dynamic_max_tokens,
        safety_margin_tokens=safety_margin_tokens,
    )

    assert sent["max_tokens"] == expected_max_tokens


def test_typeerror_naming_an_advanced_kwarg_without_unexpected_keyword_keeps_it() -> None:
    sent = []

    def execute(kwargs):
        sent.append(dict(kwargs))
        if len(sent) == 1:
            raise TypeError("top_k must be an int")
        return "ok"

    result = generation_runner.run_with_typeerror_fallback(
        execute_with_kwargs=execute,
        completion_kwargs={"top_k": 40},
        retry_kwargs_with_repeat_last_n_fallback=lambda kwargs, _n: dict(kwargs),
        repeat_last_n=0,
    )

    assert result == "ok"
    assert sent == [{"top_k": 40}, {"top_k": 40}]
