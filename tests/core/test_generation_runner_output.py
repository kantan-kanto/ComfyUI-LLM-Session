"""Reading generated output: streamed text, completion token counts and abort detection."""
from __future__ import annotations

import io
import threading

import pytest

import core.generation_runner as generation_runner
from generation_runner_helpers import run_generation


class InterruptForTest(Exception):
    pass


def _raise_interrupt() -> None:
    raise InterruptForTest("interrupted")


def _stream(monkeypatch, tokens, **overrides):
    output = io.StringIO()
    monkeypatch.setattr(generation_runner.sys, "__stdout__", output)
    result = run_generation(
        stream_to_console=True,
        iter_chat_completion_robust=lambda *_a, **_k: iter([{"t": token} for token in tokens]),
        extract_stream_content=lambda chunk: chunk["t"],
        **overrides,
    )
    return result, output.getvalue()


def test_stream_skips_empty_tokens_and_keeps_reading(monkeypatch) -> None:
    result, output = _stream(monkeypatch, ["a", "", "b"])

    assert result.assistant_text == "ab"
    assert output == "ab\n"


def test_stream_without_tokens_writes_no_separator_newline(monkeypatch) -> None:
    result, output = _stream(monkeypatch, ["", ""])

    assert result.assistant_text == ""
    assert output == ""


@pytest.mark.parametrize("ending", ["\n", "\r"], ids=["newline", "carriage_return"])
def test_stream_ending_with_line_break_gets_no_extra_newline(monkeypatch, ending) -> None:
    _result, output = _stream(monkeypatch, ["a" + ending])

    assert output == "a" + ending


def test_streamed_answer_without_tokenizer_has_no_token_estimate(monkeypatch) -> None:
    result, _output = _stream(monkeypatch, ["abc"])

    assert result.completion_tokens is None
    assert result.completion_tokens_estimated is False


def test_stream_chunk_with_abort_finish_reason_stops_generation(monkeypatch) -> None:
    monkeypatch.setattr(generation_runner.sys, "__stdout__", io.StringIO())
    chunks = [
        {"choices": [{"text": "par", "finish_reason": None}]},
        {"choices": [{"text": "tial", "finish_reason": "abort"}]},
    ]

    result = run_generation(
        stream_to_console=True,
        iter_chat_completion_robust=lambda *_a, **_k: iter(chunks),
        extract_stream_content=lambda chunk: chunk["choices"][0]["text"],
    )

    assert result.succeeded is False
    assert str(result.last_err) == "Generation aborted"


def test_stream_abort_watcher_calls_llm_abort_and_raises_interrupt(monkeypatch) -> None:
    monkeypatch.setattr(generation_runner.sys, "__stdout__", io.StringIO())

    class AbortableLLM:
        def __init__(self):
            self.aborted = threading.Event()

        def abort(self):
            self.aborted.set()

    llm = AbortableLLM()

    def iter_chat_completion_robust(*_a, **_k):
        assert llm.aborted.wait(timeout=2.0)
        yield {"choices": [{"text": "partial", "finish_reason": None}]}

    def throw_after_abort():
        if llm.aborted.is_set():
            raise InterruptForTest("interrupted")

    with pytest.raises(InterruptForTest):
        run_generation(
            llm=llm,
            stream_to_console=True,
            iter_chat_completion_robust=iter_chat_completion_robust,
            extract_stream_content=lambda chunk: chunk["choices"][0]["text"],
            processing_interrupted=lambda: True,
            throw_if_processing_interrupted=throw_after_abort,
            is_interrupt_error=lambda err: isinstance(err, InterruptForTest),
        )

    assert llm.aborted.is_set()


@pytest.mark.parametrize(
    ("abort_requested", "finish_reason"),
    [(True, "stop"), (False, "abort")],
    ids=["watcher_requested_abort", "backend_reported_abort"],
)
def test_raise_if_abort_detected_raises_when_either_signal_is_set(abort_requested, finish_reason) -> None:
    checked = []

    with pytest.raises(RuntimeError, match="^Generation aborted$"):
        generation_runner._raise_if_abort_detected(
            abort_requested=abort_requested,
            resp={"choices": [{"finish_reason": finish_reason}]},
            throw_if_processing_interrupted=lambda: checked.append(True),
        )

    assert checked == [True]


def test_raise_if_abort_detected_returns_when_generation_finished_normally() -> None:
    generation_runner._raise_if_abort_detected(
        abort_requested=False,
        resp={"choices": [{"finish_reason": "stop"}]},
        throw_if_processing_interrupted=_raise_interrupt,
    )


@pytest.mark.parametrize(
    "resp",
    [None, {}, {"choices": []}, {"choices": ["text"]}, {"choices": [{}]}, {"choices": [{"finish_reason": None}]}],
    ids=["not_dict", "no_choices", "empty_choices", "choice_not_dict", "no_finish_reason", "null_finish_reason"],
)
def test_finish_reason_is_empty_when_response_has_none(resp) -> None:
    assert generation_runner._finish_reason(resp) == ""


def test_finish_reason_reads_first_choice() -> None:
    resp = {"choices": [{"finish_reason": "abort"}, {"finish_reason": "stop"}]}

    assert generation_runner._finish_reason(resp) == "abort"


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, None),
        ({"completion_tokens": None}, None),
        ({"completion_tokens": True}, None),
        ({"completion_tokens": "x"}, None),
        ({"completion_tokens": -3}, 0),
        ({"completion_tokens": 0}, 0),
        ({"completion_tokens": "5"}, 5),
    ],
    ids=["no_usage", "null", "bool", "not_number", "negative", "zero", "numeric_string"],
)
def test_usage_completion_tokens(usage, expected) -> None:
    resp = {"choices": []} if usage is None else {"choices": [], "usage": usage}

    assert generation_runner._usage_completion_tokens(resp) == expected


def test_estimate_completion_tokens_is_zero_for_empty_text() -> None:
    assert generation_runner._estimate_completion_tokens(object(), "") == 0


def test_estimate_completion_tokens_is_none_without_tokenizer() -> None:
    assert generation_runner._estimate_completion_tokens(object(), "abc") is None


def test_estimate_completion_tokens_tokenizes_bytes_without_bos() -> None:
    class BosAddingLLM:
        def tokenize(self, data, add_bos=True):
            assert isinstance(data, bytes)
            return [0] * (len(data) + (1 if add_bos else 0))

    assert generation_runner._estimate_completion_tokens(BosAddingLLM(), "abc") == 3


def test_estimate_completion_tokens_falls_back_when_add_bos_is_rejected() -> None:
    class NoBosArgumentLLM:
        def tokenize(self, data):
            return list(data)

    # "é" is two UTF-8 bytes, so the count shows the bytes were tokenized.
    assert generation_runner._estimate_completion_tokens(NoBosArgumentLLM(), "é") == 2


def test_estimate_completion_tokens_falls_back_to_text_when_bytes_are_rejected() -> None:
    class TextOnlyLLM:
        def tokenize(self, text):
            if not isinstance(text, str):
                raise TypeError("text required")
            return text.split()

    assert generation_runner._estimate_completion_tokens(TextOnlyLLM(), "a b") == 2


def test_estimate_completion_tokens_is_none_when_every_tokenize_call_fails() -> None:
    class BrokenLLM:
        def tokenize(self, *_args, **_kwargs):
            raise TypeError("broken")

    assert generation_runner._estimate_completion_tokens(BrokenLLM(), "abc") is None
