"""Real-model checks of what core.kv_state assumes about llama-cpp-python.

The unit tests in test_kv_state.py use stubs, which can only show how the code
expects the backend to behave. These tests load real GGUF models and check that
the backend still behaves that way, so a llama-cpp-python update that breaks an
assumption fails here instead of silently disabling KV_cache.

They are skipped unless LLM_SESSION_TEST_MODELS lists model files, separated by
os.pathsep (";" on Windows). Use a small model, and add a hybrid model such as
Qwen3.5 to cover recurrent-state restore. Run them with `pytest -m real_model`
after prepending the llama_cpp DLL directories to PATH (see CLAUDE.md).
LLM_SESSION_TEST_N_GPU_LAYERS sets n_gpu_layers (default 0).
"""
from __future__ import annotations

import os
import warnings
from contextlib import contextmanager
from typing import Iterator, List

import pytest

from core.kv_state import (
    context_token_ids,
    prefill_prompt_prefix,
    stable_prefix_len,
    state_token_ids,
    tokenize_completion_prompt,
    try_restore_kv_state,
)

pytestmark = pytest.mark.real_model

_MODEL_PATHS = [
    path for path in os.environ.get("LLM_SESSION_TEST_MODELS", "").split(os.pathsep) if path.strip()
]

# Evaluating the prompt in one batch or in two (prefix, then the rest) changes
# the order of floating-point sums, so next-token probabilities can differ
# slightly. A restored state must not add any difference beyond that.
_PROBABILITY_TOLERANCE = 1e-2
_COMPARED_TEXT_TOKENS = 8

_SYSTEM_PROMPT = "You are a helpful assistant. " + " ".join(
    f"Rule {i}: answer briefly and stay on topic." for i in range(30)
)
_MESSAGES = [
    {"role": "system", "content": _SYSTEM_PROMPT},
    {"role": "user", "content": "Name a fruit."},
]
_OTHER_MESSAGES = [{"role": "user", "content": "Describe the sea in one sentence."}]
_CONTINUATION = [
    {"role": "assistant", "content": "…"},
    {"role": "user", "content": "…"},
]


def _model_params():
    if not _MODEL_PATHS:
        return [
            pytest.param(
                None,
                id="no-model",
                marks=pytest.mark.skip(
                    reason="Set LLM_SESSION_TEST_MODELS to GGUF model paths to run real-model tests"
                ),
            )
        ]
    return [pytest.param(path, id=os.path.basename(path)) for path in _MODEL_PATHS]


@pytest.fixture(scope="module", params=_model_params())
def real_model(request):
    path = request.param
    if not os.path.isfile(path):
        pytest.fail(f"LLM_SESSION_TEST_MODELS lists a missing file: {path}")
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter

    llm = Llama(
        model_path=path,
        n_ctx=2048,
        n_gpu_layers=int(os.environ.get("LLM_SESSION_TEST_N_GPU_LAYERS", "0")),
        verbose=False,
    )
    template = llm.metadata.get("tokenizer.chat_template")
    if not template:
        pytest.skip(f"{os.path.basename(path)} has no embedded chat template")
    formatter = Jinja2ChatFormatter(template=template, eos_token="", bos_token="")

    def render(messages) -> str:
        return formatter(messages=messages).prompt

    yield llm, render
    llm.close()


@contextmanager
def _count_evaluated_tokens(llm) -> Iterator[List[int]]:
    """Record how many tokens each Llama.eval call evaluates."""
    counts: List[int] = []
    original_eval = llm.eval

    def counting_eval(tokens, *args, **kwargs):
        counts.append(len(tokens))
        return original_eval(tokens, *args, **kwargs)

    llm.eval = counting_eval
    try:
        yield counts
    finally:
        del llm.eval


def _next_token_logits(llm, prompt_tokens):
    import numpy as np
    from llama_cpp import LogitsProcessorList

    captured = []

    def capture(_input_ids, scores):
        captured.append(np.array(scores, dtype=np.float32, copy=True))
        return scores

    llm.create_completion(
        list(prompt_tokens),
        max_tokens=1,
        temperature=0.0,
        logits_processor=LogitsProcessorList([capture]),
    )
    return captured[0]


def _completion_text(llm, prompt_tokens) -> str:
    result = llm.create_completion(list(prompt_tokens), max_tokens=_COMPARED_TEXT_TOKENS, temperature=0.0)
    return result["choices"][0]["text"]


def _softmax(logits):
    import numpy as np

    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def _prompt_and_prefix(llm, render):
    prompt_tokens = tokenize_completion_prompt(llm, render(_MESSAGES))
    continuation_tokens = tokenize_completion_prompt(llm, render(_MESSAGES + _CONTINUATION))
    return prompt_tokens, stable_prefix_len(prompt_tokens, continuation_tokens)


def _evaluate_other_prompt(llm, render) -> None:
    llm.create_completion(
        tokenize_completion_prompt(llm, render(_OTHER_MESSAGES)), max_tokens=1, temperature=0.0
    )


def _save_prefix_state_then_run_other_prompt(llm, render):
    prompt_tokens, prefix_len = _prompt_and_prefix(llm, render)
    llm.reset()
    prefill_prompt_prefix(llm, prompt_tokens, prefix_len)
    state = llm.save_state()
    _evaluate_other_prompt(llm, render)
    return prompt_tokens, prefix_len, state


def test_tokenize_completion_prompt_matches_tokens_create_completion_evaluates(real_model) -> None:
    llm, render = real_model
    prompt = render(_MESSAGES)
    prompt_tokens = tokenize_completion_prompt(llm, prompt)

    llm.reset()
    llm.create_completion(prompt, max_tokens=1, temperature=0.0)

    assert context_token_ids(llm)[: len(prompt_tokens)] == prompt_tokens


def test_stable_prefix_ends_before_generation_prompt(real_model) -> None:
    llm, render = real_model
    prompt_tokens, prefix_len = _prompt_and_prefix(llm, render)

    assert 0 < prefix_len < len(prompt_tokens)


def test_prefill_prompt_prefix_stops_context_at_prefix(real_model) -> None:
    llm, render = real_model
    prompt_tokens, prefix_len = _prompt_and_prefix(llm, render)
    _evaluate_other_prompt(llm, render)

    prefill_prompt_prefix(llm, prompt_tokens, prefix_len)

    assert context_token_ids(llm) == prompt_tokens[:prefix_len]


def test_saved_state_exposes_prompt_tokens(real_model) -> None:
    llm, render = real_model
    prompt_tokens, prefix_len = _prompt_and_prefix(llm, render)
    llm.reset()
    prefill_prompt_prefix(llm, prompt_tokens, prefix_len)

    state = llm.save_state()

    assert state_token_ids(state) == prompt_tokens[:prefix_len]


def test_try_restore_kv_state_loads_prefix_state_after_another_prompt_ran(real_model) -> None:
    llm, render = real_model
    prompt_tokens, prefix_len, state = _save_prefix_state_then_run_other_prompt(llm, render)
    cleared = []

    try_restore_kv_state(
        session_id="sid",
        signature="sig",
        llm=llm,
        mem_kv_state={"sid": {"signature": "sig", "state": state}},
        log_prefix="[real-model]",
        log_level="minimal",
        model_path="model.gguf",
        n_ctx=2048,
        n_gpu_layers=0,
        clear_kv_state_for_session=cleared.append,
        is_state_data_mismatch_error=lambda _e: False,
        invalidate_cache=lambda _llm, _remove_disk: None,
        kv_state_debug_info=lambda _state: "",
        include_error_in_invalidate_message=True,
        prompt_tokens=prompt_tokens,
    )

    assert cleared == []
    assert context_token_ids(llm) == prompt_tokens[:prefix_len]


def test_restored_prefix_state_skips_prefix_evaluation(real_model) -> None:
    llm, render = real_model
    prompt_tokens, prefix_len, state = _save_prefix_state_then_run_other_prompt(llm, render)
    llm.load_state(state)

    with _count_evaluated_tokens(llm) as counts:
        _next_token_logits(llm, prompt_tokens)

    assert sum(counts) == len(prompt_tokens) - prefix_len


def test_restored_prefix_state_matches_same_split_without_restore(real_model) -> None:
    import numpy as np

    llm, render = real_model
    prompt_tokens, prefix_len, state = _save_prefix_state_then_run_other_prompt(llm, render)
    llm.load_state(state)
    restored = _next_token_logits(llm, prompt_tokens)

    llm.reset()
    prefill_prompt_prefix(llm, prompt_tokens, prefix_len)
    same_split = _next_token_logits(llm, prompt_tokens)

    assert np.array_equal(restored, same_split)


def test_restored_prefix_state_matches_full_evaluation_within_tolerance(real_model) -> None:
    import numpy as np

    llm, render = real_model
    prompt_tokens, _prefix_len, state = _save_prefix_state_then_run_other_prompt(llm, render)
    llm.load_state(state)
    restored = _next_token_logits(llm, prompt_tokens)
    restored_text = _completion_text(llm, prompt_tokens)

    llm.reset()
    full = _next_token_logits(llm, prompt_tokens)
    llm.reset()
    full_text = _completion_text(llm, prompt_tokens)

    restored_probs, full_probs = _softmax(restored), _softmax(full)
    assert float(np.max(np.abs(restored_probs - full_probs))) < _PROBABILITY_TOLERANCE
    top_two = np.sort(full_probs)[-2:]
    if top_two[1] - top_two[0] > 2 * _PROBABILITY_TOLERANCE:
        assert int(restored.argmax()) == int(full.argmax())
    if restored_text != full_text:
        warnings.warn(
            f"Greedy text differs between restored and full evaluation: "
            f"{restored_text!r} vs {full_text!r}. Small numeric differences can change "
            f"a near-tied token; check the probabilities before treating this as a bug."
        )
