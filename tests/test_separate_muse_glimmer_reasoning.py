from __future__ import annotations

import types

_MODEL_PATH = "C:/models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
# Output after a prompt that ended at "<|start|>assistant"; <|eom|> decodes to no text.
_THINKING_OUTPUT = " to=self<|message|>Plan it.<|start|>assistant to=user<|message|>Answer"


def _llm(model_path=_MODEL_PATH):
    return types.SimpleNamespace(model_path=model_path)


def test_separate_model_reasoning_keeps_only_the_muse_glimmer_answer(load_nodes_module):
    module = load_nodes_module()

    assert module._separate_model_reasoning(_llm(), _THINKING_OUTPUT) == "Answer"


def test_separate_model_reasoning_leaves_muse_glimmer_thinking_off_output_unchanged(load_nodes_module):
    module = load_nodes_module()

    assert module._separate_model_reasoning(_llm(), "Answer") == "Answer"


def test_separate_model_reasoning_returns_empty_when_muse_glimmer_thinking_did_not_finish(
    load_nodes_module, capsys
):
    module = load_nodes_module()

    assert module._separate_model_reasoning(_llm(), " to=self<|message|>Plan it.") == ""
    assert "Muse Glimmer stopped before answering" in capsys.readouterr().out


def test_separate_model_reasoning_leaves_other_models_unchanged(load_nodes_module):
    module = load_nodes_module()
    llm = _llm("C:/models/Qwen4-35B-A3B.gguf")

    assert module._separate_model_reasoning(llm, _THINKING_OUTPUT) == _THINKING_OUTPUT


def test_separate_model_reasoning_sends_inkling2_to_its_token_split(load_nodes_module, monkeypatch):
    module = load_nodes_module()
    calls = []

    def fake_split(llm, text):
        calls.append((llm, text))
        return "answer"

    monkeypatch.setattr(module, "_separate_inkling2_reasoning", fake_split)
    llm = _llm("C:/models/Inkling-2-Mini-UD-Q4_K_XL.gguf")

    assert module._separate_model_reasoning(llm, "text") == "answer"
    assert calls == [(llm, "text")]
