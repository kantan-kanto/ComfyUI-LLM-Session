from __future__ import annotations

import numpy as np

# Inkling 2 control token ids from the Inkling-2-Mini GGUF vocabulary.
_SPECIAL = {
    "<|message_user|>": 200000,
    "<|message_model|>": 200001,
    "<|content_text|>": 200004,
    "<|content_thinking|>": 200008,
    "<|end_message|>": 200010,
}
_WORDS = {1: "Plan", 2: " it.", 3: "Answer", 4: "Q"}


class FakeInklingLlama:
    """Holds a context like llama-cpp-python after a generation."""

    def __init__(self, token_ids, *, model_path="C:/models/Inkling-2-Mini-UD-Q4_K_XL.gguf"):
        self.model_path = model_path
        self.input_ids = np.array(list(token_ids) + [0, 0, 0], dtype=np.intc)
        self.n_tokens = len(token_ids)

    def tokenize(self, text, add_bos=False, special=False):
        assert special is True and add_bos is False
        rest = text.decode("utf-8")
        ids = []
        while rest:
            name = next(name for name in _SPECIAL if rest.startswith(name))
            ids.append(_SPECIAL[name])
            rest = rest[len(name):]
        return ids

    def detokenize(self, ids):
        return "".join(_WORDS.get(token, "") for token in ids).encode("utf-8")


_THINKING_CONTEXT = [
    200000, 4, 200010,
    200001, 200008, 1, 2, 200010,
    200001, 200004, 3, 200010,
]


def test_separate_inkling2_reasoning_keeps_only_the_answer(load_nodes_module):
    module = load_nodes_module()

    answer = module._separate_inkling2_reasoning(FakeInklingLlama(_THINKING_CONTEXT), "Plan it.Answer")

    assert answer == "Answer"


def test_separate_inkling2_reasoning_leaves_thinking_off_output_unchanged(load_nodes_module):
    module = load_nodes_module()
    llm = FakeInklingLlama([200000, 4, 200010, 200001, 200004, 3, 200010])

    assert module._separate_inkling2_reasoning(llm, "Answer") == "Answer"


def test_separate_inkling2_reasoning_leaves_other_models_unchanged(load_nodes_module):
    module = load_nodes_module()
    llm = FakeInklingLlama(_THINKING_CONTEXT, model_path="C:/models/Qwen4-35B-A3B.gguf")

    assert module._separate_inkling2_reasoning(llm, "Plan it.Answer") == "Plan it.Answer"


def test_separate_inkling2_reasoning_returns_empty_when_thinking_did_not_finish(
    load_nodes_module, capsys
):
    module = load_nodes_module()
    llm = FakeInklingLlama([200000, 4, 200010, 200001, 200008, 1, 2])

    assert module._separate_inkling2_reasoning(llm, "Plan it.") == ""
    assert "Inkling 2 stopped before answering" in capsys.readouterr().out


def test_separate_inkling2_reasoning_logs_when_answer_is_decoded_from_tokens(load_nodes_module, capsys):
    module = load_nodes_module()

    answer = module._separate_inkling2_reasoning(FakeInklingLlama(_THINKING_CONTEXT), " Plan it. Answer")

    assert answer == "Answer"
    assert "answer was decoded from the context tokens" in capsys.readouterr().out


def test_separate_inkling2_reasoning_keeps_output_when_context_tokens_are_unavailable(
    load_nodes_module, capsys
):
    module = load_nodes_module()
    llm = FakeInklingLlama(_THINKING_CONTEXT)
    llm.input_ids = None

    assert module._separate_inkling2_reasoning(llm, "Plan it.Answer") == "Plan it.Answer"
    assert "context tokens are unavailable" in capsys.readouterr().out
