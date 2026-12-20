from __future__ import annotations

import os

import pytest


@pytest.mark.parametrize(
    ("effort", "expected_prefix"),
    [
        ("xhigh", "Reasoning effort is set to xhigh."),
        ("low", "Reasoning effort is set to low."),
    ],
)
def test_qwen38_reasoning_effort_prefixes_original_system_prompt(
    load_nodes_module, effort, expected_prefix
):
    module = load_nodes_module()

    effective = module._build_effective_system_prompt(
        model_path="C:/models/Qwen3.8-27B.gguf",
        system_prompt="User system rules.",
        enable_thinking=True,
        reasoning_effort=effort,
    )

    assert effective.startswith(expected_prefix)
    assert effective.endswith("\n\nUser system rules.")


@pytest.mark.parametrize(
    ("model_path", "enable_thinking", "effort"),
    [
        ("C:/models/Qwen3.8-27B.gguf", True, "medium"),
        ("C:/models/Qwen3.8-27B.gguf", False, "xhigh"),
        ("C:/models/Qwen3.5-27B.gguf", True, "xhigh"),
        ("C:/models/Qwen3.6-27B.gguf", True, "low"),
    ],
)
def test_reasoning_effort_does_not_change_other_prompt_modes(
    load_nodes_module, model_path, enable_thinking, effort
):
    module = load_nodes_module()

    assert module._build_effective_system_prompt(
        model_path=model_path,
        system_prompt="User system rules.",
        enable_thinking=enable_thinking,
        reasoning_effort=effort,
    ) == "User system rules."


def test_qwen38_text_builder_consumes_enable_thinking_false(load_nodes_module):
    module = load_nodes_module()
    messages = [
        {"role": "system", "content": "System rules."},
        {"role": "user", "content": "Hello"},
    ]

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/Qwen3.8-27B-Q4_K_M.gguf",
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=messages,
        text_chat_builder_overrides={"qwen3.8": {"enable_thinking": False}},
    )

    assert request is not None
    assert request["model_family"] == "qwen3.8"
    assert request["config"]["enable_thinking"] is False
    assert "<|im_start|>system\nSystem rules.<|im_end|>" in request["prompt"]
    assert "<|im_start|>user\nHello<|im_end|>" in request["prompt"]
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert request["stop"] == ["<|im_end|>", "<|endoftext|>"]


def test_qwen38_text_builder_consumes_enable_thinking_true(load_nodes_module):
    module = load_nodes_module()

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/Qwen-3.8-27B-Q4_K_M.gguf",
        mmproj_path="",
        messages=[{"role": "user", "content": "Think if needed."}],
        text_chat_builder_overrides={"qwen3.8": {"enable_thinking": True}},
    )

    assert request is not None
    assert request["model_family"] == "qwen3.8"
    assert request["config"]["enable_thinking"] is True
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert "</think>" not in request["prompt"]


def test_qwen38_summary_forced_override_wins_over_request_override(load_nodes_module):
    module = load_nodes_module()

    overrides = module._merge_text_chat_builder_overrides(
        model_path="C:/models/LLM/Qwen3_8-27B-Q4_K_M.gguf",
        base_overrides={"qwen3.8": {"enable_thinking": True}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/Qwen3_8-27B-Q4_K_M.gguf",
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides == {"qwen3.8": {"enable_thinking": False}}
    assert request is not None
    assert request["config"]["enable_thinking"] is False
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


_QWEN4_MODEL_PATH = "C:/models/LLM/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
_QWEN4_MESSAGES = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": "U2"},
]


# Expected prompts are the Qwen4 GGUF chat template rendered with llama-cpp-python's
# Jinja environment for the same messages.
@pytest.mark.parametrize(
    ("builder_overrides", "expected_effort", "expected_tail"),
    [
        (None, "off", "<think></think>"),
        ({"qwen4": {"enable_thinking": False, "reasoning_effort": "xhigh"}}, "off", "<think></think>"),
        ({"qwen4": {"enable_thinking": True}}, "high", "<think>"),
        ({"qwen4": {"enable_thinking": True, "reasoning_effort": "low"}}, "low", "<think>"),
    ],
)
def test_qwen4_text_builder_matches_embedded_template(
    load_nodes_module, builder_overrides, expected_effort, expected_tail
):
    module = load_nodes_module()

    request = module._build_text_chat_request(
        model_path=_QWEN4_MODEL_PATH,
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=_QWEN4_MESSAGES,
        text_chat_builder_overrides=builder_overrides,
    )

    assert request is not None
    assert request["model_family"] == "qwen4"
    assert request["prompt"] == (
        f"<|im_start|>system\nReasoning effort is set to {expected_effort}.<|im_end|>\n"
        "<|im_start|>system\nSYS<|im_end|>\n"
        "<|im_start|>user\nU1<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>A1<|im_end|>\n"
        "<|im_start|>user\nU2<|im_end|>\n"
        f"<|im_start|>assistant\n{expected_tail}"
    )
    assert request["stop"] == ["<|im_end|>", "<|endoftext|>"]


_INKLING2_MODEL_PATH = "C:/models/LLM/Inkling-2-Mini-UD-Q4_K_XL.gguf"
_INKLING2_EFFORT = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"


# Expected prompts are the Inkling-2-Mini GGUF chat template rendered with
# llama-cpp-python's Jinja environment at reasoning_effort="none", followed by
# the answer header that _INKLING2_GENERATION_PROMPT appends.
@pytest.mark.parametrize(
    ("messages", "expected_prompt"),
    [
        (
            _QWEN4_MESSAGES,
            "<|message_system|><|content_text|>SYS<|end_message|>"
            + _INKLING2_EFFORT
            + "<|message_user|><|content_text|>U1<|end_message|>"
            "<|message_model|><|content_text|>A1<|end_message|><|content_model_end_sampling|>"
            "<|message_user|><|content_text|>U2<|end_message|>"
            "<|message_model|><|content_text|>",
        ),
        (
            [{"role": "user", "content": [{"type": "text", "text": "U1"}]}],
            _INKLING2_EFFORT
            + "<|message_user|><|content_text|>U1<|end_message|>"
            "<|message_model|><|content_text|>",
        ),
        (
            [{"role": "system", "content": "SYS"}],
            "<|message_system|><|content_text|>SYS<|end_message|>"
            + _INKLING2_EFFORT
            + "<|message_model|><|content_text|>",
        ),
    ],
)
def test_inkling2_text_builder_matches_embedded_template_with_answer_header(
    load_nodes_module, messages, expected_prompt
):
    module = load_nodes_module()

    request = module._build_text_chat_request(
        model_path=_INKLING2_MODEL_PATH,
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=messages,
        text_chat_builder_overrides=None,
    )

    assert request is not None
    assert request["model_family"] == "inkling2"
    assert request["prompt"] == expected_prompt
    # Control tokens end the turn; generation stops at the EOS token instead.
    assert request["stop"] == []


# Levels are those the Inkling 2 template prints for each effort name.
@pytest.mark.parametrize(
    ("builder_overrides", "expected_level"),
    [
        ({"inkling2": {"enable_thinking": True}}, "0.9"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "minimal"}}, "0.1"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "low"}}, "0.2"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "medium"}}, "0.7"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "xhigh"}}, "0.99"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "max"}}, "0.99"),
        ({"inkling2": {"enable_thinking": True, "reasoning_effort": "none"}}, "0.9"),
    ],
)
def test_inkling2_text_builder_with_thinking_ends_after_the_messages(
    load_nodes_module, builder_overrides, expected_level
):
    module = load_nodes_module()

    request = module._build_text_chat_request(
        model_path=_INKLING2_MODEL_PATH,
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=_QWEN4_MESSAGES,
        text_chat_builder_overrides=builder_overrides,
    )

    # The template adds no assistant header; the model writes it and thinks first.
    assert request is not None
    assert request["prompt"] == (
        "<|message_system|><|content_text|>SYS<|end_message|>"
        f"<|message_system|><|content_text|>Thinking effort level: {expected_level}<|end_message|>"
        "<|message_user|><|content_text|>U1<|end_message|>"
        "<|message_model|><|content_text|>A1<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_text|>U2<|end_message|>"
    )


def test_inkling2_summary_forced_override_turns_thinking_off(load_nodes_module):
    module = load_nodes_module()

    overrides = module._merge_text_chat_builder_overrides(
        model_path=_INKLING2_MODEL_PATH,
        base_overrides={"inkling2": {"enable_thinking": True, "reasoning_effort": "max"}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path=_INKLING2_MODEL_PATH,
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides["inkling2"]["enable_thinking"] is False
    assert request is not None
    assert request["prompt"] == (
        _INKLING2_EFFORT
        + "<|message_user|><|content_text|>Summarize.<|end_message|>"
        "<|message_model|><|content_text|>"
    )


# A reduced Muse Glimmer GGUF template: BOS, the effort table that rejects other
# values, string or part content, a {% generation %} block for answers, and a
# generation prompt that stops at "<|start|>assistant", as in the real template.
_MUSE_GLIMMER_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- set effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
    "{%- if reasoning_effort not in effort_map -%}"
    "{{- raise_exception('Unsupported reasoning_effort') -}}"
    "{%- endif -%}"
    "{%- macro render_content(content) -%}"
    "{%- if content is string -%}{{- content | replace('<|', '< |') -}}"
    "{%- else -%}{%- for part in content -%}{{- part['text'] -}}{%- endfor -%}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "<|start|>system<|message|>Reasoning strength: {{ effort_map[reasoning_effort] }}.<|eot|>"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'assistant' -%}"
    "{%- generation %}"
    "{{- '<|start|>assistant to=user<|message|>' + render_content(message['content']) + '<|eot|>' -}}"
    "{%- endgeneration %}"
    "{%- else -%}"
    "{{- '<|start|>' + message['role'] + '<|message|>' + render_content(message['content']) + '<|eot|>' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}"
)


@pytest.fixture
def muse_glimmer_model(load_nodes_module, monkeypatch, tmp_path):
    module = load_nodes_module()
    model_path = tmp_path / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    model_path.write_bytes(b"GGUF")
    read_paths = []

    def fake_read(path):
        read_paths.append(path)
        return _MUSE_GLIMMER_TEMPLATE

    monkeypatch.setattr(module, "read_gguf_chat_template", fake_read)
    monkeypatch.setattr(module, "_GGUF_TEXT_FORMATTERS", {})
    return module, str(model_path), read_paths


_MUSE_GLIMMER_MESSAGES = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "U1 <|x|>"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": [{"type": "text", "text": "U2"}]},
]
_MUSE_GLIMMER_TURNS = (
    "<|start|>system<|message|>SYS<|eot|>"
    "<|start|>user<|message|>U1 < |x|><|eot|>"
    "<|start|>assistant to=user<|message|>A1<|eot|>"
    "<|start|>user<|message|>U2<|eot|>"
    "<|start|>assistant"
)


@pytest.mark.parametrize(
    ("builder_overrides", "expected_prompt"),
    [
        # Thinking off: the template has no "off" effort, so it gets "low", and the
        # answer recipient written after the generation prompt leaves it unused.
        (
            None,
            "<|start|>system<|message|>Reasoning strength: 8.<|eot|>"
            + _MUSE_GLIMMER_TURNS
            + " to=user<|message|>",
        ),
        # Thinking on: the prompt ends where the template ends; the model picks the recipient.
        (
            {"muse-glimmer": {"enable_thinking": True}},
            "<|start|>system<|message|>Reasoning strength: 32.<|eot|>" + _MUSE_GLIMMER_TURNS,
        ),
        (
            {"muse-glimmer": {"enable_thinking": True, "reasoning_effort": "xhigh"}},
            "<|start|>system<|message|>Reasoning strength: 512.<|eot|>" + _MUSE_GLIMMER_TURNS,
        ),
    ],
)
def test_muse_glimmer_text_builder_renders_gguf_template_for_the_thinking_setting(
    muse_glimmer_model, builder_overrides, expected_prompt
):
    module, model_path, _ = muse_glimmer_model

    request = module._build_text_chat_request(
        model_path=model_path,
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=_MUSE_GLIMMER_MESSAGES,
        text_chat_builder_overrides=builder_overrides,
    )

    assert request is not None
    assert request["model_family"] == "muse-glimmer"
    # No BOS text: create_completion adds the BOS token itself.
    assert request["prompt"] == expected_prompt
    # The answer ends with <|eot|>, an end-of-generation token.
    assert request["stop"] == []


def test_muse_glimmer_summary_forced_override_turns_thinking_off(muse_glimmer_model):
    module, model_path, _ = muse_glimmer_model

    overrides = module._merge_text_chat_builder_overrides(
        model_path=model_path,
        base_overrides={"muse-glimmer": {"enable_thinking": True, "reasoning_effort": "xhigh"}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path=model_path,
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides["muse-glimmer"]["enable_thinking"] is False
    assert request["prompt"].endswith("<|start|>assistant to=user<|message|>")


def test_muse_glimmer_text_prompt_of_next_turn_extends_the_answered_prompt(muse_glimmer_model):
    module, model_path, _ = muse_glimmer_model
    first_turn = [{"role": "user", "content": "U1"}]

    first = module._build_text_chat_request(model_path, None, first_turn)
    second = module._build_text_chat_request(
        model_path,
        None,
        first_turn + [{"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}],
    )

    # The saved KV state of the first turn stays a prefix of the second prompt.
    assert second["prompt"].startswith(first["prompt"] + "A1<|eot|>")


def test_muse_glimmer_text_builder_reads_the_gguf_template_once_per_file_version(muse_glimmer_model):
    module, model_path, read_paths = muse_glimmer_model
    messages = [{"role": "user", "content": "U1"}]

    module._build_text_chat_request(model_path, None, messages)
    module._build_text_chat_request(model_path, None, messages)
    assert read_paths == [model_path]

    with open(model_path, "ab") as f:
        f.write(b"changed")
    module._build_text_chat_request(model_path, None, messages)
    assert read_paths == [model_path, model_path]


def test_qwen4_summary_forced_override_turns_thinking_off(load_nodes_module):
    module = load_nodes_module()

    overrides = module._merge_text_chat_builder_overrides(
        model_path=_QWEN4_MODEL_PATH,
        base_overrides={"qwen4": {"enable_thinking": True, "reasoning_effort": "xhigh"}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path=_QWEN4_MODEL_PATH,
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides["qwen4"]["enable_thinking"] is False
    assert request is not None
    assert request["prompt"].startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    assert request["prompt"].endswith("<|im_start|>assistant\n<think></think>")


def test_reasoning_effort_does_not_prefix_qwen4_system_prompt(load_nodes_module):
    module = load_nodes_module()

    # Qwen4 effort lives in its chat template, not in the node-owned Qwen3.8 policy.
    assert module._build_effective_system_prompt(
        model_path=_QWEN4_MODEL_PATH,
        system_prompt="User system rules.",
        enable_thinking=True,
        reasoning_effort="xhigh",
    ) == "User system rules."



# A reduced Gemma 4 GGUF template: BOS, a system turn that starts with <|think|>
# when thinking is on, <|turn>role ... <turn|> turns with assistant as "model",
# and a generation prompt that, in the 12B/26B-A4B/31B templates, ends with an
# empty thought channel when thinking is off. The E2B/E4B templates leave it out.
_GEMMA4_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- set thinking = enable_thinking is defined and enable_thinking -%}"
    "{%- set loop_messages = messages -%}"
    "{%- if thinking or messages[0]['role'] == 'system' -%}"
    "{{- '<|turn>system\\n' -}}"
    "{%- if thinking -%}{{- '<|think|>\\n' -}}{%- endif -%}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "{{- messages[0]['content'] | trim -}}"
    "{%- set loop_messages = messages[1:] -%}"
    "{%- endif -%}"
    "{{- '<turn|>\\n' -}}"
    "{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "{%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}"
    "{{- '<|turn>' + role + '\\n' + message['content'] | trim + '<turn|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}"
    "@EMPTY_CHANNEL@"
    "{%- endif -%}"
)
_GEMMA4_EMPTY_THOUGHT_CHANNEL = "{%- if not thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}"
_GEMMA4_TEMPLATES = {
    "gemma-4-26B-A4B-it-Q4_0.gguf": _GEMMA4_TEMPLATE.replace("@EMPTY_CHANNEL@", _GEMMA4_EMPTY_THOUGHT_CHANNEL),
    "gemma-4-E4B-it-Q8_0.gguf": _GEMMA4_TEMPLATE.replace("@EMPTY_CHANNEL@", ""),
}


@pytest.fixture
def gemma4_model(load_nodes_module, monkeypatch, tmp_path):
    module = load_nodes_module()
    for name in _GEMMA4_TEMPLATES:
        (tmp_path / name).write_bytes(b"GGUF")

    def fake_read(path):
        return _GEMMA4_TEMPLATES[os.path.basename(path)]

    monkeypatch.setattr(module, "read_gguf_chat_template", fake_read)
    monkeypatch.setattr(module, "_GGUF_TEXT_FORMATTERS", {})
    return module, tmp_path


_GEMMA4_MESSAGES = [
    {"role": "system", "content": "Rule A."},
    {"role": "system", "content": "Rule B."},
    {"role": "user", "content": "U1"},
    {"role": "assistant", "content": "A1"},
    {"role": "user", "content": [{"type": "text", "text": "U2"}]},
]
_GEMMA4_TURNS = "<|turn>user\nU1<turn|>\n<|turn>model\nA1<turn|>\n<|turn>user\nU2<turn|>\n<|turn>model\n"


@pytest.mark.parametrize(
    ("model_name", "enable_thinking", "expected_prompt"),
    [
        (
            "gemma-4-26B-A4B-it-Q4_0.gguf",
            False,
            "<|turn>system\nRule A.\n\nRule B.<turn|>\n" + _GEMMA4_TURNS + "<|channel>thought\n<channel|>",
        ),
        (
            "gemma-4-26B-A4B-it-Q4_0.gguf",
            True,
            "<|turn>system\n<|think|>\nRule A.\n\nRule B.<turn|>\n" + _GEMMA4_TURNS,
        ),
        (
            "gemma-4-E4B-it-Q8_0.gguf",
            False,
            "<|turn>system\nRule A.\n\nRule B.<turn|>\n" + _GEMMA4_TURNS,
        ),
        (
            "gemma-4-E4B-it-Q8_0.gguf",
            True,
            "<|turn>system\n<|think|>\nRule A.\n\nRule B.<turn|>\n" + _GEMMA4_TURNS,
        ),
    ],
)
def test_gemma4_text_prompt_follows_gguf_template_instead_of_gemma3_turn_markers(
    gemma4_model, model_name, enable_thinking, expected_prompt
):
    module, model_dir = gemma4_model

    request = module._build_text_chat_request(
        model_path=str(model_dir / model_name),
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=_GEMMA4_MESSAGES,
        text_chat_builder_overrides={"gemma4": {"enable_thinking": enable_thinking}},
    )

    assert request is not None
    assert request["model_family"] == "gemma4"
    assert request["config"]["enable_thinking"] is enable_thinking
    # No BOS text: create_completion adds the BOS token itself.
    assert request["prompt"] == expected_prompt
    assert "<start_of_turn>" not in request["prompt"]
    # <turn|> and <eos> are end-of-generation tokens.
    assert request["stop"] == []


def test_gemma4_text_prompt_without_system_message_starts_with_the_user_turn(gemma4_model):
    module, model_dir = gemma4_model

    request = module._build_text_chat_request(
        model_path=str(model_dir / "gemma-4-E4B-it-Q8_0.gguf"),
        mmproj_path=None,
        messages=[{"role": "system", "content": "  "}, {"role": "user", "content": "Hello"}],
    )

    assert request["prompt"] == "<|turn>user\nHello<turn|>\n<|turn>model\n"


def test_gemma4_summary_forced_override_wins_over_request_override(gemma4_model):
    module, model_dir = gemma4_model
    model_path = str(model_dir / "gemma-4-26B-A4B-it-Q4_0.gguf")

    overrides = module._merge_text_chat_builder_overrides(
        model_path=model_path,
        base_overrides={"gemma4": {"enable_thinking": True}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path=model_path,
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides == {"gemma4": {"enable_thinking": False}}
    assert request is not None
    assert request["config"]["enable_thinking"] is False
    assert request["prompt"] == "<|turn>user\nSummarize.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def test_minicpm_v46_text_builder_consumes_enable_thinking_false(load_nodes_module):
    module = load_nodes_module()
    messages = [
        {"role": "system", "content": "System rules."},
        {"role": "user", "content": "Hello"},
    ]

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/MiniCPM-V-4.6.gguf",
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        messages=messages,
        text_chat_builder_overrides={"minicpm-v-4.6": {"enable_thinking": False}},
    )

    assert request is not None
    assert request["model_family"] == "minicpm-v-4.6"
    assert request["config"]["enable_thinking"] is False
    assert "<|im_start|>system\nSystem rules.<|im_end|>" in request["prompt"]
    assert "<|im_start|>user\nHello<|im_end|>" in request["prompt"]
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert request["stop"] == ["<|endoftext|>", "<|im_end|>"]


def test_minicpm_v46_text_builder_consumes_enable_thinking_true(load_nodes_module):
    module = load_nodes_module()
    messages = [{"role": "user", "content": "Think if needed."}]

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/MiniCPMV46.gguf",
        mmproj_path="",
        messages=messages,
        text_chat_builder_overrides={"minicpm-v-4.6": {"enable_thinking": True}},
    )

    assert request is not None
    assert request["config"]["enable_thinking"] is True
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert "</think>" not in request["prompt"]


def test_minicpm_v46_summary_forced_override_wins_over_request_override(load_nodes_module):
    module = load_nodes_module()

    overrides = module._merge_text_chat_builder_overrides(
        model_path="C:/models/LLM/minicpm-v-4_6.gguf",
        base_overrides={"minicpm-v-4.6": {"enable_thinking": True}},
        forced_overrides_map=module.SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP,
    )

    request = module._build_text_chat_request(
        model_path="C:/models/LLM/minicpm-v-4_6.gguf",
        mmproj_path=None,
        messages=[{"role": "user", "content": "Summarize."}],
        text_chat_builder_overrides=overrides,
    )

    assert overrides == {"minicpm-v-4.6": {"enable_thinking": False}}
    assert request is not None
    assert request["config"]["enable_thinking"] is False
    assert request["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.parametrize(
    ("model_path", "mmproj_path", "media_used", "expected"),
    [
        # Qwen3.8 keeps recording its configured value.
        ("C:/models/Qwen3.8-27B.gguf", None, False, "low"),
        # Families without a reasoning effort record nothing.
        ("C:/models/gemma-4-31b.gguf", None, False, None),
        ("C:/models/Qwen3.5-27B.gguf", None, False, None),
        # Qwen4 text-only turns use the text-builder settings.
        (_QWEN4_MODEL_PATH, None, False, "off"),
        (_QWEN4_MODEL_PATH, "(Not required)", False, "off"),
        # Qwen4 Vision turns use the chat-handler settings.
        (_QWEN4_MODEL_PATH, None, True, "xhigh"),
        (_QWEN4_MODEL_PATH, "C:/models/LLM/qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf", False, "xhigh"),
    ],
)
def test_recorded_reasoning_effort_matches_the_effort_the_model_used(
    load_nodes_module, model_path, mmproj_path, media_used, expected
):
    module = load_nodes_module()

    recorded = module._resolve_recorded_reasoning_effort(
        model_path=model_path,
        mmproj_path=mmproj_path,
        media_used=media_used,
        reasoning_effort="low",
        chat_handler_overrides={"qwen4": {"enable_thinking": True, "reasoning_effort": "xhigh"}},
        text_chat_builder_overrides={"qwen4": {"enable_thinking": False, "reasoning_effort": "xhigh"}},
    )

    assert recorded == expected


def test_recorded_qwen4_reasoning_effort_defaults_to_off_without_overrides(load_nodes_module):
    module = load_nodes_module()

    assert module._resolve_recorded_reasoning_effort(
        model_path=_QWEN4_MODEL_PATH,
        mmproj_path=None,
        media_used=False,
        reasoning_effort="medium",
        chat_handler_overrides=None,
        text_chat_builder_overrides=None,
    ) == "off"


@pytest.mark.parametrize(
    ("mmproj_path", "media_used", "expected"),
    [
        # Text-only turns use the text-builder settings.
        (None, False, "none"),
        # Vision turns use the chat-handler settings.
        (None, True, "medium"),
        ("C:/models/LLM/mmproj-Inkling-2-Mini-BF16.gguf", False, "medium"),
    ],
)
def test_recorded_inkling2_reasoning_effort_matches_the_template_effort(
    load_nodes_module, mmproj_path, media_used, expected
):
    module = load_nodes_module()

    recorded = module._resolve_recorded_reasoning_effort(
        model_path=_INKLING2_MODEL_PATH,
        mmproj_path=mmproj_path,
        media_used=media_used,
        reasoning_effort="low",
        chat_handler_overrides={"inkling2": {"enable_thinking": True, "reasoning_effort": "medium"}},
        text_chat_builder_overrides={"inkling2": {"enable_thinking": False, "reasoning_effort": "medium"}},
    )

    assert recorded == expected


@pytest.mark.parametrize(
    ("mmproj_path", "media_used", "expected"),
    [
        # Text-only turns use the text-builder settings. With thinking off the
        # template receives "low", unused, so "off" is recorded.
        (None, False, "off"),
        # Vision turns use the chat-handler settings.
        (None, True, "high"),
        ("C:/models/LLM/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", False, "high"),
    ],
)
def test_recorded_muse_glimmer_reasoning_effort_is_off_without_thinking(
    load_nodes_module, mmproj_path, media_used, expected
):
    module = load_nodes_module()

    recorded = module._resolve_recorded_reasoning_effort(
        model_path="C:/models/LLM/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        mmproj_path=mmproj_path,
        media_used=media_used,
        reasoning_effort="low",
        chat_handler_overrides={"muse-glimmer": {"enable_thinking": True, "reasoning_effort": "high"}},
        text_chat_builder_overrides={"muse-glimmer": {"enable_thinking": False, "reasoning_effort": "high"}},
    )

    assert recorded == expected


def test_turn_execution_dependencies_inject_recorded_reasoning_effort_resolver(load_nodes_module):
    module = load_nodes_module()

    deps = module._build_turn_execution_dependencies()

    assert deps["resolve_recorded_reasoning_effort"] is module._resolve_recorded_reasoning_effort


def test_turn_execution_dependencies_inject_model_reasoning_separator(load_nodes_module):
    module = load_nodes_module()

    deps = module._build_turn_execution_dependencies()

    assert deps["separate_token_reasoning"] is module._separate_model_reasoning
