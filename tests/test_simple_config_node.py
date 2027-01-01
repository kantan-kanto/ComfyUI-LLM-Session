from __future__ import annotations

import json

import pytest


def _capture_call(module, monkeypatch, class_name, method_name):
    calls = []

    def _fake(self, **kwargs):
        calls.append(kwargs)
        return ("ok",)

    monkeypatch.setattr(getattr(module, class_name), method_name, _fake)
    return calls


def _write_config(tmp_path, config):
    path = tmp_path / "file.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def _run_session_chat(module, **kwargs):
    return module.LLMSessionChatSimpleNode().chat_stream(
        user_text="hi",
        session_id="s",
        model="dummy.gguf",
        mmproj=module._MMPROJ_NOT_REQUIRED,
        history_dir="",
        **kwargs,
    )


def _run_dialogue_cycle(module, **kwargs):
    return module.LLMDialogueCycleSimpleNode().chat_cycle_simple(
        initial_user_text="hi",
        system="",
        systemA="",
        systemB="",
        session_id="s",
        cycles=1,
        modelA="a.gguf",
        modelB="b.gguf",
        history_dir="",
        **kwargs,
    )


_SIMPLE_NODES = pytest.mark.parametrize(
    ("full_class", "full_method", "run"),
    [
        ("LLMSessionChatNode", "chat_stream", _run_session_chat),
        ("LLMDialogueCycleNode", "chat_cycle", _run_dialogue_cycle),
    ],
)


@_SIMPLE_NODES
def test_connected_config_replaces_config_path_file(
    load_nodes_module, monkeypatch, tmp_path, full_class, full_method, run
):
    module = load_nodes_module(available_models=["dummy.gguf"])
    calls = _capture_call(module, monkeypatch, full_class, full_method)
    path = _write_config(tmp_path, {"max_tokens": 111, "n_ctx": 9999})

    run(module, config_path=path, config={"max_tokens": 222, "gemma4": {"enable_thinking": True}})

    assert calls[0]["max_tokens"] == 222
    assert calls[0]["n_ctx"] == module._SIMPLE_DEFAULTS_BUILTIN["n_ctx"]
    assert calls[0]["chat_handler_overrides"]["gemma4"]["enable_thinking"] is True


@_SIMPLE_NODES
def test_config_path_file_is_used_when_config_is_not_connected(
    load_nodes_module, monkeypatch, tmp_path, full_class, full_method, run
):
    module = load_nodes_module(available_models=["dummy.gguf"])
    calls = _capture_call(module, monkeypatch, full_class, full_method)

    run(module, config_path=_write_config(tmp_path, {"max_tokens": 111}))

    assert calls[0]["max_tokens"] == 111


def test_connected_config_is_validated_like_a_config_file(load_nodes_module, capsys):
    module = load_nodes_module()

    defaults, _, _ = module._load_simple_defaults_bundle(
        config={"temperature": 9, "advanced_backend_kwargs": {"n_batch": "x", "other": 1}}
    )

    assert defaults["temperature"] == 2.0
    assert defaults["advanced_backend_kwargs"] == {}
    assert "Ignoring unsupported advanced_backend_kwargs keys: other" in capsys.readouterr().out


def test_config_node_outputs_the_parsed_object(load_nodes_module):
    module = load_nodes_module()

    assert module.LLMSessionConfigNode().build_config('\ufeff{"max_tokens": 5}') == ({"max_tokens": 5},)


@pytest.mark.parametrize("text", ["", "{", "[1]", "null"])
def test_config_node_rejects_text_that_is_not_a_json_object(load_nodes_module, text):
    module = load_nodes_module()

    with pytest.raises(ValueError, match="config_json"):
        module.LLMSessionConfigNode().build_config(text)


def test_config_node_starts_from_the_default_config_and_sends_its_schema(load_nodes_module):
    module = load_nodes_module()
    spec = module.LLMSessionConfigNode.INPUT_TYPES()["required"]["config_json"]

    shipped = module._read_simple_config_file(module._simple_config_path())
    assert json.loads(spec[1]["default"]) == shipped
    schema = json.loads(json.dumps(spec[1]["llm_session_schema"]))
    assert schema["general"]["temperature"]["max"] == 2.0
    assert schema["sections"]["qwen4"]["reasoning_effort"]["choices"] == ["xhigh", "high", "low"]
    assert "gemma3" in schema["families"]


def test_config_node_default_is_usable_when_the_default_file_is_missing(load_nodes_module, monkeypatch, tmp_path):
    module = load_nodes_module()
    monkeypatch.setattr(module, "_simple_config_path", lambda: str(tmp_path / "missing.json"))

    spec = module.LLMSessionConfigNode.INPUT_TYPES()["required"]["config_json"]

    assert module.LLMSessionConfigNode().build_config(spec[1]["default"]) == ({"schema_version": 1},)


def test_config_socket_is_the_last_simple_input_without_a_widget(load_nodes_module):
    module = load_nodes_module(available_models=["dummy.gguf"])

    for node in (module.LLMSessionChatSimpleNode, module.LLMDialogueCycleSimpleNode):
        optional = node.INPUT_TYPES()["optional"]
        assert list(optional)[-1] == "config"
        assert optional["config"][0] == module.LLMSessionConfigNode.RETURN_TYPES[0]


def test_config_node_is_registered_under_the_id_saved_workflows_use(load_nodes_module):
    module = load_nodes_module()

    assert module.NODE_CLASS_MAPPINGS["LLMSessionConfigNode"] is module.LLMSessionConfigNode
    assert module.NODE_DISPLAY_NAME_MAPPINGS["LLMSessionConfigNode"] == "LLM Session Config"
