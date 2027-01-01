"""Simple config qwen4.lora_adapters: validation, forwarding, loading and use on every eval."""
from __future__ import annotations

import json
import struct

import pytest

_QWEN4_MODEL = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
_LORA = "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf"


def _write_config(tmp_path, config):
    config_path = tmp_path / "simple_defaults.json"
    config_path.write_text(json.dumps({"schema_version": 1, **config}), encoding="utf-8")
    return str(config_path)


def _qwen4_lora_config(tmp_path, adapters):
    return _write_config(tmp_path, {"qwen4": {"enable_thinking": False, "lora_adapters": adapters}})


def _gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_gguf(path, general_type: str) -> str:
    kv = _gguf_string("general.type") + struct.pack("<I", 8) + _gguf_string(general_type)
    path.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + kv)
    return str(path)


class FakeLlama:
    """Mimics JamePeng llama-cpp-python: eval() without active_loras detaches adapters."""

    instances: list["FakeLlama"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.loaded_loras: list[tuple[str, str]] = []
        self.eval_loras: list = []
        self.closed = False
        self.events: list[str] = []
        events = self.events
        self._ctx = type("FakeContext", (), {"clear_loras": lambda _self: events.append("clear_loras")})()
        FakeLlama.instances.append(self)

    def unload_all_loras(self):
        self.events.append("unload_all_loras")

    def load_lora(self, name, path):
        self.loaded_loras.append((name, path))

    def eval(self, tokens, active_loras=None, control_vector=None, copy_logits=True):
        self.eval_loras.append(active_loras)

    def create_completion(self, prompt, stop=None, **kwargs):
        self.eval([1, 2])
        return {"choices": [{"text": "summary text"}]}

    def create_chat_completion(self, messages, **kwargs):
        self.eval([1, 2])
        return {"choices": [{"message": {"content": "summary text"}}]}

    def close(self):
        self.events.append("close")
        self.closed = True


class NoLoraLlama(FakeLlama):
    load_lora = None


class FailingLoraLlama(FakeLlama):
    def load_lora(self, name, path):
        raise RuntimeError("model arch and LoRA arch mismatch")


@pytest.fixture
def lora_env(load_nodes_module, monkeypatch, tmp_path):
    module = load_nodes_module()
    FakeLlama.instances = []
    monkeypatch.setattr(module, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(module, "Llama", FakeLlama)
    monkeypatch.setattr(module, "_get_llm_model_roots", lambda: [str(tmp_path)])
    lora_path = _write_gguf(tmp_path / _LORA, "adapter")
    return module, tmp_path, lora_path


def _load(module, manager, model_dir, adapters_by_family, model_name=_QWEN4_MODEL):
    return manager.load_model(
        model_path=str(model_dir / model_name),
        mmproj_path=module._MMPROJ_NOT_REQUIRED,
        n_ctx=4096,
        n_gpu_layers=0,
        lora_adapters_by_family=adapters_by_family,
    )


# --- Simple config validation -------------------------------------------------


def test_simple_defaults_read_lora_adapters_from_qwen4_block(load_nodes_module, tmp_path, capsys):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(
        _qwen4_lora_config(
            tmp_path,
            [{"path": _LORA, "scale": 0.7}, {"path": "sub\\Concise-LoRA.gguf"}],
        )
    )

    assert defaults["lora_adapters_by_family"] == {
        "qwen4": [
            {"path": _LORA, "scale": 0.7},
            {"path": "sub/Concise-LoRA.gguf", "scale": 1.0},
        ]
    }
    assert "Warning" not in capsys.readouterr().out


def test_simple_defaults_have_no_lora_adapters_without_config(load_nodes_module):
    module = load_nodes_module(available_models=["dummy.gguf"])

    assert module._load_simple_defaults("")["lora_adapters_by_family"] == {}


@pytest.mark.parametrize(("scale", "expected"), [(3.5, 2.0), (-1, 0.0)])
def test_simple_defaults_clamp_lora_scale_out_of_range(load_nodes_module, tmp_path, capsys, scale, expected):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(_qwen4_lora_config(tmp_path, [{"path": _LORA, "scale": scale}]))

    assert defaults["lora_adapters_by_family"]["qwen4"] == [{"path": _LORA, "scale": expected}]
    assert "is out of range" in capsys.readouterr().out


@pytest.mark.parametrize("scale", ["0.5", True, [1], float("nan")])
def test_simple_defaults_ignore_lora_adapter_with_invalid_scale(load_nodes_module, tmp_path, capsys, scale):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(_qwen4_lora_config(tmp_path, [{"path": _LORA, "scale": scale}]))

    assert defaults["lora_adapters_by_family"] == {}
    assert "scale must be a number" in capsys.readouterr().out


@pytest.mark.parametrize(
    "path",
    ["C:/models/LLM/lora.gguf", "/models/lora.gguf", "lora.safetensors", "", 3, None],
)
def test_simple_defaults_ignore_lora_adapter_with_invalid_path(load_nodes_module, tmp_path, capsys, path):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(_qwen4_lora_config(tmp_path, [{"path": path}]))

    assert defaults["lora_adapters_by_family"] == {}
    out = capsys.readouterr().out
    assert f"path {path!r} must be a .gguf file relative to" in out
    assert "runs without this adapter" in out


def test_simple_defaults_ignore_duplicate_and_extra_lora_adapters(load_nodes_module, tmp_path, capsys):
    module = load_nodes_module(available_models=["dummy.gguf"])
    adapters = [{"path": f"lora{i}.gguf"} for i in range(5)]
    adapters.insert(1, {"path": "LORA0.gguf"})

    defaults = module._load_simple_defaults(_qwen4_lora_config(tmp_path, adapters))

    assert [a["path"] for a in defaults["lora_adapters_by_family"]["qwen4"]] == [
        "lora0.gguf",
        "lora1.gguf",
        "lora2.gguf",
        "lora3.gguf",
    ]
    out = capsys.readouterr().out
    assert "is already listed" in out
    assert "more than 4 adapters" in out


def test_simple_defaults_warn_about_unsupported_lora_adapter_keys(load_nodes_module, tmp_path, capsys):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(
        _qwen4_lora_config(tmp_path, [{"path": _LORA, "name": "jp", "alpha": 16}])
    )

    assert defaults["lora_adapters_by_family"]["qwen4"] == [{"path": _LORA, "scale": 1.0}]
    assert "Ignoring unsupported qwen4.lora_adapters[0] keys: alpha, name" in capsys.readouterr().out


@pytest.mark.parametrize("value", [{"path": _LORA}, _LORA, ["lora.gguf"]])
def test_simple_defaults_ignore_lora_adapters_that_are_not_a_list_of_objects(
    load_nodes_module, tmp_path, capsys, value
):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(_qwen4_lora_config(tmp_path, value))

    assert defaults["lora_adapters_by_family"] == {}
    assert "Warning: Ignoring invalid qwen4.lora_adapters" in capsys.readouterr().out


def test_simple_defaults_read_lora_adapters_only_from_model_family_blocks(load_nodes_module, tmp_path):
    module = load_nodes_module(available_models=["dummy.gguf"])

    defaults = module._load_simple_defaults(
        _write_config(
            tmp_path,
            {
                "lora_adapters": [{"path": _LORA}],
                "advanced_backend_kwargs": {"lora_adapters": [{"path": _LORA}]},
                "not-a-family": {"lora_adapters": [{"path": _LORA}]},
                "gemma4": {"lora_adapters": [{"path": "gemma-lora.gguf"}]},
            },
        )
    )

    assert defaults["lora_adapters_by_family"] == {"gemma4": [{"path": "gemma-lora.gguf", "scale": 1.0}]}
    assert defaults["advanced_backend_kwargs"] == {}


# --- Forwarding from the Simple nodes -----------------------------------------


def test_session_chat_simple_forwards_lora_adapters(load_nodes_module, tmp_path, monkeypatch):
    module = load_nodes_module(available_models=[_QWEN4_MODEL])
    observed = {}
    monkeypatch.setattr(
        module,
        "_run_session_chat_from_inputs",
        lambda **kwargs: observed.update(kwargs) or ("ok",),
    )

    module.LLMSessionChatSimpleNode().chat_stream(
        user_text="hello",
        session_id="sid",
        model=_QWEN4_MODEL,
        mmproj="(Auto-detect)",
        history_dir="",
        config_path=_qwen4_lora_config(tmp_path, [{"path": _LORA, "scale": 0.5}]),
    )

    assert observed["lora_adapters_by_family"] == {"qwen4": [{"path": _LORA, "scale": 0.5}]}


def test_session_chat_turn_kwargs_carry_lora_adapters_to_turn_execution(load_nodes_module):
    module = load_nodes_module(available_models=["dummy.gguf"])
    chat_kwargs = module._build_session_chat_simple_chat_kwargs(
        defaults=module._load_simple_defaults(""),
        model="dummy.gguf",
        history_dir="",
        chat_handler_overrides=None,
        text_chat_builder_overrides=None,
    )
    chat_kwargs["lora_adapters_by_family"] = {"qwen4": [{"path": _LORA, "scale": 1.0}]}

    node_request = module._build_session_chat_node_execution_request(
        user_text="hello",
        session_id="sid",
        model="dummy.gguf",
        mmproj="(Auto-detect)",
        media=None,
        enable_thinking=False,
        official_sampling_profile="",
        **chat_kwargs,
    )

    assert node_request.turn_kwargs["lora_adapters_by_family"] == {"qwen4": [{"path": _LORA, "scale": 1.0}]}


def test_dialogue_cycle_simple_passes_lora_adapters_for_both_models(load_nodes_module, tmp_path, monkeypatch):
    module = load_nodes_module(available_models=["a.gguf", "b.gguf"])
    observed = []

    def execute_dialogue_cycle_turn(**kwargs):
        observed.append((kwargs["model"], kwargs["lora_adapters_by_family"]))
        return module.TurnExecutionResult(assistant_text="reply", generation_succeeded=True)

    monkeypatch.setattr(module, "LLAMA_CPP_AVAILABLE", True)
    monkeypatch.setattr(module, "_execute_dialogue_cycle_turn", execute_dialogue_cycle_turn)

    module.LLMDialogueCycleSimpleNode().chat_cycle_simple(
        initial_user_text="hello",
        system="",
        systemA="",
        systemB="",
        session_id="sid",
        cycles=1,
        modelA="a.gguf",
        modelB="b.gguf",
        history_dir=str(tmp_path),
        config_path=_qwen4_lora_config(tmp_path, [{"path": _LORA}]),
    )

    expected = {"qwen4": [{"path": _LORA, "scale": 1.0}]}
    assert observed == [("a.gguf", expected), ("b.gguf", expected)]


# --- Loading and applying adapters --------------------------------------------


def test_model_manager_loads_qwen4_lora_and_applies_it_when_eval_gets_no_adapters(lora_env):
    module, model_dir, lora_path = lora_env
    manager = module.GGUFModelManager()

    llm = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 0.7}]})
    llm.eval([1])

    assert llm.loaded_loras == [(lora_path, lora_path)]
    assert llm.eval_loras == [[{"name": lora_path, "scale": 0.7}]]
    assert manager.lora_adapters == [{"path": _LORA, "scale": 0.7, "resolved_path": lora_path}]


def test_model_manager_keeps_active_loras_the_caller_passes(lora_env):
    module, model_dir, _lora_path = lora_env

    llm = _load(module, module.GGUFModelManager(), model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})
    llm.eval([1], active_loras=[])

    assert llm.eval_loras == [[]]


def test_summary_generation_applies_lora_adapters(lora_env):
    module, model_dir, lora_path = lora_env
    model_path = str(model_dir / _QWEN4_MODEL)
    llm = _load(module, module.GGUFModelManager(), model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})

    summary = module._summarize_with_model(
        llm,
        "",
        [{"user": {"text": "hello"}, "assistant": {"text": "hi"}}],
        temperature=0.2,
        max_tokens=64,
        model_path=model_path,
    )

    assert summary == "summary text"
    assert llm.eval_loras == [[{"name": lora_path, "scale": 1.0}]]


def test_model_manager_ignores_lora_adapters_of_another_family(lora_env):
    module, model_dir, _lora_path = lora_env

    llm = _load(
        module,
        module.GGUFModelManager(),
        model_dir,
        {"qwen4": [{"path": _LORA, "scale": 1.0}]},
        model_name="gemma-4-E2B-it-Q8_0.gguf",
    )
    llm.eval([1])

    assert llm.loaded_loras == []
    assert llm.eval_loras == [None]


def test_model_manager_reloads_when_lora_adapters_change(lora_env):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()

    first = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})
    cached = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})
    rescaled = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 0.5}]})
    removed = _load(module, manager, model_dir, {})

    assert cached is first
    assert rescaled is not first
    assert removed is not rescaled
    assert manager.lora_adapters == []


@pytest.mark.parametrize(
    ("llama_cls", "message"),
    [
        (NoLoraLlama, "cannot apply LoRA adapters"),
        (FailingLoraLlama, "Failed to load LoRA adapter"),
    ],
    ids=["no-load-lora", "load-lora-fails"],
)
def test_model_manager_closes_model_when_lora_cannot_be_applied(lora_env, monkeypatch, llama_cls, message):
    module, model_dir, _lora_path = lora_env
    monkeypatch.setattr(module, "Llama", llama_cls)
    manager = module.GGUFModelManager()

    with pytest.raises(RuntimeError, match=message):
        _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})

    assert FakeLlama.instances[-1].events == ["clear_loras", "unload_all_loras", "close"]
    assert manager.model is None
    assert manager.lora_adapters == []


def test_unload_model_frees_lora_adapters_before_releasing_the_model(lora_env):
    # llama-cpp-python 0.4.10 frees the model before its adapters on close, which
    # crashed with an access violation when a model with a LoRA was unloaded.
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    llm = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})

    manager.unload_model()

    assert llm.events == ["clear_loras", "unload_all_loras"]
    assert manager.lora_adapters == []


def test_unload_model_leaves_models_without_lora_adapters_untouched(lora_env):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    llm = _load(module, manager, model_dir, {})

    manager.unload_model()

    assert llm.events == []


def test_model_reload_frees_lora_adapters_of_the_previous_model(lora_env):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    first = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})

    _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 0.5}]})

    assert first.events == ["clear_loras", "unload_all_loras"]


def test_model_manager_rejects_missing_lora_file(lora_env):
    module, model_dir, _lora_path = lora_env

    with pytest.raises(FileNotFoundError, match="LoRA adapter not found"):
        _load(module, module.GGUFModelManager(), model_dir, {"qwen4": [{"path": "missing.gguf", "scale": 1.0}]})


def test_model_manager_rejects_lora_path_that_is_not_an_adapter(lora_env):
    module, model_dir, _lora_path = lora_env
    _write_gguf(model_dir / "other-model.gguf", "model")

    with pytest.raises(RuntimeError, match="Not a LoRA adapter GGUF"):
        _load(module, module.GGUFModelManager(), model_dir, {"qwen4": [{"path": "other-model.gguf", "scale": 1.0}]})


# --- Model list and cache key -------------------------------------------------


def test_model_list_excludes_lora_adapter_gguf(load_nodes_module, tmp_path):
    module = load_nodes_module()
    _write_gguf(tmp_path / _QWEN4_MODEL, "model")
    _write_gguf(tmp_path / _LORA, "adapter")
    _write_gguf(tmp_path / "mmproj-Qwen4-35B-A3B-BF16.gguf", "mmproj")

    models, mmprojs = module._list_gguf_recursive(str(tmp_path))

    assert models == [_QWEN4_MODEL]
    assert mmprojs == ["mmproj-Qwen4-35B-A3B-BF16.gguf"]


def test_disk_cache_dir_is_separate_only_when_lora_adapters_are_applied(lora_env):
    module, model_dir, _lora_path = lora_env
    model_path = str(model_dir / _QWEN4_MODEL)
    manager = module.GGUFModelManager()
    manager.cache_dir_override = str(model_dir / "cache")

    _load(module, manager, model_dir, {})
    plain_dir = manager._default_cache_dir(model_path, None, 4096)
    _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})
    lora_dir = manager._default_cache_dir(model_path, None, 4096)
    _load(module, manager, model_dir, {})

    assert lora_dir != plain_dir
    assert manager._default_cache_dir(model_path, None, 4096) == plain_dir


def test_unload_model_logs_and_continues_when_lora_release_fails(lora_env, capsys):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    llm = _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 1.0}]})

    def broken_unload():
        raise RuntimeError("native detach failed")

    llm.unload_all_loras = broken_unload

    manager.unload_model()

    assert manager.model is None
    assert "Failed to release LoRA adapters before unloading" in capsys.readouterr().out


# --- Unload log -----------------------------------------------------------------


def test_unload_log_names_lora_adapters_of_the_model(lora_env, capsys):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    _load(module, manager, model_dir, {"qwen4": [{"path": _LORA, "scale": 0.5}]})
    capsys.readouterr()

    manager.unload_model()

    out = capsys.readouterr().out
    assert f"Unloading model: {model_dir / _QWEN4_MODEL} (LoRA: {_LORA} (scale=0.5))" in out


def test_unload_log_names_mmproj_and_lora_adapters_of_a_vision_model(lora_env, monkeypatch, capsys):
    module, model_dir, _lora_path = lora_env

    class DummyHandler:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(module, "chat_handler_factory_map", {"qwen4": object()})
    monkeypatch.setattr(module, "chat_handler_map", {"qwen4": "GenericMTMDChatHandler"})
    monkeypatch.setattr(module, "chat_handler_class_registry", {"GenericMTMDChatHandler": DummyHandler})
    manager = module.GGUFModelManager()
    manager.load_model(
        model_path=str(model_dir / _QWEN4_MODEL),
        mmproj_path=str(model_dir / "mmproj-Qwen4-35B-A3B-BF16.gguf"),
        n_ctx=4096,
        n_gpu_layers=0,
        vision_required=True,
        lora_adapters_by_family={"qwen4": [{"path": _LORA, "scale": 1.0}]},
    )
    capsys.readouterr()

    manager.unload_model()

    assert (
        f"(mmproj: mmproj-Qwen4-35B-A3B-BF16.gguf, LoRA: {_LORA} (scale=1.0))" in capsys.readouterr().out
    )


def test_unload_log_of_a_text_only_model_without_lora_has_no_extras(lora_env, capsys):
    module, model_dir, _lora_path = lora_env
    manager = module.GGUFModelManager()
    _load(module, manager, model_dir, {})
    capsys.readouterr()

    manager.unload_model()

    lines = [line for line in capsys.readouterr().out.splitlines() if "Unloading model:" in line]
    assert len(lines) == 1
    assert lines[0].endswith(f"Unloading model: {model_dir / _QWEN4_MODEL}")


def test_config_node_lists_only_adapter_files_by_relative_path(lora_env):
    module, model_dir, _ = lora_env
    (model_dir / "sub").mkdir()
    _write_gguf(model_dir / "sub" / "Concise-LoRA.GGUF", "adapter")
    _write_gguf(model_dir / "model.gguf", "model")
    _write_gguf(model_dir / "mmproj-x.gguf", "adapter")

    spec = module.LLMSessionSimpleConfigNode.INPUT_TYPES()["required"]["config_json"]

    assert spec[1]["llm_session_schema"]["lora_files"] == [_LORA, "sub/Concise-LoRA.GGUF"]


def test_lora_file_list_shows_a_path_found_in_two_roots_once(load_nodes_module, tmp_path):
    module = load_nodes_module()
    roots = [tmp_path / "a", tmp_path / "b"]
    for root in roots:
        root.mkdir()
        _write_gguf(root / _LORA, "adapter")

    assert module._list_lora_adapters([str(root) for root in roots]) == [_LORA]
