from __future__ import annotations


def test_family_fields_cover_every_family_setting_the_loader_reads(load_nodes_module):
    module = load_nodes_module()
    fields = module._core_simple_config_schema.FAMILY_FIELDS

    thinking = set(module._ENABLE_THINKING_CHAT_HANDLER_FORMATS) | set(
        module._ENABLE_THINKING_TEXT_CHAT_BUILDER_FORMATS
    )
    assert {family for family, keys in fields.items() if "enable_thinking" in keys} == thinking
    assert {family for family, keys in fields.items() if "official_sampling_override" in keys} == set(
        module._OFFICIAL_SAMPLING_OVERRIDE_FAMILIES
    )


def test_inkling2_efforts_match_the_levels_its_template_prints(load_nodes_module):
    module = load_nodes_module()

    assert module._INKLING2_REASONING_EFFORT_VALUES == set(module._INKLING2_REASONING_EFFORT_LEVELS) - {
        module._INKLING2_REASONING_EFFORT_OFF
    }


def test_load_simple_defaults_uses_built_in_values_when_json_is_not_an_object(
    load_nodes_module, tmp_path, capsys
):
    module = load_nodes_module()
    path = tmp_path / "list.json"
    path.write_text("[1]", encoding="utf-8")

    defaults = module._load_simple_defaults(str(path))

    assert defaults["max_tokens"] == module._SIMPLE_DEFAULTS_BUILTIN["max_tokens"]
    assert "Config JSON is not an object" in capsys.readouterr().out
