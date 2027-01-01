from __future__ import annotations

import pytest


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


@pytest.mark.parametrize("node_name", ["LLMSessionChatNode", "LLMDialogueCycleNode"])
def test_general_number_ranges_match_the_full_node_inputs(load_nodes_module, node_name):
    module = load_nodes_module()
    input_types = getattr(module, node_name).INPUT_TYPES()
    inputs = {**input_types["required"], **input_types.get("optional", {})}
    numbers = {
        key: field
        for key, field in module._core_simple_config_schema.GENERAL_FIELDS.items()
        if field["type"] in {"int", "float"}
    }

    assert {key: (field["min"], field["max"]) for key, field in numbers.items()} == {
        key: (inputs[key][1]["min"], inputs[key][1]["max"]) for key in numbers
    }


def _offered_values(field):
    return field["choices"] if field["type"] == "choice" else (field["min"], field["max"])


def test_loader_accepts_every_advanced_value_the_config_node_offers(load_nodes_module):
    module = load_nodes_module()
    sections = module._core_simple_config_schema.ADVANCED_SECTION_FIELDS
    generation = dict(sections["advanced_generation_kwargs"])
    generation.pop("image_max_pixels")  # Read separately from the sampling values.

    assert set(generation) == {"seed", "top_k", "min_p", "present_penalty"}
    for key, field in generation.items():
        for value in _offered_values(field):
            assert module._advanced_generation_kwargs({key: value}, "minimal") == {key: value}
    for key, field in sections["advanced_backend_kwargs"].items():
        for value in _offered_values(field):
            assert module._advanced_backend_kwargs({key: value}, 131072, "minimal") == {key: value}


@pytest.mark.parametrize(
    ("key", "step"),
    [("top_k", -1), ("min_p", -0.01), ("min_p", 0.01), ("present_penalty", -0.01), ("present_penalty", 0.01)],
)
def test_loader_rejects_advanced_values_beyond_the_offered_range(load_nodes_module, key, step):
    module = load_nodes_module()
    field = module._core_simple_config_schema.ADVANCED_SECTION_FIELDS["advanced_generation_kwargs"][key]
    value = (field["min"] if step < 0 else field["max"]) + step

    assert module._advanced_generation_kwargs({key: value}, "minimal") == {}


def test_verbosity_choices_cover_every_level_the_loader_accepts(load_nodes_module):
    module = load_nodes_module()
    field = module._core_simple_config_schema.ADVANCED_SECTION_FIELDS["advanced_backend_kwargs"]["verbosity"]

    accepted = [v for v in range(-2, 10) if module._advanced_backend_kwargs({"verbosity": v}, 4096, "minimal")]
    assert list(field["choices"]) == accepted
