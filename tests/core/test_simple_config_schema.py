from __future__ import annotations

import json

import pytest

from core import defaults as core_defaults
from core import simple_config_schema as schema

_TYPES = {"int", "float", "bool", "choice", "text", "loras", "json"}


def _all_fields():
    tables = {
        "general": schema.GENERAL_FIELDS,
        "common_family": schema.COMMON_FAMILY_FIELDS,
        **schema.ADVANCED_SECTION_FIELDS,
        **schema.FAMILY_FIELDS,
    }
    return [
        pytest.param(field, id=f"{section}.{key}")
        for section, fields in tables.items()
        for key, field in fields.items()
    ]


def test_general_fields_match_simple_default_keys():
    assert set(schema.GENERAL_FIELDS) == set(core_defaults.SIMPLE_DEFAULTS) - {"schema_version"}


@pytest.mark.parametrize("field", _all_fields())
def test_field_describes_an_editable_json_value(field):
    assert field["type"] in _TYPES
    json.dumps(field)
    if field["type"] in {"int", "float", "loras"}:
        assert field["min"] < field["max"]
    if field["type"] == "choice":
        assert len(field["choices"]) == len(set(field["choices"])) >= 2


@pytest.mark.parametrize("key", sorted(schema.GENERAL_FIELDS))
def test_general_field_accepts_its_built_in_default(key):
    field = schema.GENERAL_FIELDS[key]
    value = core_defaults.SIMPLE_DEFAULTS[key]
    if field["type"] in {"int", "float"}:
        assert field["min"] <= value <= field["max"]
    elif field["type"] == "choice":
        assert value in field["choices"]
    elif field["type"] == "bool":
        assert isinstance(value, bool)


def test_every_advanced_field_can_be_set_back_to_null():
    for section, fields in schema.ADVANCED_SECTION_FIELDS.items():
        for key, field in fields.items():
            assert field.get("nullable") is True, f"{section}.{key}"


def test_every_float_field_is_shown_as_a_slider_with_a_fine_step():
    tables = [schema.GENERAL_FIELDS, *schema.ADVANCED_SECTION_FIELDS.values()]
    floats = {key: field for fields in tables for key, field in fields.items() if field["type"] == "float"}

    assert set(floats) == {"temperature", "top_p", "repeat_penalty", "min_p", "present_penalty"}
    for field in floats.values():
        assert field["slider"] is True
        assert field["step"] == 0.01


def test_system_prompts_are_shown_as_multi_line_text():
    texts = {key for key, field in schema.GENERAL_FIELDS.items() if field.get("multiline") is True}

    assert texts == {"system_prompt", "system_prompt_A", "system_prompt_B"}


def test_seed_range_covers_random_and_every_32_bit_seed():
    for section in ("advanced_generation_kwargs", "advanced_summary_generation_kwargs"):
        field = schema.ADVANCED_SECTION_FIELDS[section]["seed"]
        assert (field["min"], field["max"]) == (-1, 2**32 - 1)


@pytest.mark.parametrize(
    ("family", "efforts"),
    [
        ("qwen3.8", ("xhigh", "medium", "low")),
        ("qwen4", ("xhigh", "high", "low")),
        ("inkling2", ("max", "xhigh", "high", "medium", "low", "minimal")),
        ("muse-glimmer", ("xhigh", "high", "medium", "low")),
    ],
)
def test_reasoning_effort_choices_keep_the_labels_saved_configs_use(family, efforts):
    assert schema.FAMILY_FIELDS[family]["reasoning_effort"]["choices"] == efforts


def test_lora_adapters_field_describes_the_list_limit_and_scale():
    assert schema.COMMON_FAMILY_FIELDS == {
        "lora_adapters": {
            "type": "loras",
            "max_items": schema.LORA_ADAPTERS_MAX,
            "default": schema.LORA_ADAPTER_SCALE_DEFAULT,
            "min": schema.LORA_ADAPTER_SCALE_MIN,
            "max": schema.LORA_ADAPTER_SCALE_MAX,
            "step": 0.01,
        }
    }
