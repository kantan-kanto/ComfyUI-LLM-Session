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
        assert len(field["choices"]) >= 2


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
