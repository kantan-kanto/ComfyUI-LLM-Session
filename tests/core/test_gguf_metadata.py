from __future__ import annotations

import struct

import pytest

from core.gguf_metadata import is_gguf_adapter, read_gguf_chat_template, read_gguf_general_metadata


def _string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv_string(key: str, value: str) -> bytes:
    return _string(key) + struct.pack("<I", 8) + _string(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_string_array(key: str, values: list[str]) -> bytes:
    body = b"".join(_string(v) for v in values)
    return _string(key) + struct.pack("<I", 9) + struct.pack("<IQ", 8, len(values)) + body


def _kv_f32_array(key: str, values: list[float]) -> bytes:
    body = b"".join(struct.pack("<f", v) for v in values)
    return _string(key) + struct.pack("<I", 9) + struct.pack("<IQ", 6, len(values)) + body


def _gguf(tmp_path, *kvs: bytes, version: int = 3, name: str = "file.gguf"):
    path = tmp_path / name
    header = b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return str(path)


def test_read_gguf_general_metadata_returns_general_values_and_stops_at_other_keys(tmp_path) -> None:
    path = _gguf(
        tmp_path,
        _kv_string("general.architecture", "qwen4exp"),
        _kv_string("general.type", "adapter"),
        _kv_string_array("general.tags", ["a", "b"]),
        _kv_f32_array("general.weights", [1.0, 2.0]),
        _kv_u32("general.file_type", 1),
        _kv_string("adapter.type", "lora"),
    )

    assert read_gguf_general_metadata(path) == {
        "general.architecture": "qwen4exp",
        "general.type": "adapter",
        "general.file_type": 1,
    }


def test_is_gguf_adapter_true_only_for_adapter_type(tmp_path) -> None:
    adapter = _gguf(tmp_path, _kv_string("general.type", "adapter"), name="lora.gguf")
    model = _gguf(tmp_path, _kv_string("general.type", "model"), name="model.gguf")
    untyped = _gguf(tmp_path, _kv_string("general.architecture", "llama"), name="old.gguf")

    assert is_gguf_adapter(adapter) is True
    assert is_gguf_adapter(model) is False
    assert is_gguf_adapter(untyped) is False


@pytest.mark.parametrize(
    "content",
    [b"", b"NOPE" + b"\x00" * 20, b"GGUF" + struct.pack("<I", 1) + b"\x00" * 16, b"GGUF\x03\x00"],
    ids=["empty", "bad-magic", "version-1", "truncated"],
)
def test_is_gguf_adapter_false_when_header_unreadable(tmp_path, content) -> None:
    path = tmp_path / "broken.gguf"
    path.write_bytes(content)

    assert is_gguf_adapter(str(path)) is False


def test_is_gguf_adapter_false_when_file_missing(tmp_path) -> None:
    assert is_gguf_adapter(str(tmp_path / "missing.gguf")) is False


def test_read_gguf_general_metadata_rejects_oversized_string(tmp_path) -> None:
    path = tmp_path / "huge.gguf"
    path.write_bytes(
        b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 1) + struct.pack("<Q", 1 << 40)
    )

    with pytest.raises(ValueError, match="too long"):
        read_gguf_general_metadata(str(path))


@pytest.mark.parametrize(
    ("value_type", "fmt", "value"),
    [
        (0, "<B", 200),
        (1, "<b", -100),
        (2, "<H", 60000),
        (3, "<h", -30000),
        (4, "<I", 4000000000),
        (5, "<i", -2000000000),
        (6, "<f", 1.5),
        (7, "<?", True),
        (10, "<Q", 1 << 40),
        (11, "<q", -(1 << 40)),
        (12, "<d", 2.25),
    ],
)
def test_read_gguf_general_metadata_reads_each_scalar_type_and_the_key_after_it(
    tmp_path, value_type, fmt, value
) -> None:
    scalar = _string("general.value") + struct.pack("<I", value_type) + struct.pack(fmt, value)
    path = _gguf(tmp_path, scalar, _kv_string("general.type", "adapter"))

    assert read_gguf_general_metadata(path) == {"general.value": value, "general.type": "adapter"}


@pytest.mark.parametrize("item_type", [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12])
def test_read_gguf_general_metadata_skips_scalar_arrays_by_item_size(tmp_path, item_type) -> None:
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[item_type]
    items = struct.pack(fmt, 1) * 3
    array = _string("general.items") + struct.pack("<I", 9) + struct.pack("<IQ", item_type, 3) + items
    path = _gguf(tmp_path, array, _kv_string("general.type", "adapter"))

    assert read_gguf_general_metadata(path) == {"general.type": "adapter"}


def test_read_gguf_general_metadata_ignores_general_keys_after_another_key(tmp_path) -> None:
    path = _gguf(
        tmp_path,
        _kv_string("general.type", "model"),
        _kv_string("tokenizer.model", "gpt2"),
        _kv_string("general.late", "x"),
    )

    assert read_gguf_general_metadata(path) == {"general.type": "model"}


def test_read_gguf_general_metadata_rejects_gguf_version_1(tmp_path) -> None:
    path = _gguf(tmp_path, _kv_string("general.type", "adapter"), version=1)

    with pytest.raises(ValueError, match="version"):
        read_gguf_general_metadata(path)


def test_read_gguf_general_metadata_replaces_invalid_utf8(tmp_path) -> None:
    raw = b"bad\xff"
    kv = _string("general.name") + struct.pack("<I", 8) + struct.pack("<Q", len(raw)) + raw
    path = _gguf(tmp_path, kv)

    assert read_gguf_general_metadata(path) == {"general.name": "bad�"}


@pytest.mark.parametrize(
    "kv",
    [
        _string("general.x") + struct.pack("<I", 13),
        _string("general.x") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1),
    ],
    ids=["unknown-value-type", "nested-array"],
)
def test_read_gguf_general_metadata_rejects_unknown_types(tmp_path, kv) -> None:
    path = _gguf(tmp_path, kv)

    with pytest.raises(ValueError, match="Unsupported GGUF"):
        read_gguf_general_metadata(path)


def test_read_gguf_general_metadata_reads_gguf_version_2(tmp_path) -> None:
    path = _gguf(tmp_path, _kv_string("general.type", "adapter"), version=2)

    assert read_gguf_general_metadata(path) == {"general.type": "adapter"}


def test_read_gguf_chat_template_skips_every_value_type_before_the_template(tmp_path) -> None:
    path = _gguf(
        tmp_path,
        _kv_string("general.architecture", "inkling2_loop"),
        _kv_u32("inkling2_loop.block_count", 24),
        _kv_string_array("tokenizer.ggml.tokens", ["<|a|>", "b" * 300]),
        _kv_f32_array("tokenizer.ggml.scores", [1.0, 2.0]),
        _kv_string("tokenizer.chat_template", "{{ messages }}"),
        _kv_string("general.basename", "after"),
    )

    assert read_gguf_chat_template(path) == "{{ messages }}"


def test_read_gguf_chat_template_returns_none_without_template(tmp_path) -> None:
    path = _gguf(tmp_path, _kv_string("general.type", "mmproj"), _kv_u32("clip.vision.image_size", 640))

    assert read_gguf_chat_template(path) is None


def test_read_gguf_chat_template_rejects_non_string_template(tmp_path) -> None:
    path = _gguf(tmp_path, _kv_u32("tokenizer.chat_template", 1))

    with pytest.raises(ValueError, match="tokenizer.chat_template is not a string"):
        read_gguf_chat_template(path)


@pytest.mark.parametrize(
    "kv",
    [
        _string("general.x") + struct.pack("<I", 13),
        _string("general.x") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1),
    ],
    ids=["unknown-value-type", "nested-array"],
)
def test_read_gguf_chat_template_rejects_unknown_types(tmp_path, kv) -> None:
    path = _gguf(tmp_path, kv)

    with pytest.raises(ValueError, match="Unsupported GGUF"):
        read_gguf_chat_template(path)


def test_read_gguf_chat_template_rejects_non_gguf_file(tmp_path) -> None:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"NOPE" + b"\0" * 20)

    with pytest.raises(ValueError, match="Not a GGUF file"):
        read_gguf_chat_template(str(path))
