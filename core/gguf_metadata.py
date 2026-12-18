# Read GGUF metadata (general.* values, the chat template) without loading tensors.
from __future__ import annotations

import struct
from typing import Any, BinaryIO, Dict, Optional

GGUF_MAGIC = b"GGUF"
CHAT_TEMPLATE_KEY = "tokenizer.chat_template"

_TYPE_STRING = 8
_TYPE_ARRAY = 9
_SCALAR_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
# Keys and general.* strings are short; a larger length means a corrupt header.
_MAX_STRING_BYTES = 1 << 20
_MAX_GENERAL_KEYS = 64


def _read_exact(f: BinaryIO, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError("GGUF header ended early")
    return data


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(f, 4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _read_string(f: BinaryIO) -> str:
    size = _read_u64(f)
    if size > _MAX_STRING_BYTES:
        raise ValueError("GGUF string is too long")
    return _read_exact(f, size).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, value_type: int) -> Any:
    if value_type == _TYPE_STRING:
        return _read_string(f)
    if value_type == _TYPE_ARRAY:
        item_type = _read_u32(f)
        count = _read_u64(f)
        if item_type == _TYPE_STRING:
            for _ in range(count):
                _read_string(f)
        elif item_type in _SCALAR_FORMATS:
            f.seek(count * struct.calcsize(_SCALAR_FORMATS[item_type]), 1)
        else:
            raise ValueError(f"Unsupported GGUF array item type: {item_type}")
        # Arrays are skipped; callers only need scalar and string values.
        return None
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF value type: {value_type}")
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def _read_kv_count(f: BinaryIO) -> int:
    """Check the GGUF header and return its key-value count."""
    if _read_exact(f, 4) != GGUF_MAGIC:
        raise ValueError("Not a GGUF file")
    version = _read_u32(f)
    if version < 2:
        raise ValueError(f"Unsupported GGUF version: {version}")
    _read_u64(f)  # tensor count
    return _read_u64(f)


def _skip_string(f: BinaryIO) -> None:
    # Tokenizer vocabularies hold any length, so only the length is read.
    f.seek(_read_u64(f), 1)


def _skip_value(f: BinaryIO, value_type: int) -> None:
    if value_type == _TYPE_STRING:
        _skip_string(f)
        return
    if value_type == _TYPE_ARRAY:
        item_type = _read_u32(f)
        count = _read_u64(f)
        if item_type == _TYPE_STRING:
            for _ in range(count):
                _skip_string(f)
            return
        fmt = _SCALAR_FORMATS.get(item_type)
        if fmt is None:
            raise ValueError(f"Unsupported GGUF array item type: {item_type}")
        f.seek(count * struct.calcsize(fmt), 1)
        return
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF value type: {value_type}")
    f.seek(struct.calcsize(fmt), 1)


def read_gguf_general_metadata(path: str) -> Dict[str, Any]:
    """Return the general.* values at the start of a GGUF file.

    GGUF writers put the general.* keys first, so reading stops at the first
    other key. Array values are skipped. Raises OSError or ValueError when the
    file cannot be read as GGUF version 2 or later.
    """
    metadata: Dict[str, Any] = {}
    with open(path, "rb") as f:
        kv_count = _read_kv_count(f)
        for _ in range(min(kv_count, _MAX_GENERAL_KEYS)):
            key = _read_string(f)
            if not key.startswith("general."):
                break
            value = _read_value(f, _read_u32(f))
            if value is not None:
                metadata[key] = value
    return metadata


def read_gguf_chat_template(path: str) -> Optional[str]:
    """Return the tokenizer.chat_template string, or None when the file has none.

    The template follows the tokenizer vocabulary, so every value before it is
    skipped without being decoded. Raises OSError or ValueError when the file
    cannot be read as GGUF version 2 or later.
    """
    with open(path, "rb") as f:
        kv_count = _read_kv_count(f)
        for _ in range(kv_count):
            key = _read_string(f)
            value_type = _read_u32(f)
            if key == CHAT_TEMPLATE_KEY:
                if value_type != _TYPE_STRING:
                    raise ValueError(f"{CHAT_TEMPLATE_KEY} is not a string")
                return _read_string(f)
            _skip_value(f, value_type)
    return None


def is_gguf_adapter(path: str) -> bool:
    """Return True when the GGUF file declares itself an adapter, such as a LoRA."""
    try:
        return read_gguf_general_metadata(path).get("general.type") == "adapter"
    except (OSError, ValueError, struct.error):
        # Unreadable files are treated as models, as before; loading reports the real error.
        return False
