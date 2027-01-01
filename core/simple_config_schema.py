# ComfyUI-LLM-Session
# Copyright (C) 2026 kantan-kanto (https://github.com/kantan-kanto)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Types, ranges and choices of the Simple JSON config keys.

The keys of each table are the allowlist of the matching config section, so a new
setting starts with one row here. A row describes the value for editing:

- ``type``: ``int``, ``float``, ``bool``, ``choice``, ``text``, ``loras`` or ``json``
- ``min`` / ``max`` / ``step``: editing range; ``max`` is a convenience limit unless
  the config loader enforces it
- ``choices``: accepted values in display order
- ``max_items``: most entries of a ``loras`` list; its other ranges describe ``scale``
- ``slider``: show as a slider
- ``multiline``: show as a multi-line text box
- ``nullable``: ``null`` means "not set", so the backend or node default applies

Validation stays in the config loader.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from .defaults import (
    LOG_LEVEL_OPTIONS,
    PERSISTENT_CACHE_OPTIONS,
    RUNTIME_CACHE_OPTIONS,
)

ADVANCED_BACKEND_LOAD_MODES: Tuple[int, ...] = (-1, 0, 1)
# Gemma 4 image_max_tokens is fixed at 512; llama.cpp aborts when one image exceeds n_ubatch.
ADVANCED_BACKEND_BATCH_MIN = 512
IMAGE_MAX_PIXELS_MIN = 65536
IMAGE_MAX_PIXELS_MAX = 4194304
LORA_ADAPTER_SCALE_DEFAULT = 1.0
LORA_ADAPTER_SCALE_MIN = 0.0
LORA_ADAPTER_SCALE_MAX = 2.0
LORA_ADAPTERS_MAX = 4

QWEN38_REASONING_EFFORTS: Tuple[str, ...] = ("xhigh", "medium", "low")
QWEN4_REASONING_EFFORTS: Tuple[str, ...] = ("xhigh", "high", "low")
INKLING2_REASONING_EFFORTS: Tuple[str, ...] = ("max", "xhigh", "high", "medium", "low", "minimal")
MUSE_GLIMMER_REASONING_EFFORTS: Tuple[str, ...] = ("xhigh", "high", "medium", "low")

FieldTable = Dict[str, Dict[str, Any]]

# Keys written directly in the top-level JSON object.
GENERAL_FIELDS: FieldTable = {
    "system_prompt": {"type": "text", "multiline": True},
    "max_tokens": {"type": "int", "min": 1, "max": 32768},
    "temperature": {"type": "float", "min": 0.0, "max": 2.0, "step": 0.01, "slider": True},
    "top_p": {"type": "float", "min": 0.05, "max": 1.0, "step": 0.01, "slider": True},
    "n_gpu_layers": {"type": "int", "min": -1, "max": 200},
    "tensor_split": {"type": "json"},
    "n_ctx": {"type": "int", "min": 512, "max": 131072, "step": 256},
    "max_turns": {"type": "int", "min": 0, "max": 200},
    "summarize_old_history": {"type": "bool"},
    "summary_chunk_turns": {"type": "int", "min": 1, "max": 50},
    "max_tokens_summary": {"type": "int", "min": 16, "max": 2048},
    "summary_max_chars": {"type": "int", "min": 200, "max": 20000},
    "dynamic_max_tokens": {"type": "bool"},
    "min_generation_tokens": {"type": "int", "min": 1, "max": 4096},
    "safety_margin_tokens": {"type": "int", "min": 0, "max": 2048},
    "persistent_cache": {"type": "choice", "choices": PERSISTENT_CACHE_OPTIONS},
    "runtime_cache": {"type": "choice", "choices": RUNTIME_CACHE_OPTIONS},
    "log_level": {"type": "choice", "choices": LOG_LEVEL_OPTIONS},
    "suppress_backend_logs": {"type": "bool"},
    "repeat_penalty": {"type": "float", "min": 1.0, "max": 2.0, "step": 0.01, "slider": True},
    "repeat_last_n": {"type": "int", "min": 0, "max": 4096},
    "rewrite_continue": {"type": "bool"},
    "reset_session": {"type": "bool"},
    "stream_to_console": {"type": "bool"},
    "system_prompt_A": {"type": "text", "multiline": True},
    "system_prompt_B": {"type": "text", "multiline": True},
}

_SEED_FIELD: Dict[str, Any] = {"type": "int", "min": -1, "max": 4294967295, "nullable": True}

# Keys of the advanced_* objects.
ADVANCED_SECTION_FIELDS: Dict[str, FieldTable] = {
    "advanced_generation_kwargs": {
        "seed": dict(_SEED_FIELD),
        "top_k": {"type": "int", "min": 0, "max": 1000, "nullable": True},
        "min_p": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "slider": True, "nullable": True},
        "present_penalty": {
            "type": "float", "min": 0.0, "max": 2.0, "step": 0.01, "slider": True, "nullable": True,
        },
        "image_max_pixels": {
            "type": "int", "min": IMAGE_MAX_PIXELS_MIN, "max": IMAGE_MAX_PIXELS_MAX, "nullable": True,
        },
    },
    "advanced_summary_generation_kwargs": {
        "seed": dict(_SEED_FIELD),
    },
    "advanced_backend_kwargs": {
        "n_batch": {"type": "int", "min": ADVANCED_BACKEND_BATCH_MIN, "max": 131072, "nullable": True},
        "n_ubatch": {"type": "int", "min": ADVANCED_BACKEND_BATCH_MIN, "max": 131072, "nullable": True},
        "load_mode": {"type": "choice", "choices": ADVANCED_BACKEND_LOAD_MODES, "nullable": True},
        "verbosity": {"type": "choice", "choices": (0, 1, 2, 3, 4, 5), "nullable": True},
        "logits_all": {"type": "choice", "choices": (False, True), "nullable": True},
    },
}

_BOOL_FIELD: Dict[str, Any] = {"type": "bool"}


def _family_fields(efforts: Tuple[str, ...] = (), *, official_sampling: bool = False) -> FieldTable:
    fields: FieldTable = {"enable_thinking": dict(_BOOL_FIELD)}
    if efforts:
        fields["reasoning_effort"] = {"type": "choice", "choices": efforts}
    if official_sampling:
        fields["official_sampling_override"] = dict(_BOOL_FIELD)
    return fields


# Keys of the model-family objects, such as "qwen4".
FAMILY_FIELDS: Dict[str, FieldTable] = {
    "qwen3.5": _family_fields(),
    "qwen3.8": _family_fields(QWEN38_REASONING_EFFORTS, official_sampling=True),
    "qwen4": _family_fields(QWEN4_REASONING_EFFORTS, official_sampling=True),
    "minicpm-v-4.6": _family_fields(),
    "gemma4": _family_fields(official_sampling=True),
    "inkling2": _family_fields(INKLING2_REASONING_EFFORTS, official_sampling=True),
    "muse-glimmer": _family_fields(MUSE_GLIMMER_REASONING_EFFORTS, official_sampling=True),
}

# Accepted in the object of every model family, including those not in FAMILY_FIELDS.
COMMON_FAMILY_FIELDS: FieldTable = {
    "lora_adapters": {
        "type": "loras",
        "max_items": LORA_ADAPTERS_MAX,
        "default": LORA_ADAPTER_SCALE_DEFAULT,
        "min": LORA_ADAPTER_SCALE_MIN,
        "max": LORA_ADAPTER_SCALE_MAX,
        "step": 0.01,
    },
}
