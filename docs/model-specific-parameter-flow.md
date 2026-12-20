# Model-Specific Parameter Flow

- Status: Canonical
- Last reviewed: 2026-12-20
- Update when: Model-family maps or parameter precedence behavior changes.

This document defines the implementation rules for model-family-specific
parameters. It exists to prevent configuration maps from becoming declarations
that are not actually consumed by a runtime path.

## Purpose

Model-specific parameters may affect different execution paths depending on how
the model is loaded and how messages are built. Adding a key to one map is not
enough by itself. The corresponding runtime path must read, validate, merge, and
consume that key.

Use this document when adding or changing:

- model-family detection or aliases
- chat handler kwargs
- text-only chat builder config
- summary text builder forced overrides
- Simple config per-model overrides
- backend compatibility fallbacks for unsupported handler kwargs

## Model Family Detection

Model-family-specific behavior starts with `_detect_model_family(model_path)`.
The detected family key is used to select entries from the model-specific maps.

When adding a new family or alias:

1. Add detection for the canonical family key.
2. Add aliases or filename patterns for known model naming variants.
3. Add tests that prove each expected filename resolves to the canonical key.
4. Keep map keys aligned with the canonical key returned by detection.

Detection should be conservative. If a filename cannot be confidently mapped to a
family, prefer no model-specific behavior over applying the wrong behavior.

## Runtime Paths

Model-specific parameters currently flow through three runtime paths.

### 1. Vision Chat Handler Path

This path is used when a model family is detected and an mmproj is available,
explicitly provided, or auto-detected so the model is loaded with vision support.

Flow:

1. `CHAT_HANDLER_KWARGS_MAP` defines built-in kwargs for each chat format.
2. `_load_available_chat_handlers()` builds handler factories from that map at
   module import time, then applies compatibility aliases only for handler
   classes that are missing from the installed backend.
3. `GGUFModelManager.load_model()` detects the model family from the model file
   name.
4. `_get_chat_handler_kwargs()` starts with
   `CHAT_HANDLER_KWARGS_MAP[model_family]`.
5. Per-model Simple config overrides are merged without replacing explicit
   override values with Full-node defaults.
6. `_instantiate_chat_handler()` passes the final kwargs to the backend handler.
7. Unsupported optional kwargs may be dropped only by targeted compatibility
   fallback logic.

Use this path for parameters consumed by llama-cpp-python chat handler classes,
such as `enable_thinking` or `image_min_tokens`.

### 2. Text-Only Builder Path

This path is used when the node runs without a vision chat handler and builds a
completion-style prompt in the node layer.

Flow:

1. `_build_text_chat()` detects the model family from the model path.
2. If the family exists in `TEXT_CHAT_BUILDER_CONFIG_MAP`, the map entry is
   copied into a local config dict.
3. Request-level `text_chat_builder_config` values are merged on top.
4. The builder consumes supported keys while constructing the prompt.

Use this path for parameters that affect text-only prompt construction, such as
whether thinking markup should be enabled or suppressed.

### 3. Summary Text Builder Forced Override Path

Summary generation may reuse text-chat prompt building, but it must be stable and
compact. Some model families need forced summary overrides even if the normal
request config differs.

Flow:

1. Summary helpers receive `SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP`.
2. The detected model family selects forced summary config.
3. Forced summary config wins over request-level text builder config for summary
   generation.
4. Normal generation config is not implicitly copied into summary generation.

Use this path for parameters that must be fixed during summary generation, such
as `enable_thinking: false`.

## Model-Specific Maps

### `CHAT_HANDLER_KWARGS_MAP`

Defines built-in kwargs for backend chat handler classes.

Current examples:

```python
CHAT_HANDLER_KWARGS_MAP = {
    "gemma4": {"enable_thinking": False, "image_max_tokens": 512},
    "minicpm-v-4.6": {"enable_thinking": False},
    "qwen2.5-vl": {"image_min_tokens": 1024},
    "qwen3-vl": {"image_min_tokens": 1024},
    "qwen3.5": {"enable_thinking": False, "image_min_tokens": 1024},
    "qwen3.8": {"enable_thinking": False, "image_min_tokens": 1024},
}
```

Only add keys that the target chat handler path can consume or safely ignore via
targeted fallback.

### `TEXT_CHAT_BUILDER_CONFIG_MAP`

Defines built-in config for text-only prompt construction.

Current examples:

```python
TEXT_CHAT_BUILDER_CONFIG_MAP = {
    "gemma4": {"enable_thinking": False},
    "minicpm-v-4.6": {"enable_thinking": False},
    "qwen3.5": {"enable_thinking": False},
    "qwen3.8": {"enable_thinking": False},
}
```

Only add keys that `_build_text_chat()` or its helpers explicitly consume.

### `SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP`

Defines forced model-specific config for summary text prompt construction.

Current examples:

```python
SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP = {
    "gemma4": {"enable_thinking": False},
    "minicpm-v-4.6": {"enable_thinking": False},
    "qwen3.5": {"enable_thinking": False},
    "qwen3.8": {"enable_thinking": False},
}
```

Forced summary overrides are intentionally stronger than request-level text
builder config during summary generation.

## Parameter Categories

### `enable_thinking`

`enable_thinking` may be consumed by all three runtime paths:

- chat handler kwargs for vision-capable handlers
- text-only builder config for completion-style prompts
- summary forced overrides for compact summary generation

When adding `enable_thinking` support for a new family, verify each path that can
run for that family. A model with both vision and text-only paths may need all
three map entries.

### `image_min_tokens`

`image_min_tokens` is currently a chat-handler kwarg for Qwen VL-style vision
handlers. It belongs in `CHAT_HANDLER_KWARGS_MAP` only unless a future text-only
or summary path explicitly consumes it.

Unsupported `image_min_tokens` should be handled by targeted backend fallback
only when the error clearly identifies that kwarg as unsupported.

### `image_max_tokens`

`image_max_tokens` is a chat-handler kwarg fixed at 512 for Gemma 4 in
`CHAT_HANDLER_KWARGS_MAP`. It is not configurable from Simple config; users
control image detail with `advanced_generation_kwargs.image_max_pixels`. It is
not a text-builder or summary-builder setting.

The value is 512 because Gemma 4 image tokens use non-causal attention, and
llama.cpp aborts the process when one image exceeds `n_ubatch`, which defaults
to 512 in llama-cpp-python. Simple config `advanced_backend_kwargs.n_batch` and
`n_ubatch` can raise the batch sizes but are clamped to at least 512, so the
fixed value stays safe.

Unsupported `image_max_tokens` is handled by the same targeted optional-kwarg
fallback as `image_min_tokens`.

### `reasoning_effort` (Qwen4)

Qwen4 `reasoning_effort` is a chat-template argument. It sits in the Qwen4
entries of `CHAT_HANDLER_KWARGS_MAP` and `TEXT_CHAT_BUILDER_CONFIG_MAP` with the
default `high`, and Simple config writes validated values into the `qwen4`
entries of both override maps. It is not the request-level `reasoning_effort`
field, which belongs to Qwen3.8 only.

`_qwen4_template_reasoning_effort()` resolves one effort from the family's
`enable_thinking` and `reasoning_effort`: `off` when thinking is disabled,
otherwise the configured effort. Both paths use it, so they never send the
conflicting pair that the Qwen4 template rejects.

### Future Parameters

For future parameters, first identify the runtime path:

- Backend handler constructor option: `CHAT_HANDLER_KWARGS_MAP`
- Text-only prompt construction option: `TEXT_CHAT_BUILDER_CONFIG_MAP`
- Summary-only forced behavior: `SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP`

Do not add a parameter to every map by default. Add it only to paths that consume
or intentionally force that behavior.

## Override Precedence

Model-specific values may come from multiple layers:

1. Explicit per-model Simple config overrides
2. Explicit Full-node UI input values
3. Simple built-in defaults / Full UI defaults
4. Built-in model-family fallback maps

Simple nodes may delegate to Full-node methods for compatibility, but Full-node
default arguments must not overwrite explicit Simple config overrides.

Merge helpers that apply UI defaults must preserve existing per-model override
values and only fill missing keys. Prefer helper names that make this rule
visible, such as names containing `preserving_explicit_overrides`.

## Backend Compatibility And Fallback

Backend chat handler signatures differ across llama-cpp-python versions and
handler classes.

Allowed compatibility behavior:

- Prefer `mmproj_path` for new handlers.
- Fall back to `clip_model_path` only when the TypeError clearly indicates
  `mmproj_path` is unsupported.
- Translate family settings into constructor kwargs with
  `_chat_handler_init_kwargs()` just before the handler is built. The model
  signature still uses the untranslated family kwargs, so a changed setting
  reloads the model.
- Drop unsupported optional kwargs such as `enable_thinking`,
  `image_min_tokens`, or `image_max_tokens` only when the TypeError clearly
  identifies that kwarg.
- Preserve unrelated TypeErrors and surface them as real failures.

Do not catch all handler construction failures and retry with silently reduced
config. Broad fallback can hide real backend, model, or path errors.

## Simple Config Interaction

Simple config may provide per-model overrides for supported model-specific
parameters. These overrides should be applied consistently to the runtime paths
that consume the parameter.

Rules:

- Treat Simple config values as explicit per-model overrides.
- Do not let Full-node default arguments replace explicit Simple config values.
- Coerce known value types before applying them to runtime maps.
- Ignore unsupported per-model keys unless a supported runtime path consumes
  them.
- Add regression coverage before changing merge precedence.

## Required Tests

When adding or changing a model-specific parameter, add focused tests for the
paths that can consume it.

Recommended coverage:

- model-family detection and alias matching
- chat handler kwargs selection
- handler compatibility fallback for unsupported kwargs, when relevant
- text-only builder consumption
- summary forced override precedence
- Simple config override precedence over Full-node defaults
- negative tests proving unrelated TypeErrors are not swallowed

Existing tests to use as patterns:

- `tests/test_model_family_aliases.py`
- `tests/test_model_specific_parameter_flow.py`
- `tests/test_input_type_defaults.py`
- `tests/services/test_turn_execution_service.py`

## Current Model Family Examples

### Gemma4

Gemma4 uses `enable_thinking` in all three maps:

```python
CHAT_HANDLER_KWARGS_MAP["gemma4"] = {"enable_thinking": False}
TEXT_CHAT_BUILDER_CONFIG_MAP["gemma4"] = {"enable_thinking": False}
SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["gemma4"] = {"enable_thinking": False}
```

This ensures vision chat handlers, text-only prompt building, and summary
generation all suppress thinking behavior by default.

In text-only mode `_build_gemma4_text_prompt()` renders the chat template from
the model GGUF with llama-cpp-python's `Jinja2ChatFormatter` and passes
`enable_thinking` to it. The template differs by GGUF: with thinking off, the
12B, 26B-A4B and 31B templates end the prompt with an empty thought channel
(`<|channel>thought\n<channel|>`) and the E2B and E4B templates do not; with
thinking on, the templates put `<|think|>` at the top of the system turn.
Rendering keeps each GGUF's own form. System messages are joined into one
leading system message, and no stop strings are returned because `<turn|>`
and `<eos>` are end-of-generation tokens. A GGUF without a chat template stops
with an error. Past model turns render without the empty thought channel, so
with those templates and `KV_cache` the next turn's prompt matches a saved
state only up to the previous answer.

### MiniCPM-V-4.6

MiniCPM-V-4.6 uses `enable_thinking` in all three maps:

```python
CHAT_HANDLER_KWARGS_MAP["minicpm-v-4.6"] = {"enable_thinking": False}
TEXT_CHAT_BUILDER_CONFIG_MAP["minicpm-v-4.6"] = {"enable_thinking": False}
SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["minicpm-v-4.6"] = {"enable_thinking": False}
```

The chat-handler entry applies only to Vision mode. The text-builder entries
apply to Text-only completion-style prompts and summary generation.

### Qwen VL Families

Qwen VL-style vision handlers use `image_min_tokens`:

```python
CHAT_HANDLER_KWARGS_MAP["qwen2.5-vl"] = {"image_min_tokens": 1024}
CHAT_HANDLER_KWARGS_MAP["qwen3-vl"] = {"image_min_tokens": 1024}
```

`image_min_tokens` is not a text-builder or summary-builder setting.

### Qwen3.5-Compatible Families

Qwen3.5 and Qwen3.6 normalize to the canonical `qwen3.5` family. Qwen3.8
normalizes to the separate canonical `qwen3.8` family so its Simple config does
not inherit Qwen3.5 settings. Both canonical families use
`Qwen35ChatHandler` and all three maps:

```python
CHAT_HANDLER_KWARGS_MAP["qwen3.5"] = {
    "enable_thinking": False,
    "image_min_tokens": 1024,
}

TEXT_CHAT_BUILDER_CONFIG_MAP["qwen3.5"] = {
    "enable_thinking": False,
}

SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["qwen3.5"] = {
    "enable_thinking": False,
}

CHAT_HANDLER_KWARGS_MAP["qwen3.8"] = {
    "enable_thinking": False,
    "image_min_tokens": 1024,
}

TEXT_CHAT_BUILDER_CONFIG_MAP["qwen3.8"] = {
    "enable_thinking": False,
}

SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["qwen3.8"] = {
    "enable_thinking": False,
}
```

This combines the Qwen VL-style image token budget with thinking suppression for
text-only and summary prompt building.

Qwen3.8 `reasoning_effort` is a node-owned prompt policy, not a chat-handler
kwarg. The service builds a transient effective system prompt for normal and
retry generation and supplies the same value to the KV-state signature. The
original system prompt remains in history, and summary generation does not add
the reasoning instruction because summary thinking is forced off.

### Qwen4

Qwen4 normalizes to its own canonical `qwen4` family (`qwen4`, `qwen-4`,
`qwen_4`). Vision mode uses `GenericMTMDChatHandler`, which renders the chat
template embedded in the GGUF:

```python
CHAT_HANDLER_KWARGS_MAP["qwen4"] = {
    "enable_thinking": False,
    "reasoning_effort": "high",
    "image_min_tokens": 1024,
}

TEXT_CHAT_BUILDER_CONFIG_MAP["qwen4"] = {
    "enable_thinking": False,
    "reasoning_effort": "high",
}

SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["qwen4"] = {
    "enable_thinking": False,
}
```

`_chat_handler_init_kwargs()` turns the handler entry into
`chat_format=None`, `image_min_tokens`, and
`extra_template_arguments={"reasoning_effort": <effort>}`. The text-only
builder reproduces the same template: an effort-only system block, the messages,
and `<think>` or `<think></think>` at the end. Summary generation forces the
effort to `off`.

### Inkling 2

Inkling 2 normalizes to the canonical `inkling2` family (`inkling-2`,
`inkling2`, `inkling_2`). Its effort is a chat-template argument, like Qwen4:

```python
CHAT_HANDLER_KWARGS_MAP["inkling2"] = {
    "enable_thinking": False,
    "reasoning_effort": "high",
}

TEXT_CHAT_BUILDER_CONFIG_MAP["inkling2"] = {
    "enable_thinking": False,
    "reasoning_effort": "high",
}

SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["inkling2"] = {
    "enable_thinking": False,
}
```

Simple config writes validated `inkling2.reasoning_effort` values (`max`,
`xhigh`, `high`, `medium`, `low`, `minimal`) into both override maps.
`_inkling2_template_reasoning_effort()` resolves one effort for both paths:
`none` when thinking is disabled, otherwise the configured effort.

The template ignores `add_generation_prompt` and leaves the assistant header to
the model. With thinking off, both paths end the prompt with the answer header
`<|message_model|><|content_text|>`, so the model answers without thinking. In
Vision mode `_chat_handler_init_kwargs()` receives the model path, reads
`tokenizer.chat_template` from the GGUF with
`core.gguf_metadata.read_gguf_chat_template()`, and passes it with that header
appended as `chat_format`. With thinking on it passes `chat_format=None`, which
renders the embedded template unchanged. Either way only
`extra_template_arguments={"reasoning_effort": <effort>}` carries the effort.
The import-time factories have no model path and get `chat_format=None`; they
only mark the family as available. The text-only builder reproduces the same
template and returns no stop strings: generation ends at the EOS token
`<|content_model_end_sampling|>`.

With thinking on, the thinking and the answer are separated only by control
tokens, which llama-cpp-python drops from the output text. The node injects
`_separate_inkling2_reasoning()` into services as the `separate_token_reasoning`
dependency. Right after generation, before reasoning stripping, it reads the
context tokens and uses `core.reasoning_tokens.split_answer_after_reasoning()`
to keep the text after the first answer header that follows the last
`<|content_thinking|>`. Other families pass through unchanged.

### Muse Glimmer

Muse Glimmer normalizes to the canonical `muse-glimmer` family
(`muse-glimmer`, `muse_glimmer`, `museglimmer`). Its template sends each
assistant message to a recipient: thinking to `self`, the answer to `user`.
The generation prompt stops at `<|start|>assistant`. Its effort is a
chat-template argument, like Inkling 2:

```python
CHAT_HANDLER_KWARGS_MAP["muse-glimmer"] = {
    "enable_thinking": False,
    "reasoning_effort": "medium",
}

TEXT_CHAT_BUILDER_CONFIG_MAP["muse-glimmer"] = {
    "enable_thinking": False,
    "reasoning_effort": "medium",
}

SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP["muse-glimmer"] = {
    "enable_thinking": False,
}
```

Simple config writes validated `muse-glimmer.reasoning_effort` values (`xhigh`,
`high`, `medium`, `low`) into both override maps.
`_muse_glimmer_reasoning_effort()` resolves one effort for both paths: `off`
when thinking is disabled, otherwise the configured effort. The template has
no off value and raises an error for anything other than `low`, `medium`,
`high` or `xhigh`, so `_muse_glimmer_template_effort()` passes `low` for `off`.
With thinking off both paths write the answer recipient ` to=user<|message|>`
after the generation prompt, so the model answers without thinking and `low`
goes unused. History records `off`.

Vision mode uses `GenericMTMDChatHandler`. With thinking off
`_chat_handler_init_kwargs()` receives the model path, reads
`tokenizer.chat_template` from the GGUF with
`core.gguf_metadata.read_gguf_chat_template()`, and passes it with the answer
recipient appended as `chat_format`. With thinking on it passes
`chat_format=None`, which renders the embedded template unchanged. Either way
only `extra_template_arguments={"reasoning_effort": <template effort>}` carries
the effort. The import-time factories have no model path and get
`chat_format=None`.

Unlike the other text-only builders, `_build_muse_glimmer_text_prompt()` does
not reproduce the template by hand. Its system message holds fixed lines, the
current date and a recipient list, and its content is escaped, so the builder
renders the GGUF template unchanged with llama-cpp-python's
`Jinja2ChatFormatter`, the environment the Vision handler uses, and appends the
answer recipient with thinking off. It passes an empty `bos_token` because
`create_completion` adds BOS when it tokenizes the prompt. The compiled
formatter is cached per model path and reread when the file's size or
modification time changes. No stop strings are returned: the answer ends with
`<|eot|>`, an end-of-generation token, while a thinking message ends with
`<|eom|>`, which does not stop generation.

With thinking on, the model writes ` to=self<|message|>` and its thinking,
then `<|start|>assistant to=user<|message|>` and its answer. `<|start|>` and
`<|message|>` are ordinary tokens, so these headers stay in the output text;
`<|eom|>` decodes to no text. The node injects `_separate_model_reasoning()`
into services as the `separate_token_reasoning` dependency. For Muse Glimmer
it calls `core.reasoning_tokens.split_answer_by_recipient()`, which keeps the
text of the last message to `user`. Output that does not start with a recipient
header, as with thinking off, passes through unchanged. Inkling 2 output goes
to `_separate_inkling2_reasoning()`; other families pass through unchanged.

## Checklist For Adding A Model-Specific Parameter

Before adding a key to any model-specific map:

1. Identify the canonical model family key returned by `_detect_model_family()`.
2. Identify the runtime path that will consume the parameter.
3. Add the key only to the map or maps used by that path.
4. Add or update Simple config override handling if users may override it.
5. Ensure merge precedence preserves explicit per-model overrides.
6. Add backend compatibility fallback only for known unsupported-keyword cases.
7. Add tests for each runtime path the parameter affects.
8. Update this document if the parameter introduces a new category or rule.
9. Update user-facing documentation only if the parameter becomes configurable by
   users.
