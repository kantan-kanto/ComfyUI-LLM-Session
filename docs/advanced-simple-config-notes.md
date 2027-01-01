# Advanced Simple Config Implementation Rules

- Status: Canonical
- Last reviewed: 2027-01-01
- Update when: Advanced Simple config support expands, validation rules change, or new advanced parameter categories are added.

This document defines maintainer-facing implementation rules and review points
for adding advanced parameters to Simple-node JSON config.

`ADVANCED_PARAMETERS.md` is the user-facing reference for advanced parameters
that are actually supported. This document is for implementation decisions,
validation rules, compatibility cautions, and future expansion criteria.

## Purpose

The Simple nodes read a JSON config file through `config_path`. This makes them
a natural place to expose advanced options without adding more controls to the
ComfyUI node UI.

Advanced Simple config should remain intentionally narrow. Each new parameter
must have a concrete use case, a clear runtime destination, validation rules,
tests, and user-facing documentation after it becomes supported.

## Current Supported Surface

Implemented behavior:

- `qwen3.8.reasoning_effort` accepts `xhigh`, `medium`, or `low`, defaults to
  `medium`, and is applied as a node-owned system instruction only when
  Qwen3.8 thinking is enabled.
- Qwen3.8 is an independent config family and never falls back to the
  `qwen3.5` entry.
- `qwen4.reasoning_effort` accepts `xhigh`, `high`, or `low`. Valid values are
  written to the `qwen4` chat-handler and text-builder overrides; invalid
  values, including `off`, warn and are omitted, so the map default `high`
  applies. The effort reaches the Qwen4 chat template only when Qwen4 thinking
  is enabled; otherwise the template receives `off`. Qwen4 never reads the
  `qwen3.8` entry.
- `qwen3.8.official_sampling_override`, `qwen4.official_sampling_override`,
  and `gemma4.official_sampling_override` default to `false`. When enabled, the
  selected model's documented recommendation is overlaid after model-family
  detection and before normal generation.
- Qwen3.8 and Qwen4 choose their official profile from their own
  `enable_thinking`; Gemma 4 replaces
  only the three parameters present in its documented recommendation.
- Dialogue Cycle resolves official sampling independently for model A and model
  B. Summary generation and KV-cache prompt signatures are unchanged.
- `advanced_generation_kwargs.image_max_pixels` sets the IMAGE downscale limit
  for Session Chat (Simple). It is node-side preprocessing, so it is read
  separately and never forwarded to the backend with the other generation
  kwargs. It defaults to `262144`, is clamped to `65536`-`4194304`, and falls
  back to the default with a warning when it is not an integer. The value is
  threaded to `build_chat_messages()`; Dialogue Cycle does not read it. KV state
  is unaffected because KV restore and save are skipped for media turns.
- Per-image vision token limits are not Simple config keys. Gemma 4 uses a
  fixed `image_max_tokens: 512` chat-handler kwarg, so `image_max_pixels` is the
  single user-facing image detail control. See `model-specific-parameter-flow.md`.
- `advanced_backend_kwargs` accepts `n_batch` and `n_ubatch` as JSON integers
  and passes explicitly configured values to `Llama(...)` through
  `GGUFModelManager.load_model()` for both Simple nodes; Dialogue Cycle uses
  the same values for model A and model B. Values below `512` are raised to
  `512` because Gemma 4 `image_max_tokens` is fixed at 512. Non-integer values
  are omitted with a warning, and the node warns when the backend will limit
  `n_ubatch` to `n_ctx` or `n_batch`.
- Backend kwargs are part of the model-load signature, so changing them reloads
  the model. They are not part of the history model signature, the KV-state
  signature, or the disk-cache key, and they are never forwarded to generation.
- `advanced_backend_kwargs.verbosity` accepts JSON integers `0`-`5` and
  `advanced_backend_kwargs.logits_all` accepts JSON booleans; other values are
  omitted with a warning. When unset, `load_model()` keeps `verbose=False` and
  `logits_all=True` for Vision loads only. An explicit `logits_all` applies to
  Vision and text-only loads.
- `advanced_backend_kwargs.load_mode` accepts the JSON integers `-1` (auto), `0`
  (no mmap), and `1` (mmap); other values are omitted with a warning, not
  clamped, because the numbers name modes. The mlock modes are left out because
  they pin the model in RAM that other ComfyUI models need, and direct I/O
  because it has not been tested. The sample file keeps it `null`, since its
  `n_gpu_layers: 0` suits mmap.
- No unsupported-keyword fallback exists for `n_batch`, `n_ubatch`, or
  `logits_all`; they are long-standing `Llama(...)` arguments. Some builds do
  not have `load_mode` or `verbosity`, so an unexpected-keyword `TypeError`
  naming one of them retries the load without that key and logs the fallback.
  If a retry fails for another reason, the original error is raised with the
  retry error as its cause. Other errors are not swallowed.
- Explicit backend kwargs are recorded in each turn's history `params` as
  `advanced_backend_kwargs`.
- `<family>.lora_adapters` is read from each model-family entry, such as
  `qwen4`, not from a top-level advanced section, because an adapter belongs to
  one model architecture. Each entry allows only `path` and `scale`. `path` must
  be a `.gguf` path relative to the LLM model roots; `scale` defaults to `1.0`
  and is clamped to `0.0`-`2.0`. Entries with an invalid path or scale, and
  duplicate paths, are skipped with a warning; at most 4 entries are kept.
- `GGUFModelManager.load_model()` picks the list of the detected model family,
  loads each file with `Llama.load_lora()`, and replaces the instance's `eval`
  so that every evaluation without explicit `active_loras` applies them.
  llama-cpp-python detaches adapters on any `eval()` that passes no
  `active_loras`, and the KV prefix prefill and multimodal text chunks never
  pass them, so applying adapters per call would miss those paths. Summary
  generation therefore uses the adapters too; this is a model-weight setting,
  not a generation option copied into summaries.
- The resolved adapters (absolute path and scale) are part of the model-load
  signature, so a change reloads the model, and unloading clears the in-memory
  KV state. They are added to the disk-cache key only when present, so caches
  without adapters keep their folder. They are not part of the KV-state
  signature, which the reload already covers.
- Before a model with adapters is released (reload, Unload node, shutdown, or a
  load error), the node detaches them from the context and frees them with
  `unload_all_loras()`. llama-cpp-python 0.4.10 `LlamaModel.close()` frees the
  model before its adapters, while llama.cpp frees adapters with the model, so
  the later `llama_adapter_lora_free()` read freed memory (Windows access
  violation on unload).
- A missing file, a GGUF whose `general.type` is not `adapter`, a `load_lora()`
  failure, or a backend without `load_lora`/`eval(active_loras=...)` raises an
  error and closes the model; there is no silent fallback to the base model.
- The applied adapters are recorded in each turn's history `params` as
  `lora_adapters` (config path and scale).
- Adapter GGUF files are excluded from the model list by their
  `general.type` metadata (`core/gguf_metadata.py`).

- `advanced_generation_kwargs` accepts `seed`, `top_k`, `min_p`, and
  `present_penalty` from Simple config and passes explicitly configured values
  to normal generation.
- `advanced_summary_generation_kwargs.seed` is read separately and passed to
  summary generation.
- Summary generation does not inherit normal advanced generation kwargs
  implicitly.
- Missing, `null`, or invalid values are omitted. The node does not inject
  backend defaults for omitted advanced generation kwargs.
- `top_k` accepts integers greater than or equal to zero, `min_p` accepts
  `0.0` through `1.0`, and `present_penalty` accepts `0.0` through `2.0`.
- Other advanced keys in the example are not read yet. They are ignored, with a
  warning when `log_level` is not `minimal`.
- Explicit advanced kwargs accepted by node validation are recorded in each
  turn's history `params`; backend defaults are not synthesized into history.
  A value remains recorded if runtime compatibility fallback later removes its
  rejected keyword.
- If a backend raises an exact unexpected-keyword `TypeError` for `top_k`,
  `min_p`, or `present_penalty`, generation retries without only the rejected
  key and logs the compatibility fallback. Other `TypeError` cases retain the
  existing behavior and are not swallowed.

For strict reproducibility with `advanced_generation_kwargs.seed`, use
`runtime_cache: "off"`. Real-machine testing showed that `LlamaTrieCache` can
change deterministic output even when the same seed, prompt, model, and media
are used. Keeping the loaded model instance is not the issue by itself; the
runtime cache mode is the relevant difference.

## Candidate Config Shape

`config/simple_advanced.example.json` is the staging place for future advanced
Simple config ideas. It may include the normal `simple_defaults.json` settings
plus optional advanced sections for generation-time and backend-load-time
parameters.

The intended top-level split is:

```json
{
  "schema_version": 1,
  "advanced_generation_kwargs": {
    "seed": null,
    "top_k": 40,
    "min_p": 0.05,
    "present_penalty": 0.0,
    "typical_p": null,
    "mirostat_mode": null,
    "mirostat_tau": null,
    "mirostat_eta": null
  },
  "advanced_summary_generation_kwargs": {
    "seed": null,
    "temperature": null,
    "top_p": null,
    "top_k": null,
    "min_p": null,
    "typical_p": null
  },
  "advanced_backend_kwargs": {
    "n_batch": null,
    "n_ubatch": null,
    "verbosity": null,
    "logits_all": null,
    "ctx_checkpoints": null,
    "checkpoint_on_device": null,
    "log_filters": null
  }
}
```

Section meanings:

- `advanced_generation_kwargs`: runtime generation options for
  `create_completion()` / `create_chat_completion()`, such as `seed` and
  sampling controls. `image_max_pixels` is the exception: it controls
  node-side IMAGE downscaling and is not forwarded.
- `advanced_summary_generation_kwargs`: summary-generation options needed for
  reproducibility or future summary-specific sampling behavior.
- `advanced_backend_kwargs`: model-load/backend options passed to `Llama(...)`,
  such as batch sizes, checkpoint, or backend logging controls.

Example-only keys are not supported until they are explicitly read, validated,
tested, and documented.

## Design Rules For Adding Advanced Parameters

Add a new advanced parameter only when all of these are true:

1. There is a concrete maintainer or user need.
2. The target runtime API and call path are known.
3. Backend-version, model-family, and device-dependent behavior is understood
   enough to document the risk.
4. The parameter can be allowlisted rather than passed through broadly.
5. Invalid values can be omitted or rejected predictably.
6. Tests can prove that the Simple config value reaches the intended runtime
   path.

Do not add broad pass-through surfaces only because the backend accepts arbitrary
kwargs. A broad surface increases issue triage cost and can make backend-specific
failures look like node bugs.

## Validation And Compatibility Rules

Use an explicit allowlist for each advanced section. The allowlists are the
tables in `core/simple_config_schema.py`; a new key starts with a row there,
which also gives it a control in `LLM Session Config (Simple)`.

For each supported key:

- Validate type.
- Clamp numeric values where a safe range is known.
- Omit `null` values.
- Omit missing values.
- Treat invalid values as omitted unless there is a strong reason to fail fast.
- Warn about unsupported keys when `log_level` is not `minimal`.
- Keep warning text clear that unsupported example keys are intentionally ignored.

Prefer narrow, allowlisted parsers over generic dictionary forwarding. Generic
forwarding should be considered only after enough keys share the same validation,
warning, history, and fallback behavior.

## Summary Generation Rules

Summary generation has its own advanced section.

Do not implicitly copy normal generation options into summary generation. If a
user wants fixed summary sampling or other summary-specific behavior, they should
set `advanced_summary_generation_kwargs` explicitly.

When adding summary advanced parameters:

- Preserve current summary defaults unless the key is explicitly configured.
- Test normal generation and summary generation separately.
- Record applied summary advanced kwargs separately in history params.
- Update `ADVANCED_PARAMETERS.md` with summary-specific usage notes.

## Backend Fallback Rules

Backend kwargs are especially version-, build-, model-, and device-dependent.

If broader backend kwargs are added later, targeted fallback should be considered
only for clearly identified unsupported-keyword `TypeError` cases. Avoid catching
all backend failures and retrying with silently reduced options, because that can
hide real model-load or generation errors.

When fallback is implemented:

- Log or warn which key was removed unless `log_level` suppresses it.
- Retry only when the error clearly identifies an unsupported keyword.
- Preserve the original error if fallback also fails.
- Add regression tests for both supported and unsupported backend versions where
  practical.

## History Recording Rules

Applied advanced kwargs should be recorded in each turn's history `params`.

History records should show only explicitly configured values accepted by node
validation and sent toward the runtime path. Invalid, missing, `null`, or
unsupported keys should not appear as applied parameters. A compatibility
fallback may remove a rejected key for the successful retry without rewriting
the already assembled requested-parameter record.

When an official sampling profile is active, history records the effective
overridden values and `official_sampling_profile`. This is runtime metadata and
must not be forwarded to the generation backend.

When a parameter affects summary generation, record it in a summary-specific
history field or clearly separated summary advanced kwargs entry rather than
making it look like a normal generation parameter.

## Documentation Requirements

When a new advanced parameter becomes supported:

- Update `ADVANCED_PARAMETERS.md` with user-facing usage, examples, limitations,
  and reproducibility notes.
- Update `config/simple_advanced.example.json` if it should appear in the
  example config.
- Update this file if the new parameter changes implementation policy,
  validation policy, fallback behavior, or supported advanced sections.
- Add or update tests proving the Simple config value reaches the intended
  runtime path.

Do not document a parameter as supported in `ADVANCED_PARAMETERS.md` until it is
implemented, validated, and tested.

## Initial Seed-Only Decision

The first implemented advanced Simple config path intentionally supported only
`seed`. It was later expanded narrowly with `top_k`, `min_p`, and
`present_penalty` for documented Qwen and Gemma sampling recommendations.

Reasons:

- The maintainer did not need the other advanced parameters at the time.
- Many advanced options are backend-version, model, and device dependent.
- A broad pass-through surface would increase issue triage and support cost.

This remains the preferred expansion pattern: add one narrow, well-tested
parameter or parameter group at a time instead of opening a broad pass-through.
