# Parameters and Advanced Usage

This document describes all configurable parameters used by **ComfyUI-LLM-Session**.
It is intended as a reference for advanced users.

---

## General Session Parameters

### history_dir
Directory used to store:
- conversation history
- automatic summaries
- session-scoped prompt cache files

Using the same `history_dir` allows conversations to persist across executions.

### reset_session
Overwrites the history and summary files associated with the session name, and resets per-session KV state.

`reset_session` does not delete `LlamaDiskCache`. Reusing the same `session_id` keeps the same disk-cache namespace.

---

## Generation Parameters

### max_tokens
Maximum number of tokens generated per turn.

- Small values: faster, may truncate output
- Large values: slower, more complete responses
- Full UI range: `1` to `32768`
- Simple-node default: `512` unless overridden in `config/simple_defaults.json`

Typical values:
- CPU: 256–512
- Long-form generation or editing: 2048–8192, if the model and memory budget allow it

---

### n_ctx
Maximum context length passed to the model.

- Full UI range: `512` to `131072`
- Simple-node default: `4096` unless overridden in `config/simple_defaults.json`
- `n_ctx` must be large enough to hold the prompt, conversation history, chat template overhead, safety margin, and the requested `max_tokens`.

Typical values:
- CPU: 4096
- `max_tokens=8192`: use at least `n_ctx=16384` for short prompts; `24576` or `32768` is safer when conversation history or long source text is included.

---

### n_gpu_layers
Number of model layers offloaded to GPU.

Default:
- `0` (matches `llama-cpp-python` default)

Values:
- `0`: CPU-only
- `-1`: all layers are offloaded
- positive integer: offload up to that many layers

Recommended usage:
- Increase gradually and find a stable value for your VRAM budget.
- If model loading fails, reduce `n_gpu_layers`.
- If a large model runs out of memory while loading with `-1` on an integrated
  GPU, try `advanced_backend_kwargs.load_mode: 0` in Simple-node JSON. See
  [ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md).

---

### tensor_split
Advanced Simple-node setting for multi-GPU llama.cpp / llama-cpp-python environments.

This setting is read from the Simple-node JSON config (`config/simple_defaults.json`
or a file selected with `config_path`). Leave it as `null` or omit it to use the
llama.cpp default behavior.

Although `tensor_split` is conceptually an advanced backend setting, it is
currently kept as a root-level Simple-node JSON config key for backward
compatibility.

Examples:

```json
"tensor_split": [1.0, 0.0]
```

2 visible GPUs:
- `[1.0, 0.0]`: use GPU 0 for llama.cpp model offload
- `[0.0, 1.0]`: use GPU 1 for llama.cpp model offload
- `[1.0, 1.0]`: split across GPU 0 and GPU 1

3 visible GPUs:
- `[1.0, 0.0, 0.0]`: use GPU 0
- `[0.0, 1.0, 0.0]`: use GPU 1
- `[0.0, 0.0, 1.0]`: use GPU 2
- `[1.0, 1.0, 1.0]`: split across all three GPUs

Notes:
- `tensor_split` applies to GPUs visible to the current ComfyUI process.
- If `CUDA_VISIBLE_DEVICES` is set, physical GPU numbers may differ from the internal GPU order. For example, `CUDA_VISIBLE_DEVICES=1,0` makes physical GPU 1 appear as internal GPU 0.
- `n_gpu_layers` must be greater than `0` or `-1` for GPU offload to happen.

---

### temperature / top_p
Sampling parameters controlling randomness.

- Lower values: more deterministic
- Higher values: more diverse

---

### repeat_penalty / repeat_last_n
Used to reduce repetitive (echo) outputs.

Typical values:
- repeat_penalty: 1.1–1.15
- repeat_last_n: 256–512

---

### enable_thinking
Controls thinking / reasoning output for supported chat formats.

Default:
- `false`

Currently supported formats:
- Qwen3.5 / Qwen3.6 compatibility path
- Qwen3.8
- Qwen4
- Gemma 4
- MiniCPM-V 4.6
- Inkling 2
- Muse Glimmer

Full nodes expose this as an optional UI setting. Simple nodes can override it in `config/simple_defaults.json`:

```json
"qwen3.5": {
  "enable_thinking": false
},
"qwen3.8": {
  "enable_thinking": false,
  "reasoning_effort": "medium",
  "official_sampling_override": false
},
"qwen4": {
  "enable_thinking": false,
  "reasoning_effort": "high",
  "official_sampling_override": false
},
"gemma4": {
  "enable_thinking": false,
  "official_sampling_override": false
},
"minicpm-v-4.6": {
  "enable_thinking": false
},
"inkling2": {
  "enable_thinking": false,
  "reasoning_effort": "high",
  "official_sampling_override": false
},
"muse-glimmer": {
  "enable_thinking": false,
  "reasoning_effort": "medium",
  "official_sampling_override": false
}
```

When disabled, the node asks the supported model/chat handler not to expose thinking output. This behavior still depends on the model, chat handler, and `llama-cpp-python` build, so some models may still emit internal channel text.

By default, the node does not automatically change sampling settings with
thinking mode. For Qwen3.8, Qwen4, Gemma 4, Inkling 2, and Muse Glimmer recommended sampling values and their
Simple JSON mapping, see [ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md).

Simple JSON can opt into automatic model-specific sampling with
`official_sampling_override: true`. For Qwen3.8 and Qwen4, `enable_thinking` selects the
thinking or non-thinking recommendation. The default is `false`.

For Qwen3.8, `reasoning_effort` accepts `xhigh`, `medium`, or `low` in Simple
JSON config. Its node default is `medium`; the setting has no effect when
`enable_thinking` is false. Qwen3.5 settings are not used as a fallback for
Qwen3.8.

For Qwen4, `reasoning_effort` accepts `xhigh`, `high`, or `low` in Simple JSON
config. Its default is `high` and it applies only when `enable_thinking` is
true; with `enable_thinking: false` the model runs with reasoning effort `off`.
Full nodes use `high` when their `enable_thinking` input is true. Qwen3.8
`reasoning_effort` values are not used for Qwen4.

For Inkling 2, `reasoning_effort` accepts `max`, `xhigh`, `high`, `medium`,
`low`, or `minimal` in Simple JSON config. Its default is `high` and it applies
only when `enable_thinking` is true; with `enable_thinking: false` the template
runs at effort `none` and the node starts the answer in the prompt, so the
model answers without thinking. Its thinking and answer are separated only by
control tokens; the node keeps only the answer, but `stream_to_console` prints
both joined. See [ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md).

For Muse Glimmer, `reasoning_effort` accepts `xhigh`, `high`, `medium`, or
`low` in Simple JSON config. Its default is `medium` and it applies only when
`enable_thinking` is true; with `enable_thinking: false` the node writes the
answer recipient into the prompt, so the model answers without thinking. Its
thinking and answer are separate messages whose headers stay in the output
text; the node keeps only the answer, but `stream_to_console` prints
everything. See [ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md).

Gemma 4 note:

When using Gemma 4 E2B / E4B with an mmproj loaded, the current JamePeng `Gemma4ChatHandler` appears to require thinking mode to be enabled. In that case, disabling thinking may not work as expected.

---

## Media Input

`LLM Session Chat` and `LLM Session Chat (Simple)` expose optional Autogrow
media inputs for the current user turn. `media_0` is initially visible;
connecting it reveals `media_1`, and the sequence can grow to nine connectors.
Inputs are processed in numeric connector order. ComfyUI builds without the V3
Autogrow API retain the legacy single `media` connector.

Supported inputs:

- `IMAGE`: sent as one `image_url` message part
- `IMAGE` batch: sent as multiple `image_url` message parts
- ComfyUI `AUDIO`: accepted only when the selected model is detected as
  Gemma 4; the node encodes the audio object as WAV and sends it as an
  `input_audio` message part

Multiple connectors may contain separate IMAGE batches or a mixture of IMAGE
and AUDIO inputs. IMAGE batches are flattened into individual `image_url`
parts. For turns containing AUDIO, the text part is placed before all media
parts; the media parts otherwise preserve connector order.

### Referring To Connected Media In Prompts

Connector names such as `media_0` and `media_1` are UI/workflow identifiers;
they are not inserted into the prompt or sent to the model as labels. Refer to
media by its presented order and type instead:

- `Compare the first image with the second image.`
- `Describe the image, then summarize the first audio clip.`
- `1枚目の画像と2枚目の画像の違いを説明してください。`
- `画像の内容を踏まえて、最初の音声を要約してください。`

Images are numbered after IMAGE batches are flattened. For example, if
`media_0` contains a three-image batch and `media_1` contains one image, the
image from `media_1` is the fourth image presented to the model. Audio clips
follow the connector order among AUDIO inputs. Do not rely on writing
`media_0` in the prompt unless the prompt itself separately defines what that
name means; the model does not otherwise know the connector name.

For Gemma 4 media turns, the current JamePeng `Gemma4ChatHandler` still expects
a valid `clip_model_path`, so configure a matching mmproj file even when testing
Gemma 4 12B Unified AUDIO input.

Unsupported media inputs stop execution with an explicit error. AUDIO input for
non-Gemma 4 models is also rejected explicitly.

Media input is turn-local. Raw media is not saved to session history. When media
is present, KV state restore/save is disabled for that turn to avoid reusing
state across different multimodal contexts.

When an older workflow is loaded on an Autogrow-capable ComfyUI build, linked
`image` or `media` inputs are migrated to `media_0`. Save the workflow after
loading to persist the updated connector name.

Compatibility depends on the selected `llama-cpp-python` backend and chat
handler. See [COMPATIBILITY.md](COMPATIBILITY.md) before relying on AUDIO input.

---

## Summarization Parameters

### summarize_old_history
When enabled, older conversation turns are automatically summarized.

Turns beyond `max_turns` stay in the prompt until a summary covers them, and
then leave it together, `summary_chunk_turns` at a time. The prompt therefore
holds up to `max_turns + summary_chunk_turns - 1` past turns, and its beginning
changes only when a summary is made, so `KV_cache` matches the next turn on the
other turns. When disabled, the prompt holds the last `max_turns` turns.

---

### summary_chunk_turns
Number of turns accumulated before summarization is triggered.

Typical values:
- CPU: 5–7

---

## Cache Parameters

### persistent_cache
Controls persistent disk cache.

- LlamaDiskCache
- off 

`LlamaDiskCache` is scoped per `session_id`. Inside each session cache root, cache entries are further separated by model settings so incompatible configurations do not share the same disk cache directory.

When enabled, disk cache data is stored under `history_dir/cache/<session_id>/`.
`reset_session` does not delete disk cache. To start with a different cache
namespace, use a different `session_id`.

Availability depends on the `llama-cpp-python` build. If disk cache support is unstable in your environment, use `off`.

---

### runtime_cache
Controls fast in-memory caches usage during conversation.

- KV_cache
- LlamaRAMCache
- LlamaTrieCache (recommended)
- off

`KV_cache` keeps one saved model state per `session_id` in memory and restores
it when that session runs again, so the prompt part shared with the previous
turn is not evaluated again. It helps when several `session_id` values take
turns on the same `LLM Session Chat` model, and with hybrid models such as
Qwen3.5/3.6/3.8 and Qwen4, which otherwise evaluate the whole conversation
again every turn. `LLM Dialogue Cycle` loads a separate model for each speaker,
so for other models each speaker's context already holds its own conversation
and the log shows `KV state: HIT (already in context, N tokens)`. On the turn
after a summary is made, or after the oldest turn leaves the prompt when
`summarize_old_history` is off, the beginning of the prompt has changed: hybrid
models log `KV state: MISS (prefix changed)` and evaluate the whole prompt again,
and other models reuse only the part before the change. For text-only prompts the node builds itself, the state is
saved just before generation, at the end of the part the next turn will share.
With an mmproj loaded, the state is saved after generation and is much larger;
see `docs/known-issues.md`.

`LLM Dialogue Cycle` keeps model managers loaded during and after execution
when `runtime_cache` is `KV_cache` or `LlamaTrieCache`. For other runtime cache
modes, it unloads managers between turns and at execution end.

To release VRAM explicitly after a keep-loaded run, execute `Unload LLM Model`
manually.

---

## Logging Parameters

### log_level
Controls verbosity of internal logs.

- minimal
- timing (recommended)
- debug

`timing` keeps normal runtime logs concise. `debug` adds detailed diagnostics
for troubleshooting, including per-turn phase timings, generation start
settings, and heartbeat messages while long generation calls are still running.

Generation attempt logs report `token_limit`, which is the maximum number of
new tokens allowed for that attempt. When available, they also report
`completion_tokens` and `tokens_per_second`. If the backend does not return an
exact token count, the node may report estimated values as
`completion_tokens_est` and `tokens_per_second_est`.

For `LLM Dialogue Cycle`, per-turn logs are labeled by role and cycle number,
for example `[LLM Dialogue Cycle A/1]` and `[LLM Dialogue Cycle B/1]`.

---

### mmprojA / mmprojB (Dialogue Cycle)
Selects the projector file for each dialogue role when preparing
image-capable dialogue workflows.

Current Dialogue Cycle inputs are text-only. For ordinary text dialogue, choose
`(Not required)` to avoid mmproj auto-detection.

---

### suppress_backend_logs
Suppresses verbose llama.cpp backend logs.

To raise the native log level from Simple-node JSON config, see
`advanced_backend_kwargs.verbosity` in
[ADVANCED_PARAMETERS.md](ADVANCED_PARAMETERS.md).

---

## Simple Node Overrides

Simple-node default values are defined in `config/simple_defaults.json`.

To change Simple-node defaults, either edit `config/simple_defaults.json`
directly or create another JSON file and point `config_path` to it.

### config_path
Optional JSON file used to override Simple-node defaults without directly
editing `config/simple_defaults.json`.

If the config is missing or invalid, built-in safe defaults are used.

### LLM Session Config
This node edits a Simple JSON config inside ComfyUI. Connect its `config` output
to the `config` input of `LLM Session Chat (Simple)` or
`LLM Dialogue Cycle (Simple)`.

- **Load JSON** opens a file, and dropping a `.json` file on the node does the
  same. A new node starts from `config/simple_defaults.json`.
- Only the settings in the loaded JSON are shown. Top-level settings are under
  `general`; each nested object, such as `advanced_generation_kwargs` or `qwen4`,
  is a group with the same name. Click a group name to open or fold it.
  All groups start folded.
- A number that may be unset has a small switch in its row. Turn it off to set
  `null`, which leaves the default in effect.
- With Nodes 2.0 off, click a number to type it or drag it sideways to change it,
  and double-click a slider to type its value.
- `lora_adapters` shows a file list and a scale slider for each adapter. Choose a
  file in `add LoRA` to add one, or `(remove)` in an adapter's list to delete
  it. The lists hold the adapter GGUF files found in `models/LLM`; refresh the
  node definitions after adding a file.
- An orange dot marks each setting whose value differs from the loaded JSON, and
  each group that contains one. Point at a marked name to see the loaded value.
  Setting the original value again, or loading a file, clears the mark.
- The node can be resized freely. Settings that do not fit are scrolled with the
  mouse wheel; Ctrl+wheel zooms the canvas as usual.
- `(unsupported)` marks a key that the Simple nodes ignore.
- **Export JSON** saves the current settings as a new file.

While `config` is connected, the Simple node uses only these settings and the
built-in defaults; it does not read `config_path` or
`config/simple_defaults.json`.

#### Priority over Simple node inputs

The same rules apply to a file selected with `config_path`.

- **System prompts on Dialogue Cycle (Simple)**: text in `system`, `systemA` or
  `systemB` wins over `system_prompt`, `system_prompt_A` or `system_prompt_B` in
  the config. Each input is checked on its own, and an empty or blank input uses
  the config value. A role prompt wins over the shared one, so with
  `system_prompt_A` in the config, filling in only `system` does not change the
  prompt of model A.
- **System prompt on Session Chat (Simple)**: the node has no system prompt
  input, so the config value is always used.
- **`reset_session`**: Dialogue Cycle (Simple) always uses the switch on the node
  and ignores the config value. Session Chat (Simple) has no switch and uses the
  config value.

#### What a saved workflow keeps

The whole config is saved in the workflow, including system prompts, so check it
before sharing the workflow. Reopening the workflow restores:

- the connection and all values, including the ones you edited;
- the node size, and open and folded groups; groups you never clicked stay folded;
- the name of the last loaded file on the **Load JSON** button, and the orange dots
  of values edited after loading. For this, the workflow also keeps the loaded
  value of each marked setting.

The workflow is not linked to the original file:

- Editing values in the node never changes the file. Use **Export JSON** to save
  them as a file.
- Later changes to the file are not picked up until you load it again. Loading
  replaces all values in the node, including your edits.
- Moving or deleting the file has no effect on the workflow. Model and LoRA files
  are still needed on the computer that runs it.

---

### force_text_only (Dialogue Cycle Simple)
Disables mmproj auto-detection for both dialogue roles.

For current text-only dialogue, use `True`.

---

## continue / continue 2

If a response is truncated, enter `continue`, `continue 2`, etc.
The model will resume from the previous output.

---

## Suppressing Echo / Repeated Output

Some models may repeat the input prompt verbatim.

### Recommended Method: assistant prefix

Append a clear delimiter to the end of the user prompt:

```
---
Answer:
```

or:

```
---
Answer (English, ~800 words):
```

This clearly signals the start of the assistant response and reduces echo.

### stream_to_console

Streams the LLM output to the console in real time.

When streamed output does not end with a newline, the runtime adds one before
printing follow-up status logs so generated text and diagnostics stay on
separate console lines. This display separator does not change the returned
assistant text or saved history.

### Additional Helpful Settings

- temperature = 0.7–0.9
- top_p = 0.9
- repeat_penalty = 1.1–1.15
- repeat_last_n = 256–512

---

## Chat Template Compatibility

Some GGUF models do not support the `system` role.

When needed, the node automatically falls back by merging system messages into
user messages.

This behavior is generic and not model-specific.

---

## Notes

- Not all parameters are required for every model
- Tune only when issues appear
- Simple nodes intentionally hide most parameters
