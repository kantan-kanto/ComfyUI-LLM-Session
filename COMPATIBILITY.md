# Model Compatibility and Backend Notes

This document summarizes empirical compatibility results obtained during development and testing.

---

## Scope and Interpretation

- Compatibility refers to *successful text generation*, not output quality
- Performance varies significantly by model size and quantization
- Vision behavior is evaluated separately from text behavior

---

## Tested Models (Text Compatibility)

### Confirmed Working (Text)

- DeepSeek
- Gemma 2 Instruct (2B / 9B)
- Gemma 3 Instruct (4B / 12B)
- Gemma 4 (E2B / E4B / 12B / 26B-A4B / 31B)
- GLM-4.6V Flash*
- gpt-oss
- Inkling 2 Mini*
- Llama 3.1 Instruct (8B / 70B)
- LLaVA
- MiniCPM-V 2.6
- MiniCPM-V 4.6*
- Mistral NeMo 12B Instruct
- Muse Glimmer 1.5 (30B)*
- Nemotron-Nano*
- Phi-3 Mini Instruct
- Phi-4
- Qwen2.5 Instruct (7B / 14B)
- Qwen2.5-VL (3B / 7B / 32B)
- Qwen3-30B-A3B
- Qwen3-VL (4B / 8B)
- Qwen3.5 (9B / 27B / 35B-A3B)*
- Qwen3.6 (27B / 35B-A3B)*
- Qwen3.8 (27B)*
- Qwen4 (35B-A3B)*

**Note:** Entries marked with `*` either do not work on PyPI `llama-cpp-python` or have not been tested on it.

Qwen3.8 is a separate canonical node family because its Simple JSON settings
must not inherit Qwen3.5 settings. It still reuses `Qwen35ChatHandler` because
the model declares the `qwen3_5` architecture. Qwen3.8 Vision recognition has
been manually confirmed; text construction, family routing, and mmproj
discovery are covered by automated tests.

Qwen4 is a separate canonical node family. Its Vision mode uses
`GenericMTMDChatHandler`, which renders the chat template embedded in the GGUF
instead of a handler-specific template; there is no `Qwen4ChatHandler`.
Qwen4-35B-A3B has been manually confirmed with a split GGUF: model listing and
loading, Vision recognition with an auto-detected mmproj, and text-only chat
with thinking off and on. Text construction, family routing, handler arguments,
and mmproj discovery are also covered by automated tests.

---

## MoE Models (Backend-Dependent)

- Qwen3-30B-A3B, Qwen3.5/3.6-35B-A3B, Qwen4-35B-A3B, Gemma4-26B-A4B, and Inkling-2-Mini: confirmed working
- Mixtral 8x7B GGUF: may fail to load depending on backend build

Mixtral failures occur at model load time and are likely backend-related.

---

## Vision Support Caveats

- Some vision-capable models may ignore image inputs without errors
- `LLM Session Chat` and `LLM Session Chat (Simple)` send IMAGE batches as
  multiple image message parts. Whether every frame/image is used depends on the
  active backend handler and model.
- Vision compatibility depends on mmproj selection and chat template support
- Vision chat handler detection uses dynamic loading. If a required handler is
  unavailable in your `llama-cpp-python` build, execution stops with a
  diagnostic error instead of silently falling back to text-only mode.
- mmproj auto-detection depends on normalized model-family aliases in model and
  mmproj filenames. If filenames fall outside the expected alias patterns,
  Auto-detect may fail.

---

## Gemma 4 AUDIO Input

ComfyUI `AUDIO` input is currently routed only for models detected as Gemma 4.
The node encodes the AUDIO object as WAV and sends it as an OpenAI-style
`input_audio` message part. Other model families reject AUDIO explicitly.

This is intended for Gemma 4 builds whose chat handler actually consumes audio
waveform input, especially the Gemma 4 12B Unified path. Model-card support and
GGUF/backend support are separate requirements: use a recent JamePeng
`llama-cpp-python` build and verify that its `Gemma4ChatHandler` accepts
`input_audio` in your environment. In current testing, the handler still
requires a valid mmproj path; leaving mmproj unset fails during handler
initialization.

---

## Backend Compatibility by llama-cpp-python Version

**Important:** Model compatibility varies by llama-cpp-python version. Based on my testing environment:

| Version | confirmed <br> models <br> (Text)| Qwen2.5-VL <br> LLaVA <br> Llama-3.1 <br> MiniCPM-V 2.6 <br> Gemma 3/4 <br> (Vision) | Qwen3-VL <br> Qwen3.x <br> Qwen4 <br> GLM-4.6V <br> MiniCPM-V 4.6 <br> (Vision) | Gemma 4 <br> (Audio)|
|---------|-------------------|-------------------|-------------------|-------------------|
| 0.3.32+ (PyPI) | ✅* | ✅ | ❌ | ❌ |
| 0.4.10+ (JamePeng fork) | ✅ | ✅ | ✅ | ✅ |

**Note:** Entries marked with `*` either do not work on PyPI `llama-cpp-python` or have not been tested on it.

Backend behavior differs between PyPI `llama-cpp-python` and JamePeng builds;
Vision handler compatibility fallbacks are applied only in narrow cases.

<details>
<summary>Handler Fallback Details</summary>

For newer Vision model families, please follow the build and installation information provided by the upstream JamePeng llama-cpp-python project and choose a build appropriate for your OS, Python version, and acceleration backend.

`0.3.33+` (JamePeng fork) works for `Qwen3.5` Vision in my environment. Earlier `0.3.30+` builds added support for `Qwen3.5`, but Vision mode was not yet working reliably for me at that stage.

For Qwen3.8, use a current JamePeng build that includes recent llama.cpp
Qwen3.5-architecture and MTMD updates. The exact minimum backend version and
real-runtime KV-cache behavior have not been established yet.

Qwen3.8 `reasoning_effort` is supported only through Simple-node JSON config;
it is not forwarded to the backend and is not exposed in Full-node UI.
`preserve_thinking` and video input remain unsupported.

Qwen4 needs a JamePeng build whose llama.cpp supports the `qwen4exp`
architecture and that provides `GenericMTMDChatHandler`; `0.4.10` includes
both. The model GGUF is often split into several files, and only the first
file is listed. Qwen4 `reasoning_effort` (`xhigh`, `high`, `low`) is passed to
the embedded chat template; with thinking disabled the template receives `off`.
The node leaves the template's `preserve_thinking` default unchanged and does
not support video input. MTP speculative decoding and the real-runtime
KV-cache behavior of the hybrid Qwen4 architecture have not been tested.

Inkling 2 (Inkling-2-Mini) needs a JamePeng build whose llama.cpp supports the
`inkling2_loop` architecture and the `inkling2v` projector, and whose
`GenericMTMDChatHandler` knows the Inkling 2 image placeholder; `0.4.10`
includes all three. Files whose names contain `inkling-2`, `inkling2`, or
`inkling_2` form the `inkling2` family, and an mmproj such as
`mmproj-Inkling-2-Mini-BF16.gguf` is found automatically. With thinking off
the node runs the chat template at reasoning effort `none` and starts the
answer in the prompt; Vision mode reads the template from the model GGUF and
adds that answer start to it. With thinking on, its thinking and answer are
separated only by control tokens, which do not reach the output text, so the
node finds the answer in the context tokens after generation and keeps only
the answer. `stream_to_console` prints both joined.
Images are accepted in user messages only, as the template requires. The
model card reports weaker quality outside English. Inkling-2-Mini UD-Q4_K_XL
has been manually confirmed in ComfyUI with `0.4.10`: model listing and mmproj
auto-detection, multi-turn Japanese chat, image input, and state reuse with
`runtime_cache=KV_cache`, with thinking off and on. With thinking on, replies
and history held only the answer, and summaries were made without thinking.

Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B) needs a JamePeng build whose llama.cpp
supports the `muse-glimmer` architecture and the `muse-glimmer-1.5` projector,
and whose `GenericMTMDChatHandler` knows the `<|patch|>` image placeholder;
`0.4.11` includes all three. Files whose names contain `muse-glimmer`,
`muse_glimmer`, or `museglimmer` form the `muse-glimmer` family, and an mmproj
such as `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` is found automatically.
Its chat template sends each assistant message to a recipient (thinking to
`self`, the answer to `user`) and ends the prompt before the recipient. Text-only
mode renders the template from the model GGUF with llama-cpp-python's
`Jinja2ChatFormatter`; Vision mode lets `GenericMTMDChatHandler` render it. With
thinking off both paths write the answer recipient `to=user` into the prompt,
so the model answers without thinking; the template has no off effort, so it
receives `low`, which goes unused. With thinking on the model writes its
thinking and answer as separate messages whose headers stay in the output text,
so the node keeps only the last message to `user`. `stream_to_console` prints
everything, headers included. The template adds the current date to its
system message, so a saved KV state from an earlier day is not reused. Video
input, tool calls, and the DFlash draft model for speculative decoding are not
supported. Muse-Glimmer-1.5-30B-INT4-Q4_K has been manually confirmed in
ComfyUI with `0.4.11`: model listing and mmproj auto-detection; with thinking
off, multi-turn Japanese chat, image input, and state reuse with
`runtime_cache=KV_cache`; with thinking on, replies and history that hold only
the answer, image input, and state reuse with `runtime_cache=KV_cache`.

GGUF LoRA adapters can be applied through Simple config `lora_adapters` (see
`ADVANCED_PARAMETERS.md`). They need a JamePeng build with `Llama.load_lora`
and `eval(active_loras=...)`; `0.4.10` has both. The adapter must be made for
the model's architecture (for Qwen4, `qwen4exp`). Qwen4-35B-A3B-Japanese-Fix-LoRA
has been confirmed in ComfyUI with Qwen4-35B-A3B-Uncensored-Heretic-v3
(Vision); Concise-Neutral has not been tested.

In `0.4.10`, releasing a model that still holds adapters frees the model
before the adapters and causes a Windows access violation. The node frees the
adapters first whenever it unloads such a model.

Recent JamePeng MTMD chat handlers use `mmproj_path` as the projector argument.
Older handlers used `clip_model_path`. The node runtime prefers `mmproj_path`
and falls back to `clip_model_path` only when the installed handler rejects the
new keyword, so Vision handler loading remains compatible across these backend
API stages.

Some PyPI `llama-cpp-python` handlers accept newer model families while omitting
JamePeng-specific optional kwargs. If a Vision chat handler rejects known
optional kwargs such as Gemma 4 `enable_thinking` or `image_max_tokens`, or
Qwen2.5-VL `image_min_tokens`, the node runtime logs a warning, removes the rejected kwarg,
and retries handler initialization.

Some PyPI `llama-cpp-python` builds do not provide `Gemma3ChatHandler` even
though `Gemma4ChatHandler` can accept Gemma 3 image input. In that environment,
Gemma 3 Vision loading falls back to `Gemma4ChatHandler`. JamePeng builds that
provide a dedicated `Gemma3ChatHandler` continue to use the dedicated handler.

These fallbacks are intentionally narrow:

- Model-family detection is preserved. A Gemma 3 model is still treated as
  `gemma3` even when `Gemma4ChatHandler` is used as the Vision handler.
- Dedicated handlers are preferred whenever the installed backend provides them.
- Only known optional handler kwargs are removed on retry; unrelated handler
  initialization errors are still reported.

**Source:** https://github.com/JamePeng/llama-cpp-python

</details>

## Disclaimer

These results are environment-dependent and provided for reference only. Your
results may differ depending on system configuration, GPU drivers, and other
factors. If you encounter issues, please verify your environment setup and
consider reporting compatibility details.
