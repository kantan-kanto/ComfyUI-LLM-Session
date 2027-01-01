# Changelog

All notable changes to ComfyUI-LLM-Session will be documented in this file.

---

## [1.10.1] - 2027-01-01

- Fixed
  - The error shown when the installed `llama-cpp-python` cannot apply LoRA
    adapters is reworded. The Comfy Registry scan took `eval(` in its text for
    code execution and flagged 1.8.0 to 1.9.1. LoRA behavior is unchanged.

## [1.10.0] - 2027-01-01

- Added
  - Simple JSON `advanced_backend_kwargs.load_mode` (`-1` auto, `0` no mmap,
    `1` mmap) sets how the model file is read into memory. `0` can keep a large
    model from running out of memory while it loads with `n_gpu_layers: -1` on
    an integrated GPU. The default is unchanged. See `ADVANCED_PARAMETERS.md`.
  - New node `LLM Session Config` loads a Simple JSON config and shows
    its settings as sliders, lists, switches and text boxes, grouped as in the
    JSON, so they can be changed without a text editor. Groups start folded;
    click a group name to open it. The node can be resized freely; settings that
    do not fit are scrolled. The settings look like ComfyUI widgets with
    Nodes 2.0 off or on, and follow the color theme. Connect the node to the new
    `config` input of either Simple node; `config_path` is then not read.
    Values changed since the JSON was loaded are marked with an orange
    dot.
    `lora_adapters` is shown as a file list and a scale slider per adapter.
    Without a connection the Simple nodes work as before. See `PARAMETERS.md`.
- Changed
  - When the installed `llama-cpp-python` rejects `verbosity` and loading
    without it also fails, the error shown is the original one, with the second
    error as its cause.
- Documentation
  - The example workflow and the README screenshots use `LLM Session Config`.
    The README explains how to change the settings of the example and how to
    follow a dialogue in the console while it is generated.

## [1.9.1] - 2026-12-20

- Fixed
  - Gemma 4 in text-only mode (mmproj `Not required`) now builds its prompt
    from the chat template in the model GGUF and passes `enable_thinking` to
    it. The prompt used Gemma 3 turn markers, which Gemma 4 reads as plain
    text, so 26B-A4B with thinking off often began its reply with
    `<|channel>thought` and `<channel|>` or returned an empty reply, and with
    thinking on it could write broken thinking markers. Prompts for Gemma 4
    change, so a saved `KV_cache` state from an earlier version is not reused
    once. (#12)
- Documentation
  - The README introduction and the package description list recently tested
    models (Muse Glimmer 1.5, Inkling 2 Mini, Qwen4, Qwen3.6, Qwen3.5, Gemma 4,
    MiniCPM-V and Nemotron) instead of older model families.

## [1.9.0] - 2026-12-19

- Added
  - Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B) runs in text-only and Vision
    mode. Its mmproj is found automatically. Thinking is off by default;
    `enable_thinking` turns it on, and Simple JSON
    `muse-glimmer.reasoning_effort` (`xhigh` to `low`, default `medium`) sets
    its effort. Only the answer is kept as the reply and in history;
    `stream_to_console` prints the thinking and the answer with their message
    headers. `"muse-glimmer": {"official_sampling_override": true}` applies
    the sampling values recorded in the GGUF. See `ADVANCED_PARAMETERS.md` and
    `COMPATIBILITY.md`.
- Documentation
  - `COMPATIBILITY.md` lists Inkling 2 Mini among the confirmed text and MoE
    models, as `README.md` does since 1.8.0.

## [1.8.0] - 2026-12-18

- Added
  - Simple nodes can apply GGUF LoRA adapters to a model family through
    `lora_adapters` in that family's JSON entry, for example
    `"qwen4": {"lora_adapters": [{"path": "...-LoRA.gguf", "scale": 1.0}]}`.
    The adapters apply to every generation of the model, summaries included,
    and are recorded in history `params`. See `ADVANCED_PARAMETERS.md`.
  - Inkling 2 (Inkling-2-Mini) runs in text-only and Vision mode. Its mmproj
    is found automatically. Thinking is off by default; `enable_thinking`
    turns it on, and Simple JSON `inkling2.reasoning_effort` (`max` to
    `minimal`, default `high`) sets its effort. Only the answer is kept as the
    reply and in history; `stream_to_console` prints the thinking and the
    answer joined. `"inkling2": {"official_sampling_override": true}` applies
    the sampling values recorded in the GGUF. See `ADVANCED_PARAMETERS.md` and
    `COMPATIBILITY.md`.
- Changed
  - LoRA adapter GGUF files (`general.type` is `adapter`) are no longer listed
    in the model input.
  - The `Unloading model:` log line also names the mmproj and LoRA adapters
    of the model being unloaded.
  - With `summarize_old_history` on, turns beyond `max_turns` stay in the
    prompt until a summary covers them, then leave it `summary_chunk_turns` at
    a time, so the prompt holds up to `max_turns + summary_chunk_turns - 1`
    turns. Before, the oldest turn left the prompt every turn and was missing
    from both the prompt and the summary until the next summary. `KV_cache`
    now matches the next turn except right after a summary is made; before,
    hybrid models such as Qwen3.5 and Inkling 2 logged
    `KV state: MISS (prefix changed)` every turn once `max_turns` was reached.

## [1.7.2] - 2026-12-11

- Fixed
  - LLM Session Chat and LLM Session Chat (Simple) no longer stop with
    `got an unexpected keyword argument` when another frontend extension adds
    its own value to every node (for example `speak_and_recognation`). Such
    values are ignored and their names are logged. This failure began in
    1.5.0. (#22)

## [1.7.1] - 2026-12-06

- Fixed
  - `runtime_cache=KV_cache` reuses saved state again. A check that compared
    state sizes discarded every saved state that could have helped, so the
    cache never took effect.
  - With `KV_cache`, Qwen3.5/3.6/3.8 and Qwen4 in text-only mode no longer
    evaluate the whole conversation again each turn. The state is now saved
    just before generation, where the next turn's prompt still matches.
  - Qwen4 KV-state restore now takes the reasoning effort into account.

## [1.7.0] - 2026-12-05

- Added
  - Added Qwen4 (for example Qwen4-35B-A3B) as its own model family. Model
    files named `qwen4`, `qwen-4`, or `qwen_4` are detected, and a matching
    `mmproj-Qwen4-*` file is found by Auto-detect. Vision uses the chat template
    embedded in the GGUF through `GenericMTMDChatHandler`; text-only prompts
    follow the same template.
  - Thinking is off by default for Qwen4. When `enable_thinking` is on, the
    reasoning effort is `high`; Simple JSON `qwen4.reasoning_effort` can set
    `xhigh`, `high`, or `low`. Qwen4 does not use the Qwen3.8 setting.
  - Added the Simple JSON `qwen4.official_sampling_override` option, which
    applies Qwen's recommended thinking or non-thinking sampling values.
  - Added Simple JSON-only `advanced_backend_kwargs.n_batch` and
    `advanced_backend_kwargs.n_ubatch` for `LLM Session Chat (Simple)` and
    `LLM Dialogue Cycle (Simple)` to set the llama.cpp batch sizes at model
    load. Values below 512 are raised to 512, explicit values are recorded in
    turn history, and changing them reloads the model. See
    `ADVANCED_PARAMETERS.md`.
  - Added Simple JSON-only `advanced_backend_kwargs.verbosity` (0-5) for native
    llama.cpp log verbosity and `advanced_backend_kwargs.logits_all` to override
    the Vision-load default of `true`. Unset values keep the previous behavior.

- Compatibility
  - Retry model loading without `verbosity` when the installed
    `llama-cpp-python` rejects it.

- Changed
  - Turn history now records `params.reasoning_effort` only for models that use
    one: the configured value for Qwen3.8, and the effort actually used for
    Qwen4 (`off` when thinking is disabled). Other models no longer save the
    unused Qwen3.8 value.
  - The model list shows only the first file of a split GGUF
    (`-00001-of-0000N.gguf`). The other files stay in the folder and are loaded
    by llama.cpp; selecting one of them used to fail.
  - Unsupported `advanced_backend_kwargs` keys now produce the same ignored-key
    warning as the other advanced sections when `log_level` is not `minimal`.

- Documentation
  - Rewrote `AGENTS.md` as the diff-checkable code rules extracted from `docs/`,
    so jev-lint can check changes against it, and moved the environment,
    `docs/` reading conditions, and reporting rules to a new `CLAUDE.md`.

---

## [1.6.0] - 2026-09-30

- Added
  - Added Simple JSON-only `advanced_generation_kwargs.image_max_pixels` for
    `LLM Session Chat (Simple)` to raise the IMAGE downscale limit from the
    default 262144 pixels.
  - Added the setting to `config/simple_advanced.example.json` with the
    recommended value `1048576` for Gemma 4 and Qwen3.x.

- Compatibility
  - Gemma 4 Vision now passes a fixed `image_max_tokens: 512` to
    `Gemma4ChatHandler`, so raising `image_max_pixels` gives Gemma 4 finer
    detail up to about 1,180,000 pixels. The limit avoids a llama.cpp abort. See
    `ADVANCED_PARAMETERS.md`.
  - Retry Vision chat handler initialization without `image_max_tokens` when
    the installed `llama-cpp-python` handler rejects it.

---

## [1.5.0] - 2026-09-24

- Session Chat media Autogrow
  - Added V3 adapters for `LLM Session Chat` and `LLM Session Chat (Simple)` that expose `media_0` and reveal subsequent IMAGE/AUDIO connectors as links are added.
  - Aggregate multiple media connectors in numeric order while preserving existing IMAGE-batch and Gemma 4 AUDIO handling.
  - Migrate saved `image` and `media` workflow links to `media_0` on Autogrow-capable ComfyUI builds.
  - Preserve and repair the short `media_0` display label when migrated workflows are saved and reloaded.
  - Retain the legacy single `media` node implementation as a fallback when the ComfyUI V3 Autogrow API is unavailable.
  - Document that connector names are not sent to the model and that prompts should refer to media by presentation order and type.

---

## [1.4.0] - 2026-08-17

- Added
  - Added Qwen3.8 as an independent canonical model family while continuing to
    use the compatible `Qwen35ChatHandler`; Qwen3.5 JSON settings do not carry
    over to Qwen3.8.
  - Added Simple JSON-only Qwen3.8 `reasoning_effort` support for `xhigh`,
    `medium`, and `low`, with `medium` as the default and no Full-node UI control.
  - Added Simple JSON-only `top_k`, `min_p`, and JamePeng-compatible
    `present_penalty` generation controls, including validation and turn-history
    recording.
  - Added opt-in Simple JSON `official_sampling_override` profiles for Qwen3.8
    thinking/non-thinking modes and Gemma 4, including independent A/B profile
    resolution in mixed-model Dialogue Cycles and effective-profile history.

- Compatibility
  - Routed Qwen3.8 through the existing Qwen3.5 text, Vision, mmproj, and
    thinking on/off compatibility paths.
  - Added Qwen3.8 model-name aliases and matching hyphenated Qwen3.5 and Qwen3.6
    filename aliases for consistent model-family and mmproj discovery.
  - Applied Qwen3.8 reasoning effort consistently to text, Vision, retry
    prompts, KV signatures, and saved turn parameters without forwarding it to
    the backend.
  - Added targeted fallback for older backends that reject one of the new
    advanced generation keywords.
  - Kept Qwen3.8 `preserve_thinking` and video input unsupported. Vision
    recognition was manually confirmed; the exact minimum backend version and
    real-runtime KV-cache behavior remain unestablished.

- Tests
  - Added regression coverage for Qwen3.8 family detection, handler defaults,
    mmproj discovery, text prompt construction, summary thinking override,
    advanced generation validation, sampling-profile resolution, history
    recording, and compatibility fallback.

- Documentation
  - Refined the English and Japanese project introductions and package metadata
    to clarify in-ComfyUI GGUF execution, multimodal support, supported model
    families, and model-to-model dialogue use cases.
  - Clarified that agents must extract applicable requirements from canonical
    docs before acting, instead of relying on `AGENTS.md` to duplicate every
    detailed rule.
  - Clarified release-note guidance so draft GitHub release notes are provided
    in the final response unless a separate file is explicitly requested.
  - Standardized commit-message suggestions as one-line summaries covering all
    changes since the previous commit unless a narrower scope is requested.
  - Documented Qwen3.8 and Gemma 4 sampling recommendations, parameter-name
    mappings, backend-default behavior, and the supported advanced settings.
  - Documented official sampling override precedence, profile selection, and
    the parameters intentionally preserved for Gemma 4.

---

## [1.3.0] - 2026-07-05

- Media input for Session Chat nodes
  - Renamed the optional `LLM Session Chat` and `LLM Session Chat (Simple)` input from `image` to `media`.
  - IMAGE tensors and IMAGE batches are accepted; batches are sent as multiple image message parts.
  - ComfyUI `AUDIO` objects are accepted only for Gemma 4 models, encoded as WAV, and sent as `input_audio` message parts.
  - Unsupported media inputs, and AUDIO inputs for non-Gemma 4 models, now stop with explicit errors.
  - Validate media before model loading so unsupported AUDIO/media errors are reported before mmproj or handler loading errors.
  - Route media validation and message-building failures through the normal node error result path.
  - Added a frontend workflow migration that maps legacy `image` inputs and links to `media` when old workflows are loaded.
  - Kept a backend compatibility shim so legacy `image` kwargs are treated as `media` if they still reach execution.

- Documentation
  - Added `BENCHMARKS.md` with informal local image-input speed results,
    including dense-equivalent model sizes and rough tok/s predictions.
  - Linked the benchmark notes from the README performance notes.
  - Added `docs/testing-rules.md` and linked it from the documentation index to
    define repository-wide test placement, fixture, parametrization, and
    regression-test rules.
  - Added `AGENTS.md` as the coding-agent entry point for repository rules,
    required reading, verification expectations, and commit-message guidance.
  - Clarified agent routing for commit-message suggestions, release preparation,
    draft GitHub release notes, manual ComfyUI checklist sections, and skipped
    test reporting.
  - Added `docs/agent-development-plan.md`,
    `docs/templates/verification-plan.md`, and
    `docs/manual-test-checklist.md` to document agent workflow, verification
    planning, and selective manual ComfyUI validation.

- Tests
  - Added direct service-layer tests for `HistoryPersistenceService` and
    `KvStateService`.
  - Centralized repeated `llm_session_nodes` import setup in a shared pytest
    fixture.
  - Split the large turn-execution service test module into focused service
    test files with shared test helpers.
  - Enabled strict pytest configuration checks and converted model-family alias
    cases to parametrized tests.

- Runtime diagnostics
  - Added `log_level: debug` phase timing diagnostics and long-generation heartbeat logs without changing the default `timing` log output.
  - Changed generation attempt logs to report `token_limit` instead of `max_tokens`, and added completion token / tokens-per-second diagnostics when available.
  - Kept streamed console responses visually separated from follow-up status logs when the generated text does not end with a newline.
  - Labeled `LLM Dialogue Cycle` turn logs by role and cycle number, and enabled generation attempt diagnostics for Dialogue Cycle turns.

- Backend compatibility
  - Prefer `mmproj_path` when initializing multimodal chat handlers and fall back to the older `clip_model_path` keyword only when the installed handler rejects the new name.
  - Use `Gemma4ChatHandler` as a Gemma 3 Vision compatibility fallback when PyPI `llama-cpp-python` does not provide `Gemma3ChatHandler`, while preserving the dedicated handler on JamePeng builds.
  - Retry Vision chat handler initialization without known optional kwargs such as Gemma 4 `enable_thinking` and Qwen2.5-VL `image_min_tokens` when the installed `llama-cpp-python` handler rejects them.
  - Documented the JamePeng `llama-cpp-python` MTMD projector keyword compatibility path.
  
---

## [1.2.3] - 2026-06-12

- ComfyUI Registry compatibility
  - Removed a plain URL comment from `requirements.txt` to avoid false-positive custom URL dependency flagging.
  - No runtime behavior changes from `1.2.2`.

---

## [1.2.2] - 2026-06-12

- Vision model diagnostics
  - Report the detected model family, required multimodal chat handler, installed `llama-cpp-python` version, and backend version when Vision is required but the handler is unavailable.
  - Distinguish unknown model-family aliases from known families whose handlers are missing in the installed backend.
  - Link users to the upstream JamePeng `llama-cpp-python` project for backend-specific multimodal compatibility and installation guidance, without printing install commands.

- MiniCPM-V compatibility
  - Added `minicpm-v-4.6` / `minicpm-v-4_6` / `minicpmv46` aliases.
  - Mapped MiniCPM-V-4.6 to `MiniCPMV46ChatHandler`.
  - Set the MiniCPM-V-4.6 chat-handler default to `enable_thinking=false` while preserving explicit overrides.
  - Added MiniCPM-V-4.6 Text-only prompt building with `enable_thinking` control and summary forced-off behavior.

- Advanced JSON-based parameter settings
  - Added support for configuring several advanced parameters through Simple-node JSON config files.
  - Listed additional parameters that are present for future expansion but are not active yet.
  - Added `ADVANCED_PARAMETERS.md` to document the advanced JSON-based parameter settings and their current limitations.

- Dependency and compatibility documentation
  - Keep `requirements.txt` on the conservative PyPI-compatible `llama-cpp-python>=0.3.16` dependency while noting that recent JamePeng builds may be needed for newer Vision models.
  - Updated README and compatibility notes to explain that newer multimodal model families may require backend builds with matching chat handlers.

---

## [1.2.1] - 2026-05-31

- Generation controls
  - Raised the Full UI `max_tokens` upper limit from `8192` to `32768` for long-form generation and editing workflows.
  - Documented `max_tokens` and `n_ctx` UI ranges and long-form sizing guidance.

- Session history reliability
  - Report history persistence failures through `TurnExecutionResult` while still returning successful generations.
  - Added warning logs when a response is generated but the session history could not be saved.
  - Log unreadable history files and quarantine corrupt primary history files before creating a fresh history.

- Vision model error handling
  - Stop with an explicit error instead of falling back to text-only mode when image input or an explicitly selected mmproj requires vision support.

- ComfyUI integration
  - Support ComfyUI Cancel during non-stream llama.cpp generation by forwarding interrupts to `llm.abort()`.
  - Removed startup-only debug prints from the llama.cpp import path.

- Registry and test packaging
  - Exclude development-only test files from ComfyUI Registry archives.
  - Added reproducible local test dependencies in `requirements-dev.txt`.

---

## [1.2.0] - 2026-05-17

- Added llama.cpp `tensor_split` support for Simple nodes
  - Added `tensor_split` to `config/simple_defaults.json`
  - Passes normalized split values through model loading, cache signatures, and model signatures
  - Documents common multi-GPU examples in `PARAMETERS.md`

- Added user-facing `enable_thinking` controls to Full UI nodes
  - `LLM Session Chat` and `LLM Dialogue Cycle` now expose `enable_thinking`
  - Supported model families currently include Gemma 4 and the Qwen3.5 / Qwen3.6 compatibility path
  - Full-node defaults now preserve explicit per-model Simple config overrides

- Improved Gemma 4 model-specific behavior
  - Added Gemma 4 text prompt builder support for the `enable_thinking` setting
  - Forces `enable_thinking=false` for Gemma 4 summary generation
  - Warns when Gemma 4 E2B/E4B vision models are loaded with thinking disabled, since those variants may require thinking to be enabled in the JamePeng handler

- Documented model-specific parameter flow
  - Added `docs/model-specific-parameter-flow.md`
  - Documented parameter precedence for model-family-specific overrides
  - Added regression tests for override precedence, Gemma 4 thinking flow, and `tensor_split`

- Bumped package/module version to `1.2.0`

---

## [1.1.2] - 2026-04-21

- Added Step3-VL compatibility aliases and handler mapping
  - Added `step3-vl` / `step3vl` aliases
  - Added chat-format mapping to `Step3VLChatHandler`

- Added Qwen3.6 compatibility aliases
  - Added `qwen3.6` / `qwen3_6` / `qwen36` aliases
  - Mapped Qwen3.6 aliases to existing `qwen3.5` compatibility path

- Adjusted Gemma 4 default thinking behavior
  - Set `gemma4` handler kwargs to `enable_thinking: false`
  - Added `gemma4.enable_thinking: false` to `config/simple_defaults.json` for Simple nodes

- Updated compatibility documentation entries
  - Revised Gemma 4 tested entry to `Gemma 4 (E2B / 31B)*`
  - Added `Qwen3.6 (35B-A3B)*` to tested models

- Bumped package/module version to `1.1.2`

---

## [1.1.1] - 2026-04-11

- Added Gemma 4 alias support
  - Added `gemma4` / `gemma-4` model-family aliases
  - Added `gemma4` chat-format mapping to `Gemma4ChatHandler` for compatibility with current llama-cpp chat handlers
  - Updated mmproj auto-detect family matching to include Gemma 4 aliases

- Added minimal LFM2.5-VL handler wiring
  - Added `lfm2.5-vl` aliases and `LFM25VLChatHandler` mapping
  - `lfm2-vl` / `lfm2.5-vl` are currently not validated in this repository's test environment

- Improved GGUF/mmproj filename discovery robustness
  - GGUF extension matching is now case-insensitive (`.gguf` / `.GGUF`)
  - mmproj prefix matching is now case-insensitive (`mmproj-` / `MMPROJ-`)

- ComfyUI Registry flagged-status mitigation
  - Added a bundled `LICENSE` file so `pyproject.toml` `license = {file = "LICENSE"}` always resolves during packaging/indexing
  - Bumped package/module version to `1.1.1`

---

## [1.1.0] - 2026-03-25

- Added explicit unload control
  - Added a new output node: `Unload LLM Model`
  - You can now release the currently loaded model manually (for example, after keep-loaded cache runs)

- Adjusted model unload behavior for dialogue cache modes
  - `LLM Dialogue Cycle` now keeps model managers loaded when `runtime_cache` is `KV_cache` or `LlamaTrieCache`
  - Non keep-loaded modes continue deterministic unload behavior
  - `GGUFModelManager.unload_model()` cleanup was strengthened to reduce stale runtime/cache state

- Fixed adaptive retry for context overflow errors
  - Context-overflow errors phrased as `context window ... exceed ...` are now detected as retryable ctx errors
  - Dynamic max-token retry can now recover in more overflow wording variants

- Fixed history recovery from backup files
  - `load_history` now falls back to `*.bak` when the primary history JSON is invalid or missing
  - When backup load succeeds, the primary `*.json` is restored and re-saved atomically
  - History loader log verbosity is now aligned with request `log_level`

- Internal quality improvements (no intended breaking changes)
  - Large internal refactor across `core/`, `infra/`, and `services/` layers
  - Expanded pytest coverage to lock behavior during refactoring

---

## [1.0.4] - 2026-03-16

- Revised cache behavior and improved cache safety
  - Changed the default `persistent_cache` from `LlamaDiskCache` to `off`
  - Updated `reset_session` so it clears history and per-session KV state while keeping the session's disk cache
  - Moved disk cache storage to a session-scoped layout under `history_dir/cache/<session_id>/...`, with further separation by model settings
  - Added more detailed diagnostics for cache mismatches and strengthened retry behavior after cache invalidation
  - Updated `history_dir`, `reset_session`, and `persistent_cache` descriptions and tooltips to match the new cache model

- Improved Qwen3.5 generation paths and override handling
  - Added `qwen3.5.enable_thinking` to `config/simple_defaults.json`
  - Introduced text prompt builder overrides so Qwen3.5 text-mode generation can explicitly enable or disable `<think>` output
  - Updated the compatibility documentation to reflect the current Qwen3.5 support status

- Improved backward compatibility for repetition-control parameters
  - Adjusted repetition-penalty argument handling across llama-cpp-python versions by retrying with legacy `repeat_last_n` when the newer `penalty_last_n` path is rejected

- Improved conversation summarization quality and history tracking
  - Reworked the summary prompt to preserve names, roles, constraints, and unresolved items in a more compact and consistent way
  - Strengthened the summary-compaction prompt to avoid guesswork and vague rewrites
  - Added normalization for older histories that lack `covered_until_turn_id`, so summarized ranges can be tracked safely
  - Improved post-processing that strips exposed reasoning such as `<think>` blocks and internal channel markup
  - Added a forced override to suppress Qwen3.5 thinking output during summary generation

---

## [1.0.3] - 2026-03-13

- Improved cache architecture for better safety and performance
  - The former `prompt_cache_mode` / `kv_state_mode` settings were clearly separated and reorganized into `persistent_cache` and `runtime_cache`.
  - Added layered cache support that combines fast in-memory caches (`LlamaRAMCache` / `LlamaTrieCache`) with persistent disk cache (`LlamaDiskCache`), with read-through / write-through behavior.
  - Cache keys now include `n_gpu_layers`, chat format, vision usage state, and `llama-cpp-python` runtime information, allowing incompatible caches to be detected and invalidated automatically for improved stability.
  - Added recovery logic that automatically invalidates KV state and cache, then retries once when `Failed to set llama state data` or `input_ids`-related inconsistencies occur.
  - Improved `reset_session` so that it clears not only history, but also per-session KV state and the cache directory.
  - Improved `LLMDialogueCycleNode` so that, during a single Dialogue Cycle run, models are not unloaded between A/B turns when `runtime_cache` is set to `KV_cache`.
  - If your existing settings or workflows use `prompt_cache_mode` / `kv_state_mode`, they should be updated to `persistent_cache` / `runtime_cache`.
  - The cache storage directory has changed from `prompt_cache/` to `cache/`. Existing cache data is not reused automatically.

- Generalized and expanded multimodal (Vision) model support
  - Introduced a generic mechanism for dynamically loading chat handlers, making it easier to support a wider range of Vision models available in llama-cpp-python, including Qwen, Llava, Moondream2, MiniCPM, Gemma3, and GLM4v families.
  - Improved mmproj (Vision projector) auto-detection to reduce the need for manual path selection on more model setups. If model or mmproj filenames do not follow the expected naming patterns, manual selection may still be required.
  - `LLM Session Chat` and `LLM Dialogue Cycle` now share the same Vision model initialization and cache-application strategy.

- More robust and consistent summarized conversation history management
  - Added sequential `id` values to history turns and changed summarized-range tracking to use `covered_until_turn_id`.
  - Added normalization logic that upgrades older history JSON files to the new schema, improving compatibility with existing sessions. Long-running sessions may therefore show different summarization and context reuse behavior than before.

- Improved output quality and debugging
  - Automatically strips reasoning text emitted by models, such as `<think>...</think>` blocks, from the final output for cleaner responses.
  - Strengthened debug logging (`log_level: debug`) so cache state and prompt content passed to the model can be traced in more detail.

---
## [1.0.2] - 2026-02-13

- Include model configuration fields in KV cache signature to prevent cross-model state reuse.

  - Include model_path, mmproj_path, n_ctx, and n_gpu_layers in hash material
  - Prevent KV state reuse across different models/settings under same session_id
  - Fix false KV cache HIT when switching models or context parameters
  - Apply change to both KV load (HIT check) and save paths across all session nodes

- Add configurable console streaming support across session nodes

  - Added \stream_to_console` as the last UI option for `LLM Session Chat` and `LLM Dialogue Cycle` 
  - Enabled streaming in `LLM Session Chat (Simple)` and `LLM Dialogue Cycle (Simple)` only via JSON config (`"stream_to_console": true`) 
  - Kept default behavior unchanged when streaming is not enabled 
  - Reused existing history/summarization/cache flow while adding streaming generation paths`

- Support GGUF model discovery from extra `LLM` paths via `extra_model_paths.yaml`

  - Add multi-root LLM model path resolution (`models/LLM` + extra `LLM`/`llm` paths)
  - Apply multi-root model/mmproj discovery to Session/Dialogue nodes
  - Keep path traversal protection for resolved model and mmproj paths

- Fix import-time failures for llama-cpp and improve registry compatibility

  - Broaden llama_cpp import guard from ImportError to Exception to prevent crashes from native dependency or shared library issues
  - Store import exception detail in `_LLAMA_CPP_IMPORT_ERROR` for runtime diagnostics
  - Improve availability check message to include captured import error when present
  - Ensure module can be imported safely in Comfy Registry / Manager indexing environments without optional dependencies installed

---

## [1.0.1] - 2026-02-09

- Fixed issue where non-Qwen3-VL vision models were always loaded in text-only mode even when a valid mmproj file was specified.

  - Added vision chat handler support for`Qwen2.5-VL`, `LLaVA`,  `Llama`, `GLM-4.6V`, and `Gemma-3` 
  - Enable vision mode automatically when supported model + mmproj are present

- Improved mmproj auto-detection logic

  - Auto-detect now selects mmproj files based on model family prefix (qwen2, qwen3, llava, llama, gemma-3, glm-4) instead of arbitrary alphabetical fallback
  - Prevents incorrect mmproj selection when multiple mmproj files exist in the same directory

- Added recursive GGUF discovery under `models/LLM`

  - `.gguf` files can now be selected from all subdirectories under `models/LLM`
  - Auto-detection of mmproj continues to work with nested model folders

- Expanded parameter snapshot recording in session history

  - `meta.last_run_params` now stores the most recent execution parameters (overwritten on each run)
  - `turns.params` now stores the parameters used for each individual execution

---

## [1.0.0] - 2026-01-25

- Initial release
