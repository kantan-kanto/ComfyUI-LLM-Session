# Known Issues

- Status: Canonical
- Last reviewed: 2026-12-20
- Update when: A listed issue changes status or a new issue is added.

This file keeps both open and resolved issue records in place so history and
regression context remain easy to follow. To find active work, check the
`Open Issues` index or search for `Status: Open`.

## Open Issues

- [Summary updated_at can be newer than history meta saved_at](#summary-updated_at-can-be-newer-than-history-meta-saved_at)
- [Gemma4 text-only output can enter channel/thought token sequences](#gemma4-text-only-output-can-enter-channelthought-token-sequences)
- [KV_cache gains less in Vision mode](#kv_cache-gains-less-in-vision-mode)

## Status Legend

- `Open`: unresolved and still eligible for implementation or verification work.
- `Resolved`: fixed or otherwise closed; kept here for history and regression context.
- `Tracking`: observation or refactoring candidate, not a confirmed defect.

## Issue Records

## dynamic_max_tokens does not retry on some n_ctx overflow errors
- Status: Resolved (2026-03-22)
- First recorded: 2026-03-21
- Scope: `LLM Session Chat` / `LLM Dialogue Cycle`
- Symptom: Generation failed immediately on the first attempt even when `dynamic_max_tokens=true`.
- Repro (example): `n_ctx=512`, long user input, `max_tokens=400`, `dynamic_max_tokens=true`.
- Observed error: `Requested tokens (...) exceed context window of 512`
- Root cause: Context-overflow detection only matched `n_ctx`-style wording and did not classify `context window` overflow messages as retryable context errors.
- Resolution: Expanded `GenerationExecutionService._is_ctx_error()` matching to include `context window` + `exceed` wording, so adaptive retry now triggers for this error family.
- Regression status: Unknown (baseline before refactor was not confirmed).
- Notes: This issue was tracked separately from refactoring acceptance criteria.
## KV_cache load fails after llama-cpp-python update
- Status: Resolved (2026-12-05)
- First recorded: 2026-03-21
- Scope: `LLM Session Chat` / `LLM Dialogue Cycle` with `runtime_cache=KV_cache`
- Symptom: KV cache restore does not succeed and cache state is invalidated.
- Observed log: `[LLM Session Chat] KV state: INVALIDATED (load failed)`
- Previous behavior: KV_cache never reused state across turns.
- Root cause: Two independent causes, checked with llama-cpp-python 0.4.10 (JamePeng).
  - A precheck compared the byte size of the saved state with the current context state and discarded the saved state when they differed. The state size grows with the tokens in the context, so it differed whenever another session had run, which is the only case where restoring helps. `load_state` itself works in 0.4.10; the `load failed` log was not reproduced.
  - Hybrid recurrent/attention models (Qwen3.5/3.6/3.8, Qwen4) cannot roll their recurrent state back to an earlier position without a checkpoint. The state was saved after generation, but the next prompt renders the previous assistant message differently from the generation prompt (Qwen3.5 drops the empty `<think></think>` block), so it diverges before the end of the saved tokens and the whole prompt was evaluated again, even in the same session.
- Resolution:
  - The size precheck is removed. The saved state is loaded only when it lets the next prompt skip more tokens than the current context; with a built text prompt this is decided by comparing tokens, otherwise by the history signature.
  - For prompts the node builds itself (text-only Qwen3.5/3.6/3.8, Qwen4, Gemma 4, MiniCPM-V 4.6), the node finds the prefix the next turn's prompt will share, evaluates up to it, saves the state there, and then generates. Other paths still save after generation.
  - Measured on CPU with two alternating sessions and about 750 prompt tokens: Qwen3.5-9B later turns went from 10.6 s to 1.8 s, Gemma 4 E2B from 1.3 s to 0.43 s. Output was identical with and without the cache.
- Regression status: Covered by `tests/core/test_kv_state.py` (including `test_try_restore_kv_state_loads_after_another_session_changed_the_context` and `test_try_restore_kv_state_with_prompt_loads_saved_prefix_for_hybrid_model`) and `tests/services/test_kv_state_service.py`.
## LLM Dialogue Cycle unloads model at end of execution
- Status: Resolved (2026-03-22)
- First recorded: 2026-03-21
- Scope: `LLM Dialogue Cycle`
- Previous behavior: model unload was always performed at the end of `chat_cycle` flow.
- Resolution: `runtime_cache` modes `KV_cache` and `LlamaTrieCache` now keep managers loaded across and after cycle execution.
- Notes: Other runtime cache modes continue deterministic unload behavior for memory cleanup.
## History .bak recovery does not restore session in some local cases
- Status: Resolved (2026-03-25)
- First recorded: 2026-03-22
- Scope: `LLM Session Chat` (history load path)
- Symptom: Session history is not recovered even when a `.bak` file exists.
- Repro (confirmed):
  1. Use an existing session file (example: `20260207.json`).
  2. Case A: break JSON structure in the primary file (`*.json`) and keep `*.bak`.
  3. Case B: delete the primary file (`*.json`) while `*.bak` exists.
  4. Run `LLM Session Chat` with the same `session_id`.
- Resolution:
  `load_history` now falls back to `*.bak` when the primary history file is invalid or missing, then restores and re-saves the primary `*.json` file atomically.
  Added regression tests for both repro cases:
  - primary JSON is invalid but `.bak` exists
  - primary JSON is missing and `.bak` exists
- Regression status: Fixed with focused tests in `tests/infra/test_history_store.py`.
- Notes: This issue is tracked separately from behavior-preserving refactor commits.

## Simple config model-specific overrides can be overwritten by Full-node defaults
- Status: Resolved (2026-05-17)
- First recorded: 2026-05-17
- Scope: `LLM Session Chat (Simple)` / `LLM Dialogue Cycle (Simple)` model-specific override wiring
- Symptom: A model-specific setting loaded from `config/simple_defaults.json` could be replaced when the Simple wrapper delegated to the Full node.
- Example: `gemma4.enable_thinking=true` loaded from Simple config could be overwritten by the Full-node default `enable_thinking=false`.
- Root cause: The merge helper used assignment after copying explicit overrides, so the Full-node default value replaced an already present per-model override.
- Resolution: UI-default merge now preserves explicit per-model override values and only fills missing keys.
- Regression status: Covered by `test_model_specific_config_override_wins_over_full_node_default`.
- Notes: Future model-specific parameters added through `CHAT_HANDLER_KWARGS_MAP`, `TEXT_CHAT_BUILDER_CONFIG_MAP`, or `SUMMARY_TEXT_CHAT_BUILDER_FORCE_MAP` must follow the precedence documented in `docs/architecture.md`.

## Summary updated_at can be newer than history meta saved_at
- Status: Open
- First recorded: 2026-06-12
- Scope: `LLM Session Chat` / Simple config summary generation
- Symptom: A saved history file can show `summary.updated_at` later than `meta.updated_at` and `meta.last_params.saved_at`.
- Observed case: With `max_turns=1`, `summary_chunk_turns=1`, `runtime_cache="off"`, and `advanced_summary_generation_kwargs.seed` set, summary generation completed after the history meta timestamps were written.
- Impact: Low. Summary content and `covered_until_turn_id` are saved correctly; the mismatch appears limited to metadata timestamp consistency.
- Expected behavior: When summary text is generated or compacted, history-level metadata timestamps should reflect the final persisted state.
- Planned handling: Revisit the history persistence order so summary generation and final metadata timestamp updates happen in a consistent sequence.
- Regression status: Not covered yet.

## Gemma4 text-only output can enter channel/thought token sequences
- Status: Open
- First recorded: 2026-06-12
- Scope: `LLM Session Chat` text-only generation with Gemma4-family GGUF models
- Symptom: Gemma4 text-only output can start with or enter channel/thought token sequences even when `enable_thinking=false`.
- Observed model: `gemma-4-26B-A4B-it-heretic.Q6_K.gguf`
- Observed setup: text-only mode, `runtime_cache="off"`, `stream_to_console=true`, Simple config testing.
- Observed progression across runs:
  - test2 turn1 began with `<|channel>thought` followed by `<channel|>`.
  - test2 turn2 began with repeated `<start_of_turn>model` fragments and later `_thought` / `<channel|>` fragments.
  - test3 began with `thought` followed by repeated channel delimiters.
  - test4 began with `thought` followed by repeated `<channel|>` delimiters.
  - test5 began with `<|channel>` and saved reasoning-style English planning text as the assistant response.
- Impact: Medium. Some runs still produce usable final Japanese text, but other runs can expose or persist intermediate reasoning/channel text instead of the requested final answer.
- Notes: This was observed while testing advanced Simple config seed behavior. The seed/null-seed behavior itself was correct; this issue appears specific to Gemma4 text-only output behavior.
- Investigation (2026-12-20):
  - `_build_gemma4_text_prompt()` writes Gemma 3 turn markers (`<start_of_turn>`, `<end_of_turn>`) and folds the system prompt into the first user turn. Gemma 4 vocabularies have neither marker, so they are tokenized as plain text. The Gemma 4 GGUF chat templates use `<|turn>role\n...<turn|>` and a `system` turn.
  - The templates differ by GGUF. With `enable_thinking=false`, the local 12B, 26B-A4B and 31B GGUFs (qat heretic Q4_0) end the generation prompt with an empty thought channel, `<|channel>thought\n<channel|>`; the E2B and E4B GGUFs (heretic Q8_K_XL) do not. With `enable_thinking=true`, all of them put `<|think|>` at the top of the system turn. One hand-built prompt cannot match both, which matches the builder history: an empty thought channel first, then `<|think|>` only.
  - A scratch comparison (not a test) sent the same three-turn Japanese conversation with thinking off, three seeds per turn, as the builder's prompt and as the GGUF template rendered with `enable_thinking=False`, through `create_completion`. On 26B-A4B, the builder's prompt gave output with `<|channel>thought` in 7 of 9 runs (one of them also repeated the previous user turn with `<start_of_turn>`) and an empty reply in the other 2; the template's prompt gave a clean answer in 9 of 9. On E4B both gave clean answers in 9 of 9.
  - Rendering the GGUF template with `enable_thinking` passed in, as the Muse Glimmer text path does, is the candidate fix. It changes Gemma 4 prompts, so saved KV states would not be reused once, and summaries would change too.
  - In ComfyUI, 26B-A4B with thinking off printed `<|channel>thought` and `<channel|>` before every answer. Switching the same session to thinking on gave a reply of only `<|channel>`, which was saved to history, and the next turn produced no tokens and failed. A scratch run of that history with thinking on and `repeat_penalty=1.12` gave broken markers from the builder's prompt (`<thought}`, `_thought`, `<end_of_start_turn>`) in 3 of 3 runs and the template's `<|channel>thought` in 3 of 3.
- Fix (2026-12-20): `_build_gemma4_text_prompt()` renders the GGUF template with `enable_thinking`. Status stays Open until the fix is confirmed in ComfyUI. Not fixed by it: when generation stops before `<channel|>`, as when `max_tokens` runs out during thinking, the thinking text stays in the reply and history.
- Regression status: Covered by `test_gemma4_text_prompt_follows_gguf_template_instead_of_gemma3_turn_markers`.

## Turn history records the Qwen3.8 reasoning_effort for every model
- Status: Resolved (2026-12-05)
- First recorded: 2026-12-05
- Scope: `LLM Session Chat` / `LLM Dialogue Cycle` turn history `params`
- Symptom: Every saved turn has `params.reasoning_effort`, filled from the Qwen3.8 setting (default `medium`), even when the model is not Qwen3.8 and the value was never sent toward the runtime. For Qwen4 the recorded value is not the effort Qwen4 used; Qwen4 effort comes from the `qwen4` entries of the chat-handler and text-builder overrides.
- Impact: Low. Generation is unaffected; only the saved metadata is misleading.
- Notes: Found while adding Qwen4. Not fixed there because recording the field only for Qwen3.8, or recording the Qwen4 effort, changes history output for existing models.
- Resolution: `HistoryPersistenceService` asks the injected `resolve_recorded_reasoning_effort` (`_resolve_recorded_reasoning_effort` in `llm_session_nodes.py`) which effort the model used. Qwen3.8 keeps its configured value, Qwen4 records the effort its chat template received (`off` when thinking is disabled), and other models no longer have the key.
- Regression status: Covered by `tests/services/test_history_persistence_service.py` and `test_recorded_reasoning_effort_matches_the_effort_the_model_used` in `tests/test_model_specific_parameter_flow.py`.

## Qwen4 reasoning effort is not part of the KV-state signature
- Status: Resolved (2026-12-05)
- First recorded: 2026-12-05
- Scope: `runtime_cache=KV_cache` with a Qwen4 model in text-only mode
- Symptom: The Qwen4 text-only prompt begins with `Reasoning effort is set to <effort>.`, but the KV-state signature is built from the system prompt and history only. After changing Qwen4 `enable_thinking` or `reasoning_effort`, a saved state can be restored for a prompt whose first tokens differ.
- Impact: Unknown. llama-cpp-python compares the restored tokens with the new prompt and evaluates again from the first difference, so output should not be wrong, but the restore gains nothing. Qwen4 is a hybrid recurrent/attention model and KV-state restore has not been tested with it at all.
- Notes: Qwen3.8 does not have this gap because its effort is part of the effective system prompt that the signature uses. Fixing it means adding the Qwen4 effort to the signature input in the KV-state service.
- Planned handling: Fix together with [KV_cache load fails after llama-cpp-python update](#kv_cache-load-fails-after-llama-cpp-python-update). KV-state restore does not work at all yet, so a signature change could not be verified in a real run, and that investigation may change what the signature contains. A proposed fix is an optional signature input that is set only for Qwen4, so signatures of other models stay unchanged.
- Resolution: Text-only Qwen4 prompts are built by the node, so the KV-state restore now compares the prompt tokens, which include the effort line, instead of the signature. A state saved with another effort shares no reusable prefix and is not loaded. Qwen4 in Vision mode still uses the signature; see [KV_cache gains less in Vision mode](#kv_cache-gains-less-in-vision-mode).
- Regression status: Covered by `test_try_restore_kv_state_with_prompt_skips_state_that_is_not_a_prefix` in `tests/core/test_kv_state.py`.

## KV_cache gains less in Vision mode
- Status: Open
- First recorded: 2026-12-05
- Scope: `runtime_cache=KV_cache` with an mmproj loaded, on turns without media
- Symptom: The node does not build the prompt in Vision mode, so it saves the state after generation and decides restores by the history signature.
  - Hybrid models (Qwen3.5/3.6/3.8, Qwen4) gain nothing: the next prompt diverges before the end of the saved tokens, so the whole prompt is evaluated again. A Qwen4 effort change is not in the signature, so a state saved with another effort can be loaded; output is still correct because llama-cpp-python re-evaluates from the first differing token.
  - Vision models load with `logits_all=true`, so each saved state also holds the logits of every prompt token: about 790 MB per session for Gemma 4 E2B with 750 tokens. In one run the first restore took 140 s, likely from memory pressure; a repeat run took under 1.1 s.
- Notes: Turns with media still skip KV state restore and save. Simple JSON `advanced_backend_kwargs.logits_all=false` makes the states much smaller.
- Planned handling: Not scheduled. Measure the memory use before changing the Vision-mode save point.
- Regression status: Not covered.

## Potential Refactoring Candidates (Not Confirmed Bugs)
- Status: Tracking
- First recorded: 2026-03-22
- Scope: Internal structure / maintainability
- Notes: The following items are architectural cleanup candidates, not confirmed defects. They should be handled as behavior-preserving refactors with focused tests.

### Session Chat / Dialogue Cycle request-building overlap
- Location: `llm_session_nodes.py` (`_build_session_chat_node_execution_request`, `_build_dialogue_cycle_node_execution_request`)
- Observation: Similar input-to-request mapping logic exists in parallel paths.
- Caution: The two paths still have intentional differences; over-aggressive unification can accidentally change node behavior.

### Session Chat / Dialogue Cycle dependency-wiring overlap
- Location: `llm_session_nodes.py` (`_build_turn_execution_dependencies`, `_build_dialogue_cycle_dependencies`)
- Observation: Dependency assembly patterns are structurally similar.
- Caution: Role-specific and orchestration-specific dependencies must remain explicit to keep layering clear.

### Simple wrapper parameter mapping overlap
- Location: `llm_session_nodes.py` (simple wrapper kwargs builders and simple node entry points)
- Observation: Multiple simple-wrapper paths perform similar default/override mapping.
- Caution: Public UI compatibility (input keys, defaults, sentinel labels) is compatibility-critical and must be preserved.
