# AGENTS.md

Rules that every change to ComfyUI-LLM-Session must follow. Each rule here can
be checked against a diff. The detailed background for each section lives in
the `docs/` file named in that section.

## Layer Boundaries

Source: `docs/architecture.md`.

- `core/` imports only the standard library and other `core/` modules. It must
  not import `services/`, `infra/`, `llm_session_nodes`, ComfyUI modules
  (`folder_paths`, `comfy.*`), or assume the repository's directory layout.
- `infra/` imports only the standard library and `core.logging_utils`. It must
  not import any other `core/` module, `services/`, `llm_session_nodes`, or
  ComfyUI modules.
- `services/` must not import `llm_session_nodes` or ComfyUI modules. ComfyUI
  behavior such as interrupt checks reaches `services/` only as a callback
  injected from `llm_session_nodes.py`.
- `llm_session_nodes.py`, `core/`, `services/` and `infra/` must not import
  from `tests/`, `docs/`, `examples/`, `images/` or `.github/`.
- A change that adds a new cross-layer import also updates
  `docs/architecture.md` in the same commit.

## Saved-Workflow Compatibility

Source: `docs/refactoring-rules.md`.

- Do not rename or remove node class names, node input keys, enum or choice
  labels, or sentinel strings. Saved ComfyUI workflows depend on them. A change
  that must alter one of them is its own commit and is recorded in
  `CHANGELOG.md` as a breaking change.
- A refactoring commit does not change behavior. It does not mix with a bug
  fix or a feature in the same commit.
- Continue-prompt rewriting, the generation retry flow, and KV state load/save
  each have one implementation. Do not add a second copy of that logic.
- Keep node execution methods in `llm_session_nodes.py` as orchestration. When
  a method grows past about 150 lines, move the logic into `services/` or a
  helper.

## Parameter Precedence

Source: `docs/architecture.md`, `docs/model-specific-parameter-flow.md`.

- A per-model override in `config/simple_defaults.json` wins over a Full-node
  default argument. Code that merges UI defaults fills only missing keys and
  never overwrites an explicit Simple config value.
- A change to that merge behavior adds a regression test proving that the
  Simple config value wins over the Full-node default.

## Advanced Simple Config

Source: `docs/advanced-simple-config-notes.md`.

- Each advanced section accepts only allowlisted keys. Do not forward arbitrary
  keys to the backend.
- For each key: validate its type, clamp numeric values to a known safe range,
  and omit `null`, missing, or invalid values.
- Normal generation options are never copied into summary generation. Summary
  options come only from `advanced_summary_generation_kwargs`.
- History `params` record only the keys that passed validation and were sent
  toward the runtime. Summary kwargs are recorded separately from normal
  generation kwargs.
- `ADVANCED_PARAMETERS.md` documents a key as supported only in the same commit
  that implements and tests it.

## Errors and Logging

Source: `docs/logging-guidelines.md`.

- Do not use a bare `except:`. Use `except Exception:` or a narrower type.
- New logging code does not call `print()` directly; it logs through
  `core.logging_utils` (`get_module_logger`, `log_error_safely`,
  `log_with_exception_info`). Existing `print()` calls may stay until their
  code is otherwise changed, and `core/logging_utils.py` itself prints.
- A handler that falls back to a default logs the failure before falling back.
- An `except` block that swallows an error silently has a comment stating why
  silence is safe.
- Do not log API keys, tokens, or personal data.
- A backend fallback retries only when the `TypeError` clearly names an
  unsupported keyword. It logs which key was removed and re-raises the original
  error if the retry also fails. Do not catch all backend failures and retry
  with fewer options.

## Tests

Source: `docs/testing-rules.md`.

- A change to `services/`, to cache, history, session, KV state or transcript
  side effects, to model-family detection or model-specific parameters, or to
  UI defaults, labels or sentinel strings adds or updates a test in the same
  commit.
- A bug fix adds a regression test whose name states the condition that used to
  fail, such as `test_load_history_reads_backup_when_primary_invalid`. Names
  such as `test_history_fix` are not acceptable.
- Tests for `core/`, `services/` and `infra/` go under `tests/core/`,
  `tests/services/` and `tests/infra/`. Tests for `llm_session_nodes.py` go in
  top-level `tests/test_*.py` files.
- A helper, stub or import setup needed by three or more test files lives in
  `tests/conftest.py` or a shared helper module, not in copies.
- A pytest marker is registered in `pytest.ini` before it is used.

## Documentation Placement

Source: `docs/change-documentation-guidelines.md`.

- A user-visible change adds an entry to `CHANGELOG.md` in the same commit.
- Settings and runtime behavior are documented in `PARAMETERS.md`;
  Simple-node JSON-only keys in `ADVANCED_PARAMETERS.md`; model, Vision, mmproj
  and backend compatibility in `COMPATIBILITY.md`.
- A change to first-use guidance in `README.md` makes the matching change in
  `README.ja.md`.
- Every Markdown file under `docs/` starts with an H1 title followed by
  `Status`, `Last reviewed` and `Update when` lines.
- Adding, removing or changing the role of a file under `docs/` updates
  `docs/index.md` in the same commit.

## Commit Messages

Source: `docs/change-documentation-guidelines.md`.

- One line, no body: `area: Imperative summary`, about 72 characters or fewer,
  with no trailing period.
- `area` is one of `docs`, `compat`, `runtime`, `ui`, `tests` or `release`, and
  matches what the diff changes. A very small change may omit it.
- The message describes every change in the commit, not only part of it.
- Line-ending normalization is its own commit, never mixed with other changes.
