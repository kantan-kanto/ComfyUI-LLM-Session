# CLAUDE.md

@AGENTS.md

`AGENTS.md` above holds the code rules a diff is checked against; jev-lint reads
only that file. This file holds how to work here and is read only by Claude.

## Environment

- Python: `C:\ComfyUI\comfyui_venv_sycl\Scripts\python.exe`. Do not create
  another virtual environment.
- Before importing `llama_cpp` or running pytest, prepend the DLL directories to
  `PATH` for the current process (PowerShell 7):

  ```powershell
  $llamaDllDirs = @(
      'C:\ComfyUI\comfyui_venv_sycl\Lib\site-packages\llama_cpp\lib'
      'C:\ComfyUI\comfyui_venv_sycl\Lib\site-packages\llama_cpp\bin'
      'C:\ComfyUI\comfyui_venv_sycl\Library\bin'
  )
  $env:PATH = ($llamaDllDirs + $env:PATH) -join [IO.Path]::PathSeparator
  & 'C:\ComfyUI\comfyui_venv_sycl\Scripts\python.exe' -m pytest
  ```

- Run the focused tests for the files you changed, then the full suite before
  reporting a code change done. It runs in about 10 seconds.
- Real-model tests (`pytest -m real_model`) skip unless `LLM_SESSION_TEST_MODELS`
  is set. When they apply (see `docs/testing-rules.md`), set it to
  `C:\ComfyUI\models\LLM\gemma-4-E2B-it-heretic-Q8_K_XL.gguf;C:\ComfyUI\models\LLM\System One\Qwen3.5-9B-Q8_0.gguf`.
  They take about 2 minutes on CPU.
- Mutation testing uses fermut (see "Mutation Testing" in
  `docs/testing-rules.md`). With the DLL `PATH` above, run it from the
  repository root, one source root per run:

  ```powershell
  $fermut = 'C:\ComfyUI\comfyui_venv_sycl\Scripts\fermut.exe'
  $python = 'C:\ComfyUI\comfyui_venv_sycl\Scripts\python.exe'
  & $fermut run core --python $python --diff-only HEAD
  & $fermut run services --python $python --diff-only HEAD
  ```

  Drop `--diff-only HEAD` for a full run before a release, on each source root
  that changed since the previous release tag (see item 3 of "Mutation
  Testing" in `docs/testing-rules.md` for when to skip one). Report the
  survivors that need a test; do not add tests only to raise the score.

## Before Committing and Pushing

[jev-lint](https://github.com/mizchi/jev-lint) sends a change and `AGENTS.md`
to TypeSafe's Jev model and reports where the change breaks a rule. The rules it
runs are chosen in `.jev-lint.yaml`. It needs `TYPESAFE_API_KEY` in the
environment and Node 24; never print the key or write it to a file.

- After `git add` and before `git commit`, run
  `npx -y jev-lint@0.10.0 commits --staged`. It checks the staged change
  against `AGENTS.md`.
- Before `git push`, run `npx -y jev-lint@0.10.0 commits`. It checks every
  unpushed commit, including whether each message describes its diff.
- Check each finding. Fix it when it is right; it can be wrong, so do not change
  code only because of a finding. Report findings you did not act on.
- Verdicts are cached in `.jev-lint/`, which Git ignores.

## When to Read `docs/`

`AGENTS.md` summarizes the rules. Read a `docs/` file only when the task needs
its detail:

| Task | Read |
| --- | --- |
| Moving code between files or layers | `docs/refactoring-rules.md` (split criteria) |
| Adding or changing a model-specific parameter | `docs/model-specific-parameter-flow.md` |
| Adding an advanced Simple config key | `docs/advanced-simple-config-notes.md` |
| Changing behavior that may match a known bug | `docs/known-issues.md` (`Open` entries) |
| Release preparation or release notes | `docs/change-documentation-guidelines.md` |
| Runtime or UI changes that need a human check | `docs/manual-test-checklist.md` |

When a rule in `AGENTS.md` changes, update its source document in `docs/` in the
same commit, and the other way round, so the two never disagree.

## Reporting

At the end of a code change, report:

- what changed and why it is placed where it is;
- the tests run (focused and full) and any check skipped, with the reason;
- the documentation updated, or why none was needed;
- the sections of `docs/manual-test-checklist.md` a human should run. Never say
  manual ComfyUI validation was done unless the user did it;
- remaining limitations or risks;
- one recommended commit message following `AGENTS.md`.

For release work, also give a release title `vX.Y.Z – Short Theme` and draft
release notes in the reply, not in a file.

If a fix would change behavior that the task did not ask to change, do not fix
it; record it in `docs/known-issues.md` or report it.
