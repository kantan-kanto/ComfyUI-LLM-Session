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
