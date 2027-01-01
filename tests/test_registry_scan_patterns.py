from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_FILES = [
    *_ROOT.glob("*.py"),
    *(path for folder in ("core", "services", "infra") for path in (_ROOT / folder).rglob("*.py")),
]
# The Comfy Registry scan flags these even inside comments and messages.
_DYNAMIC_EXECUTION = re.compile(r"\b(?:eval|exec)\s*\(")


@pytest.mark.parametrize("path", _RUNTIME_FILES, ids=lambda path: path.relative_to(_ROOT).as_posix())
def test_runtime_text_has_no_dynamic_execution_call_the_registry_scan_flags(path):
    lines = path.read_text(encoding="utf-8").splitlines()

    assert [line for line in lines if _DYNAMIC_EXECUTION.search(line)] == []
