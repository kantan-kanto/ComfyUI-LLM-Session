from __future__ import annotations

from pathlib import Path


def test_list_gguf_recursive_handles_extension_and_mmproj_case(load_nodes_module, tmp_path: Path):
    module = load_nodes_module()

    (tmp_path / "ModelA.GGUF").write_text("x", encoding="utf-8")
    (tmp_path / "MMPROJ-ModelA.GGUF").write_text("x", encoding="utf-8")
    (tmp_path / "note.txt").write_text("x", encoding="utf-8")

    models, mmprojs = module._list_gguf_recursive(str(tmp_path))

    assert "ModelA.GGUF" in models
    assert "MMPROJ-ModelA.GGUF" in mmprojs


def test_list_gguf_recursive_hides_secondary_split_gguf_shards(load_nodes_module, tmp_path: Path):
    module = load_nodes_module()
    model_dir = tmp_path / "qwen4"
    model_dir.mkdir()
    for name in (
        "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "Big-Model-00003-OF-00003.GGUF",
        "mmproj-Qwen4-35B-A3B-BF16.gguf",
        "Single-Model.gguf",
    ):
        (model_dir / name).write_text("x", encoding="utf-8")

    models, mmprojs = module._list_gguf_recursive(str(tmp_path))

    # llama.cpp loads the remaining shards from shard 1, so only shard 1 is selectable.
    assert models == [
        "qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "qwen4/Single-Model.gguf",
    ]
    assert mmprojs == ["qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf"]
