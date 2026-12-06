from __future__ import annotations

import pytest

from core.continue_rewrite import rewrite_continue_prompt


def _detector(lang: str):
    def _inner(_history):
        return lang

    return _inner


def test_rewrite_disabled_keeps_original_text() -> None:
    result = rewrite_continue_prompt(
        user_text="continue please",
        history={},
        rewrite_continue=False,
        detect_history_language=_detector("ja"),
    )
    assert result.user_text_for_model == "continue please"
    assert result.rewritten is False
    assert result.detected_language is None


def test_non_continue_text_keeps_original() -> None:
    result = rewrite_continue_prompt(
        user_text="hello",
        history={},
        rewrite_continue=True,
        detect_history_language=_detector("en"),
    )
    assert result.user_text_for_model == "hello"
    assert result.rewritten is False


def test_continue_rewrites_for_ja() -> None:
    result = rewrite_continue_prompt(
        user_text="  Continue",
        history={"turns": []},
        rewrite_continue=True,
        detect_history_language=_detector("ja"),
    )
    assert result.rewritten is True
    assert result.detected_language == "ja"
    assert "最後の完全な文から続けてください" in result.user_text_for_model


def test_continue_rewrites_for_unknown_language_uses_fallback() -> None:
    result = rewrite_continue_prompt(
        user_text="continue",
        history={},
        rewrite_continue=True,
        detect_history_language=_detector("fr"),
    )
    assert result.rewritten is True
    assert result.detected_language == "fr"
    assert result.user_text_for_model == "Continue from the last complete sentence. Do not repeat previous content."


@pytest.mark.parametrize(
    ("lang", "expected"),
    [
        (
            "zh",
            "从最后一个完整的句子继续。"
            "不要重复之前的短语、列表、标题或段落。"
            "如果你开始重复词语或地名，立即停止并写一个一句话摘要。",
        ),
        (
            "ja",
            "最後の完全な文から続けてください。"
            "以前のフレーズ、リスト、見出し、セクションを繰り返さないでください。"
            "単語や地名を繰り返し始めたら、すぐに停止して1文の要約を書いてください。",
        ),
        (
            "en",
            "Continue from the last complete sentence. "
            "Do not repeat previous phrases, lists, headings, or sections. "
            "If you start repeating words or place names, stop immediately and write a 1-sentence summary instead.",
        ),
    ],
    ids=["zh", "ja", "en"],
)
def test_continue_rewrites_to_language_specific_prompt(lang, expected) -> None:
    result = rewrite_continue_prompt(
        user_text="continue",
        history={},
        rewrite_continue=True,
        detect_history_language=_detector(lang),
    )

    assert result.user_text_for_model == expected


def test_missing_user_text_is_passed_as_empty_text() -> None:
    result = rewrite_continue_prompt(
        user_text=None,
        history={},
        rewrite_continue=True,
        detect_history_language=_detector("en"),
    )

    assert result.user_text_for_model == ""
    assert result.rewritten is False
