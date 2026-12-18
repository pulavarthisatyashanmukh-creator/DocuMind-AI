"""Tests for text preprocessing."""

from documind.ingestion.preprocessing import preprocess_text


def test_empty_input_returns_empty_string():
    assert preprocess_text("") == ""
    assert preprocess_text("   \n\t  ") == ""


def test_paragraph_boundaries_are_preserved():
    text = "First paragraph line one.\nFirst paragraph line two.\n\nSecond paragraph."
    result = preprocess_text(text)
    assert result == (
        "First paragraph line one.\nFirst paragraph line two.\n\nSecond paragraph."
    )


def test_multiple_blank_lines_become_one_blank_line():
    text = "Para one.\n\n\n\n\nPara two.\n\n\nPara three."
    assert preprocess_text(text) == "Para one.\n\nPara two.\n\nPara three."


def test_extra_spaces_and_tabs_are_collapsed():
    text = "Hello    world\t\tfrom \t Python  ."
    assert preprocess_text(text) == "Hello world from Python ."


def test_windows_and_old_mac_line_endings():
    text = "Line one.\r\nLine two.\r\rLine three."
    assert preprocess_text(text) == "Line one.\nLine two.\n\nLine three."


def test_control_characters_are_removed():
    text = "Clean\x00 text\x0b with\x0c control\x07 chars."
    assert preprocess_text(text) == "Clean text with control chars."


def test_non_breaking_space_becomes_normal_space():
    text = "Hello\u00a0world."
    assert preprocess_text(text) == "Hello world."


def test_bom_and_outer_whitespace_are_removed():
    text = "\ufeff  Content here.  \n"
    assert preprocess_text(text) == "Content here."


def test_meaningful_content_is_kept():
    text = "Python 3.12 costs 0 USD. Email: user@example.com (test)."
    assert preprocess_text(text) == text


def test_trailing_spaces_on_lines_are_removed():
    text = "Line with spaces   \nNext line  "
    assert preprocess_text(text) == "Line with spaces\nNext line"


def test_none_like_empty_values_are_not_required():
    # Non-string input is not supported; check an empty string only.
    assert preprocess_text("") == ""
