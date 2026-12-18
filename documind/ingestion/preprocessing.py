"""Text preprocessing for DocuMind AI.

The goal is clean text with stable paragraph boundaries. Paragraphs stay
separate with exactly one blank line between them. Meaningful content is not
removed.
"""

import re

# Characters that are invisible or not useful for retrieval.
# Keep normal newlines and tabs; they are handled below.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufeff]")

# Spaces and tabs that appear more than once in a row.
_INLINE_SPACES = re.compile(r"[ \t]+")

# Three or more newlines = more than one blank line between paragraphs.
_MANY_NEWLINES = re.compile(r"\n{3,}")


def preprocess_text(text: str) -> str:
    """Clean extracted text and keep paragraph boundaries.

    Steps:
        1. Return an empty string for empty input.
        2. Remove control characters that carry no meaning.
        3. Replace non-breaking spaces with normal spaces.
        4. Normalise line endings (Windows, old Mac) to "\\n".
        5. Remove trailing spaces on each line.
        6. Collapse repeated spaces and tabs on each line.
        7. Collapse two or more blank lines into one blank line.
        8. Strip leading and trailing whitespace.

    Args:
        text: Raw text from a file.

    Returns:
        Cleaned text. Paragraphs are separated by one blank line.
    """
    if not text:
        return ""

    # Remove invisible control characters. \n and \t are kept for now.
    cleaned = _CONTROL_CHARS.sub("", text)

    # Non-breaking spaces (common in PDF text) become normal spaces.
    cleaned = cleaned.replace("\u00a0", " ")

    # Make all line endings the same, then handle each line.
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    lines = []
    for line in cleaned.split("\n"):
        # Collapse repeated spaces and tabs inside a line.
        line = _INLINE_SPACES.sub(" ", line)
        # Remove spaces at the start and end of the line.
        lines.append(line.strip())

    cleaned = "\n".join(lines)

    # Three or more newlines mean two or more blank lines.
    # Replace them with two newlines (one blank line).
    cleaned = _MANY_NEWLINES.sub("\n\n", cleaned)

    return cleaned.strip()
