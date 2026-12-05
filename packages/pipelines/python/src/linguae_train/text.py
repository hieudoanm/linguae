"""Text normalisation and character encoding.

Must stay byte-compatible with ``crates/linguae-core/src/text.rs`` — changes
here invalidate trained artifacts.
"""

import unicodedata

PAD_ID = 0
UNK_ID = 1


def is_whitespace(character: str) -> bool:
    # Python's str.isspace() already treats \x1c-\x1f as whitespace, matching
    # the behaviour the Rust implementation replicates manually.
    return character.isspace()


def normalize_text(text: str) -> str:
    """NFC-normalise and collapse whitespace without changing case/accents."""
    normalized = unicodedata.normalize("NFC", text)
    output: list[str] = []
    pending_space = False
    for character in normalized:
        if is_whitespace(character):
            if output:
                pending_space = True
        else:
            if pending_space:
                output.append(" ")
                pending_space = False
            output.append(character)
    return "".join(output)


def encode_text(text: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    """Encode one string as character IDs, unknown chars -> UNK_ID."""
    normalized = normalize_text(text)
    encoded = [
        vocabulary.get(character, UNK_ID) for character in normalized[:max_length]
    ]
    if not encoded:
        encoded.append(UNK_ID)
    return encoded
