"""Character vocabulary with reserved pad/unknown ids."""

from .text import UNK_ID, encode_text

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN]


class Vocabulary:
    """Character vocabulary built from the training split only."""

    def __init__(self, token_to_id: dict[str, int], char_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.char_to_id = char_to_id

    @classmethod
    def from_texts(cls, texts) -> Vocabulary:
        characters = sorted({c for text in texts for c in text})
        token_to_id = {token: index for index, token in enumerate(SPECIAL_TOKENS)}
        char_to_id = {}
        for index, character in enumerate(characters, start=len(SPECIAL_TOKENS)):
            token_to_id[character] = index
            char_to_id[character] = index
        return cls(token_to_id, char_to_id)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def encode(self, text: str, max_length: int) -> list[int]:
        return encode_text(text, self.char_to_id, max_length)

    def unknown_character_rate(self, records) -> float:
        total = 0
        unknown = 0
        for record in records:
            for character in record.text:
                total += 1
                if character not in self.char_to_id:
                    unknown += 1
        return unknown / total if total else 0.0


__all__ = [
    "PAD_ID",
    "PAD_TOKEN",
    "SPECIAL_TOKENS",
    "UNK_ID",
    "UNK_TOKEN",
    "Vocabulary",
]
