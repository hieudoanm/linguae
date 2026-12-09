"""Character vocabulary and text encoding."""

from __future__ import annotations

_PAD = 0
_UNK = 1


class CharVocab:
    def __init__(self, chars: str) -> None:
        self.chars = ["<pad>", "<unk>"] + sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, _UNK) for c in text]

    @classmethod
    def from_texts(cls, texts: list[str]) -> CharVocab:
        return cls("".join(texts))

    def save(self, path: str) -> None:
        import json

        with open(path, "w") as f:
            json.dump(self.chars, f)

    @classmethod
    def load(cls, path: str) -> CharVocab:
        import json

        with open(path) as f:
            chars = json.load(f)
        vocab = cls.__new__(cls)
        vocab.chars = chars
        vocab.stoi = {c: i for i, c in enumerate(chars)}
        return vocab
