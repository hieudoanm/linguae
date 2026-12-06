"""Encoded splits and batch collation.

Mirrors ``packages/pipelines/rust/written/src/data.rs``.
"""

from dataclasses import dataclass, field

import torch

from .source import Record
from .vocab import PAD_ID, Vocabulary


@dataclass
class EncodedSplit:
    sequences: list[list[int]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    char_lengths: list[int] = field(default_factory=list)

    @classmethod
    def from_records(
        cls,
        records: list[Record],
        vocabulary: Vocabulary,
        label_to_idx: dict[str, int],
        max_length: int,
    ) -> EncodedSplit:
        split = cls()
        for record in records:
            try:
                label = label_to_idx[record.language]
            except KeyError:
                raise ValueError(
                    f"label {record.language!r} is missing from the label mapping"
                )
            split.sequences.append(vocabulary.encode(record.text, max_length))
            split.labels.append(label)
            split.char_lengths.append(len(record.text))
        return split

    def __len__(self) -> int:
        return len(self.sequences)

    def is_empty(self) -> bool:
        return not self.sequences


@dataclass
class Batch:
    input_ids: torch.Tensor  # (batch, length) int64
    mask: torch.Tensor  # (batch, 1, length) float32
    targets: torch.Tensor  # (batch,) int64
    size: int


def collate(
    sequences: list[list[int]], targets: list[int], device: torch.device
) -> Batch:
    """Right-pad a batch of sequences and build the padding mask."""
    if not sequences:
        raise ValueError("empty batch")
    if len(sequences) != len(targets):
        raise ValueError(
            f"batch size mismatch: {len(sequences)} sequences and {len(targets)} targets"
        )
    length = max(len(s) for s in sequences)
    length = max(length, 1)
    batch = len(sequences)

    ids = torch.full((batch, length), PAD_ID, dtype=torch.long)
    mask = torch.zeros((batch, 1, length), dtype=torch.float32)
    for row, sequence in enumerate(sequences):
        for position, token_id in enumerate(sequence):
            ids[row, position] = token_id
            mask[row, 0, position] = 0.0 if token_id == PAD_ID else 1.0

    return Batch(
        input_ids=ids.to(device),
        mask=mask.to(device),
        targets=torch.tensor(targets, dtype=torch.long, device=device),
        size=batch,
    )
