"""Character-level CNN matching the exported ``CharCNN`` module.

Tensor names/shapes mirror the candle VarMap layout so ``state_dict()`` can be
saved directly as ``model.safetensors`` for ``linguae-core``:

- ``embedding.weight``            (vocab_size, embedding_dim)
- ``convolutions.{i}.weight``     (filters, embedding_dim, kernel_size)
- ``convolutions.{i}.bias``       (filters,)
- ``classifier.weight``           (num_classes, in_features)
- ``classifier.bias``             (num_classes,)
- ``length_embedding.weight``     (6, length_embedding_dim)
"""

import torch
import torch.nn.functional as F
from torch import nn

LENGTH_BUCKETS = ((0, 10), (11, 25), (26, 50), (51, 100), (101, 160))


def length_categories(lengths: torch.Tensor) -> torch.Tensor:
    """Bucket sequence lengths into the 6 length-embedding categories."""
    categories = torch.full_like(lengths, 5, dtype=torch.long)
    for index, (low, high) in enumerate(LENGTH_BUCKETS):
        categories[(lengths >= low) & (lengths <= high)] = index
    categories[lengths == 0] = 0
    return categories


class CharCnn(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int,
        num_filters: list[int],
        kernel_sizes: list[int],
        dropout: float,
        length_embedding: bool,
        length_embedding_dim: int = 8,
        mean_pooling: bool = True,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.convolutions = nn.ModuleList(
            nn.Conv1d(
                embedding_dim,
                filters,
                kernel_size,
                padding=kernel_size // 2,
            )
            for filters, kernel_size in zip(num_filters, kernel_sizes)
        )
        pooled_dim = sum(num_filters) * (2 if mean_pooling else 1)
        if length_embedding:
            pooled_dim += length_embedding_dim
        self.classifier = nn.Linear(pooled_dim, num_classes)
        self.length_embedding = (
            nn.Embedding(6, length_embedding_dim) if length_embedding else None
        )
        self.mean_pooling = mean_pooling
        self.dropout = dropout

    def forward(self, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """input_ids (B, L) long; mask (B, 1, L) float -> logits (B, C)."""
        # (B, L, D) -> (B, D, L); padding positions zeroed by the mask.
        embedded = self.embedding(input_ids).transpose(1, 2) * mask
        lengths = mask.sum(dim=2).squeeze(1)
        pooled = []

        for convolution in self.convolutions:
            features = F.relu(convolution(embedded))
            valid = mask.expand_as(features)
            masked = features * valid
            pooled.append(masked.amax(dim=2))
            if self.mean_pooling:
                count = valid.sum(dim=2).clamp(min=1.0)
                pooled.append(masked.sum(dim=2) / count)

        if self.length_embedding is not None:
            categories = length_categories(lengths.long())
            pooled.append(self.length_embedding(categories))

        representation = torch.cat(pooled, dim=1)
        if self.training and self.dropout > 0.0:
            representation = F.dropout(representation, self.dropout, training=True)
        return self.classifier(representation)


def load_state_dict(
    path,
    vocab_size: int,
    num_classes: int,
    embedding_dim: int,
    num_filters: list[int],
    kernel_sizes: list[int],
    dropout: float,
    length_embedding: bool,
    mean_pooling: bool,
    length_embedding_dim: int = 8,
    device: torch.device | str = "cpu",
) -> CharCnn:
    """Build the model and load weights from a safetensors checkpoint."""
    from safetensors.torch import load_file

    model = CharCnn(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        num_filters=num_filters,
        kernel_sizes=kernel_sizes,
        dropout=dropout,
        length_embedding=length_embedding,
        length_embedding_dim=length_embedding_dim,
        mean_pooling=mean_pooling,
    )
    state = load_file(str(path), device=str(device))
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model
