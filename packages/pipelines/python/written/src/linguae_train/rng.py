"""Small deterministic RNG used for splits and sampling.

SplitMix64 — a faithful port of ``packages/pipelines/rust/written/src/rng.rs`` so that
index shuffling and capping behave identically to the Rust pipeline.
"""

MASK = (1 << 64) - 1


class Rng:
    def __init__(self, seed: int):
        self.state = seed & MASK

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
        return value ^ (value >> 31)

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)

    def next_f32(self) -> float:
        return self.next_f64()

    def shuffle(self, items: list) -> None:
        for index in range(len(items) - 1, 0, -1):
            swap = self.next_u64() % (index + 1)
            items[index], items[swap] = items[swap], items[index]

    def choose_indices(self, length: int, count: int) -> list[int]:
        """Pick ``count`` distinct indices from ``0..length``, sorted."""
        if count >= length:
            return list(range(length))
        indices = list(range(length))
        self.shuffle(indices)
        indices = indices[:count]
        indices.sort()
        return indices
