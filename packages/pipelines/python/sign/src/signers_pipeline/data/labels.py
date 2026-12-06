"""ASL alphabet labels.

The static-image dataset covers the 24 fingerspelling letters that can be
posed as a still image: A–I and K–Y. ``J`` and ``Z`` are dynamic signs
(motion is the signal) and are excluded.
"""

LABELS: tuple[str, ...] = tuple("ABCDEFGHIKLMNOPQRSTUVWXY")
