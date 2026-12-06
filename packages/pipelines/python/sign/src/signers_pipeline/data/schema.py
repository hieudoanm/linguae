"""Feature-layout constants for the landmark dataset.

Each sample is a row of ``FEATURE_COUNT`` floats followed by one label
column. The floats are, in order:

1. ``N_LANDMARKS`` landmarks × 3 coords — each landmark expressed
   relative to the wrist (landmark 0) and divided by the wrist→middle-
   finger-MCP (landmark 9) distance, making the features scale- and
   position-invariant.
2. ``N_CONNECTIONS`` hand connections × 3 — raw bone vectors between
   connected landmarks.
"""

from signers_pipeline.data.labels import LABELS

N_LANDMARKS = 21
N_CONNECTIONS = 21
FEATURE_COUNT = N_LANDMARKS * 3 + N_CONNECTIONS * 3  # 63 + 63 = 126
LABEL_COUNT = len(LABELS)
