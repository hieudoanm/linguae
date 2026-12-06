"""Training pipeline for the Linguae character-level language detector.

Python port of ``packages/pipelines/rust/written``. Loads the shared datasets under
``packages/pipelines/data/written/datasets``, cleans and splits them, builds a character
vocabulary, trains a CharCNN with PyTorch, evaluates it, renders plots and
exports a safetensors artifact that ``linguae-core`` and the CLI can load.
"""
