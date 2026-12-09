# Build a CPU-First Neural Voice Cloning Pipeline

## Objective

Build a modular, reproducible neural text-to-speech (TTS) and voice-cloning research pipeline using Python and PyTorch.

The entire pipeline must run on Linux CPU environments, particularly GitHub Actions runners, without requiring CUDA, NVIDIA GPUs, or external paid APIs.

The project should support:

1. Audio dataset preparation and validation.
2. Audio preprocessing and feature extraction.
3. Transcript processing and alignment.
4. Speaker representation and conditioning.
5. TTS model training and fine-tuning.
6. Model evaluation.
7. Model checkpointing and export.
8. Local speech generation and inference.

Prioritise modularity, reproducibility, testability and CPU compatibility.

Use recordings from speakers who have explicitly consented to voice cloning. Do not distribute recordings or voice models without the appropriate permissions.

---

## 1. Technology stack

Use the following technologies:

- Python 3.11+
- PyTorch
- TorchAudio
- librosa
- SoundFile
- NumPy
- SciPy
- Hugging Face Datasets
- Hugging Face Transformers where applicable
- SpeechBrain for speaker-related experiments
- ONNX
- ONNX Runtime
- Pydantic
- Hydra for configuration
- pytest
- Ruff for linting and formatting
- MyPy for static type checking
- uv for dependency management
- TensorBoard for training metrics

Avoid dependencies that require CUDA at installation or runtime.

Make CPU the default execution device.

Do not assume every third-party model supports CPU inference or ONNX export. Validate compatibility independently.

---

## 2. Project architecture

Organise the project into independent modules.

```text
voice-cloning/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── dataset-validation.yml
│       └── cpu-training.yml
│
├── configs/
│   ├── data.yaml
│   ├── preprocessing.yaml
│   ├── model.yaml
│   ├── training.yaml
│   ├── evaluation.yaml
│   └── export.yaml
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── src/
│   └── voice_cloning/
│       ├── data/
│       │   ├── dataset.py
│       │   ├── validation.py
│       │   ├── preprocessing.py
│       │   └── augmentation.py
│       │
│       ├── features/
│       │   ├── mel.py
│       │   ├── pitch.py
│       │   ├── phonemes.py
│       │   └── speaker.py
│       │
│       ├── models/
│       │   ├── text_encoder.py
│       │   ├── speaker_encoder.py
│       │   ├── acoustic_model.py
│       │   ├── vocoder.py
│       │   └── tts.py
│       │
│       ├── training/
│       │   ├── trainer.py
│       │   ├── losses.py
│       │   ├── optimizer.py
│       │   └── checkpoint.py
│       │
│       ├── evaluation/
│       │   ├── speaker_similarity.py
│       │   ├── intelligibility.py
│       │   ├── audio_quality.py
│       │   └── metrics.py
│       │
│       ├── export/
│       │   ├── pytorch.py
│       │   ├── safetensors.py
│       │   └── onnx.py
│       │
│       ├── inference/
│       │   ├── synthesizer.py
│       │   └── audio_writer.py
│       │
│       ├── utils/
│       │   ├── device.py
│       │   ├── reproducibility.py
│       │   └── logging.py
│       │
│       └── cli.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│
├── checkpoints/
├── exports/
├── outputs/
├── pyproject.toml
├── uv.lock
├── Makefile
└── README.md
```

Keep the implementation modular. Avoid putting the entire pipeline into one script.

---

## 3. Dataset pipeline

Implement support for datasets containing:

- WAV audio recordings.
- Corresponding text transcripts.
- Speaker identifiers.
- Optional metadata such as language, accent and recording conditions.

Use a metadata format similar to:

```csv
audio_path,text,speaker_id,language
audio/001.wav,Hello there,speaker_001,en
audio/002.wav,How are you?,speaker_001,en
audio/003.wav,Good morning,speaker_002,en
```

Implement dataset validation:

- Audio file existence.
- Audio readability.
- Sample rate consistency.
- Channel count.
- Duration constraints.
- Empty transcripts.
- Duplicate recordings.
- Invalid speaker identifiers.
- Missing metadata.
- Audio clipping and silence detection.

Generate a dataset validation report.

Never silently discard invalid samples.

---

## 4. Audio preprocessing

Implement configurable preprocessing:

- Convert audio to mono when appropriate.
- Resample to the model's expected sample rate.
- Normalise audio consistently.
- Remove invalid or corrupted recordings.
- Segment long recordings.
- Preserve transcript-to-audio correspondence.
- Extract mel-spectrograms.
- Extract pitch and energy features where required.

Do not apply aggressive denoising or augmentation by default.

Cache expensive preprocessing results so subsequent training runs do not repeat unnecessary operations.

Make preprocessing deterministic.

---

## 5. Model architecture

Use a modular architecture with the following conceptual components:

### Text encoder

Convert text or phoneme sequences into learned representations.

### Speaker encoder

Extract speaker representations from reference recordings.

### Acoustic generator

Generate acoustic representations conditioned on text and speaker identity.

### Vocoder

Convert generated acoustic representations into waveform audio.

Design clear interfaces between the components.

Start with a small, CPU-compatible baseline architecture for integration testing.

Do not attempt to reproduce a large pretrained TTS model from scratch.

Keep the model interface independent of the selected architecture so alternative implementations, including F5-TTS and CosyVoice, can be evaluated later.

---

## 6. Training pipeline

Implement a configurable training engine.

Requirements:

- CPU-only training.
- Deterministic random seeds.
- Configurable batch size.
- Gradient accumulation.
- Gradient clipping.
- Learning-rate scheduling.
- Checkpointing.
- Early stopping.
- Training and validation splits.
- Training and validation loss tracking.
- Resume training from checkpoints.

Use a small baseline model and synthetic or appropriately licensed sample data for CI.

Support configurable training objectives, including:

- Mel reconstruction loss.
- Duration loss where applicable.
- Pitch loss where applicable.
- Speaker identity loss where applicable.

Do not assume every model requires every loss.

The training pipeline must save:

1. Latest checkpoint.
2. Best validation checkpoint.
3. Training configuration.
4. Optimizer state.
5. Scheduler state.
6. Training history.
7. Model metadata.

Use `.pt` or `.pth` for resumable PyTorch training checkpoints.

Use Safetensors for portable model weights where compatible.

---

## 7. Evaluation pipeline

Implement independent evaluation modules.

Evaluate:

- Speaker similarity.
- Speech intelligibility.
- Word error rate.
- Audio reconstruction quality.
- Audio duration.
- Output validity.
- Inference latency.

Support automatic evaluation and optional human evaluation.

Do not claim that a model reproduces a speaker accurately based on reconstruction loss alone.

Store evaluation results in JSON and CSV.

Generate plots for training and evaluation metrics.

---

## 8. Model export

Implement three export targets.

### PyTorch

Save:

- Model weights.
- Model configuration.
- Architecture metadata.

### Safetensors

Export inference weights where the architecture supports it.

### ONNX

Export supported model components independently.

Requirements:

- Validate ONNX graph.
- Run ONNX Runtime CPU inference.
- Compare PyTorch and ONNX outputs within defined numerical tolerances.
- Document unsupported operations.
- Preserve dynamic input dimensions where practical.

Do not claim successful ONNX export without actually executing inference.

---

## 9. Inference pipeline

Implement local CPU inference.

Input:

- Text.
- Optional reference audio.
- Model checkpoint.
- Inference configuration.

Output:

- Generated WAV audio.

Support configurable:

- Speaker conditioning.
- Generation parameters.
- Output sample rate.
- Audio duration limits.

The inference API should be independent of the training implementation.

---

## 10. GitHub Actions

Implement Linux CPU-only GitHub Actions workflows.

### CI workflow

Run on:

- Push.
- Pull request.
- Manual dispatch.

Steps:

1. Checkout repository.
2. Set up Python.
3. Install uv.
4. Restore dependency cache.
5. Install locked dependencies.
6. Run Ruff.
7. Run MyPy.
8. Run unit tests.
9. Run integration tests.
10. Verify CPU-only inference.
11. Generate test reports.

### Dataset validation workflow

Run when dataset metadata or preprocessing code changes.

Steps:

1. Load a small test dataset.
2. Validate metadata.
3. Validate audio files.
4. Execute preprocessing.
5. Verify extracted features.
6. Generate validation report.

Never upload private voice recordings to GitHub Actions artifacts.

### CPU training workflow

Run manually or on changes to model/training code.

Steps:

1. Load a small CI dataset.
2. Initialise the model.
3. Execute a short CPU training run.
4. Validate loss calculations.
5. Save checkpoint.
6. Reload checkpoint.
7. Execute inference.
8. Verify generated WAV output.
9. Test model export where supported.

Keep this workflow small enough for a standard GitHub-hosted Linux runner.

Do not run full production training automatically on every commit.

---

## 11. CPU optimisation

The entire pipeline must explicitly support CPU execution.

Requirements:

- Explicit device selection.
- CPU fallback.
- Configurable number of threads.
- Configurable DataLoader workers.
- Small configurable batch sizes.
- Gradient accumulation.
- Efficient audio caching.
- Avoid unnecessary tensor copies.
- Avoid loading the entire dataset into memory.
- Support mixed precision only when the CPU backend supports the relevant operations.

Provide a CPU environment diagnostic command.

Example:

```bash
python -m voice_cloning.cli diagnose
```

The command should report:

- Python version.
- PyTorch version.
- CPU availability.
- Number of CPU cores.
- Memory availability where detectable.
- Installed audio dependencies.
- ONNX Runtime availability.
- Supported execution providers.

---

## 12. Developer interface

Implement a simple CLI.

Expected commands:

```bash
# Environment diagnostics
voice-cloning diagnose

# Validate dataset
voice-cloning data validate

# Preprocess dataset
voice-cloning data preprocess

# Train baseline model
voice-cloning train --config configs/training.yaml

# Resume training
voice-cloning train --resume checkpoints/latest.pt

# Evaluate
voice-cloning evaluate --checkpoint checkpoints/best.pt

# Export
voice-cloning export --checkpoint checkpoints/best.pt

# Generate speech
voice-cloning synthesize \
  --checkpoint checkpoints/best.pt \
  --text "Hello, how are you?" \
  --output outputs/generated.wav
```

---

## 13. Engineering requirements

- Full type annotations.
- No use of `Any` unless absolutely necessary and documented.
- Small, focused modules.
- Clear error messages.
- Structured logging.
- Reproducible configuration.
- No hardcoded machine-specific paths.
- No hidden network dependencies during CPU tests.
- No unnecessary abstraction.
- No placeholder implementations presented as functional.
- No fake training metrics.
- No fabricated model exports.

Use dependency injection for model components where practical.

Provide complete implementations rather than isolated code snippets.

---

## 14. Implementation phases

Implement the project incrementally.

### Phase 1: Foundation

Project structure, dependencies, CLI, logging, configuration and CPU diagnostics.

### Phase 2: Data

Dataset metadata, validation, preprocessing and feature extraction.

### Phase 3: Baseline model

Implement a small, functional CPU-compatible TTS baseline.

### Phase 4: Training

Training loop, loss functions, checkpoints and reproducibility.

### Phase 5: Evaluation

Speaker similarity, intelligibility and audio-quality evaluation.

### Phase 6: Export

PyTorch, Safetensors and ONNX export with actual inference verification.

### Phase 7: GitHub Actions

CI, dataset validation and CPU training workflows.

### Phase 8: Documentation

Architecture documentation, setup guide, training guide and inference examples.

At the end of each phase:

- Run relevant tests.
- Fix failures.
- Update documentation.
- Ensure existing functionality remains operational.

## Final acceptance criteria

The project is complete when:

1. A clean Linux environment can install the project using `uv sync`.
2. Dataset validation works.
3. Audio preprocessing works.
4. A baseline model can train on CPU.
5. Training checkpoints can be saved and resumed.
6. The model can generate a valid WAV file.
7. Evaluation produces machine-readable reports.
8. ONNX export is validated where supported.
9. GitHub Actions passes without CUDA.
10. The complete process is documented.

Start with Phase 1. Do not attempt to implement every component simultaneously. Establish a working, tested CPU pipeline before introducing more sophisticated pretrained architectures.
