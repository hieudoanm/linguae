# OpenVoice Rust Workspace

Rust implementation of the `voice` command plus the training and
data-preparation pipelines. The CLI loads the trained artifact — preferably
the single-file `voice.pt` bundle — and prints one prediction per input
string.

The workspace contains four crates:

```text
crates/
├── voice-core/   # artifact loading (.pt + directory), text preprocessing, CharCNN forward pass
└── voice-cli/    # `voice` binary (clap)

packages/pipelines/
├── data/           # `voice-data` — dataset conversion + word extraction
└── rust/           # `voice-train` — training, evaluation, plots, export
```

`voice-core` reads either the single-file `voice.pt` PyTorch checkpoint
(weights + config + vocabulary + labels in one archive) or an artifact
directory (`config.json`, `vocabulary.json`, `labels.json`,
`model.safetensors`) with [Candle](https://github.com/huggingface/candle), so
the CLI does not need Python or PyTorch at runtime. Legacy `model.pt`
artifacts are also accepted.

`voice-data` converts the raw WiLI-2018 split files and the Tatoeba TSV into
the CSVs consumed by training, and extracts the most frequent words per language
from WiLI for short-string detection.

`voice-train` ports the former Python trainer to Rust: it cleans and splits
the sources, builds the vocabulary, trains the CharCNN, evaluates it, renders
SVG plots, and exports the safetensors artifact. See
[`voice-train/README.md`](../packages/pipelines/rust/written/README.md).

## Build

```bash
cargo build --release -p voice
./target/release/voice "Bonjour tout le monde"
```

## Usage

```bash
voice "Bonjour tout le monde, comment allez-vous aujourd'hui dans ce beau monde"
# fra

voice --confidence "Hello world, this is a longer English text to test language detection"
# eng	0.6114

printf 'Привет, мир, это более длинный русский текст' | voice
# rus

voice --file sentences.txt
# one language code per non-empty line

voice --json "Bonjour tout le monde, comment allez-vous ?"
# {"text":"...","language":"fra","confidence":0.826987,"top_k":[...]}
```

`--file` and `--json` can be combined; JSON output is emitted as one object per
line so it pipes cleanly into `jq`.

## Options

| Option                | Description                                                                                                                                                          |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TEXT`                | Text to classify. When omitted, stdin is read.                                                                                                                       |
| `--file, -f PATH`     | Classify each non-empty line of a UTF-8 file.                                                                                                                        |
| `--artifact, -a PATH` | Artifact file (`.pt`) or directory. Defaults to `packages/pipelines/rust/written/artifacts/models/voice.pt`, then `packages/pipelines/rust/written/artifacts/voice`. |
| `--device TEXT`       | Inference device: `cpu` (default), `cuda`, or `metal` (`mps` is an alias for `metal`).                                                                               |
| `--top-k, -k INT`     | Number of alternatives included in JSON output (1–20, default 3).                                                                                                    |
| `--confidence, -c`    | Append the confidence score in plain-text output.                                                                                                                    |
| `--json`              | Emit JSON Lines with text, language, confidence and alternatives.                                                                                                    |
| `--version, -V`       | Print the CLI version.                                                                                                                                               |

The artifact can be set with `VOICE_ARTIFACT_DIR` — either a `.pt` file or a
directory. The model
performs **single-label classification per string**; it does not detect
mixed-language spans.

`cuda` and `metal` require building with the matching feature:

```bash
cargo build --release -p voice --features cuda
cargo build --release -p voice --features metal
```

## Data preparation

Run from the repo root (the crate discovers `packages/pipelines/data/written/datasets`
automatically, or set `VOICE_DATA_DIR` to override it):

```bash
cargo run --release -p voice-data -- wili
cargo run --release -p voice-data -- tatoeba
cargo run --release -p voice-data -- words
# or all three in order
cargo run --release -p voice-data -- all
```

| Subcommand | Input                                                                           | Output                                                                                     |
| ---------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `wili`     | `packages/pipelines/data/written/datasets/txt/wili-2018/{x,y}_{train,test}.txt` | `packages/pipelines/data/written/datasets/csv/wili-2018.csv` (`text,language`)             |
| `tatoeba`  | `packages/pipelines/data/written/datasets/csv/tatoeba.tsv`                      | `packages/pipelines/data/written/datasets/csv/tatoeba.csv` (`id,language,text`)            |
| `words`    | WiLI train + test splits                                                        | `packages/pipelines/data/written/datasets/csv/wili-2018-words.csv` (`text,language,count`) |

`words` keeps up to 100,000 of the most frequent words per language, ordered by
language, then descending frequency, then word. Pass `--max-words N` to change
the cap (`0` keeps every word) or `--train-only` to exclude the WiLI test split.
Tokens are NFC-normalised, lowercased Unicode words; numbers, punctuation, and
tokens longer than 64 characters are dropped, and scripts without spaces (for
example Chinese and Japanese) are split into characters.

Every subcommand honours `VOICE_DATA_DIR`, `VOICE_WILI_DIR`,
`VOICE_WILI_CSV`, `VOICE_TATOEBA_TSV`, `VOICE_TATOEBA_CSV`, and
`VOICE_WILI_WORDS_CSV`. Outputs are written atomically, and the reported
SHA-256 covers the completed file.

## Training

`voice-train` ports the Python trainer to Rust. It reads the prepared CSVs,
trains the CharCNN, evaluates it, writes SVG plots, and exports
`model.safetensors` plus the metadata files:

```bash
cargo run --release -p voice-train -- train
cargo run --release -p voice-train -- verify --device cpu
```

`train` is the default subcommand; `convert` migrates a legacy `model.pt`
artifact and `verify` loads an artifact and prints sample predictions. See
[`voice-train/README.md`](voice-train/README.md) for all options and
environment variables.

## Test

```bash
cargo test --workspace
```

`voice-core/tests/parity.rs` compares the Rust forward pass against golden
predictions generated by the Python artifact (`tests/fixtures/golden.json`).
Labels must match exactly and confidence/top-k scores must agree within `1e-5`.

`voice-data/tests/` builds temporary WiLI-2018 and Tatoeba fixtures and covers
each conversion, word extraction, error handling, and the CLI subcommands.

## Artifact resolution

The CLI searches for the artifact in this order:

1. Explicit `--artifact PATH` or `VOICE_ARTIFACT_DIR` (a `.pt` file or a
   directory).
2. The current directory and its parents:
   `<root>/packages/pipelines/rust/written/artifacts/models/voice.pt` (preferred),
   then `<root>/packages/pipelines/rust/written/artifacts/voice`, then
   `<root>/artifacts/voice`.
3. The executable's directory and its parents (up to four levels).
4. The `voice.pt` bundled into the binary (`crates/voice-core/model/`),
   materialized to the temp dir on first use — the CLI works with no
   artifact file at all.

A `.pt` file is self-contained. A directory artifact must contain
`config.json`, `vocabulary.json`, `labels.json`, and either
`model.safetensors` (preferred) or a legacy `model.pt`.

## Note on text length

The model truncates inputs to 256 characters. It performs best on texts of at
least ~50–100 characters; very short texts may produce low-confidence or
incorrect predictions.
