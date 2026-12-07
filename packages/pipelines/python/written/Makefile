.PHONY: sync fetch wili tatoeba words csv train convert verify lint test clean

UV ?= uv
CARGO ?= cargo
ROOT ?= ../../../..
DATA_DIR ?= $(ROOT)/packages/pipelines/data/written/datasets
LINGUAE_DATA ?= $(CARGO) run --quiet --release --manifest-path $(ROOT)/Cargo.toml -p linguae-data -- --data-dir $(DATA_DIR)
TRAIN ?= $(UV) run --extra dev linguae-train-py

sync:
	$(UV) sync --extra dev

fetch:
	$(ROOT)/packages/pipelines/data/written/fetch.sh $(DATA_DIR)

wili:
	$(LINGUAE_DATA) wili

tatoeba:
	$(LINGUAE_DATA) tatoeba

words:
	$(LINGUAE_DATA) words

csv: wili tatoeba words

train:
	LINGUAE_DATA_DIR=$(DATA_DIR) $(TRAIN) train

convert:
	$(TRAIN) convert --source $(SOURCE) --destination $(DESTINATION) --overwrite

verify:
	$(TRAIN) verify --device cpu

lint:
	$(UV) run --extra dev ruff check src/
	$(UV) run --extra dev ruff format --check src/

test:
	$(UV) run --extra dev pytest

clean:
	rm -f $(DATA_DIR)/csv/wili-2018.csv $(DATA_DIR)/csv/tatoeba.csv $(DATA_DIR)/csv/wili-2018-words.csv
