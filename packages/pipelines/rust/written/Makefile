.PHONY: fetch wili tatoeba words csv train convert verify clean

CARGO ?= cargo
CRATES_MANIFEST ?= ../../../../Cargo.toml
DATA_DIR ?= ../../data/written/datasets
VOICE_DATA ?= $(CARGO) run --quiet --release --manifest-path $(CRATES_MANIFEST) -p voice-data -- --data-dir $(DATA_DIR)
VOICE_TRAIN ?= $(CARGO) run --quiet --release --manifest-path $(CRATES_MANIFEST) -p voice-train --

fetch:
	../../data/written/fetch.sh $(DATA_DIR)

wili:
	$(VOICE_DATA) wili

tatoeba:
	$(VOICE_DATA) tatoeba

words:
	$(VOICE_DATA) words

csv: wili tatoeba words

train:
	VOICE_DATA_DIR=$(DATA_DIR) $(VOICE_TRAIN) train

convert:
	$(VOICE_TRAIN) convert --source $(SOURCE) --destination $(DESTINATION) --overwrite

verify:
	$(VOICE_TRAIN) verify --device cpu

clean:
	rm -f $(DATA_DIR)/csv/wili-2018.csv $(DATA_DIR)/csv/tatoeba.csv $(DATA_DIR)/csv/wili-2018-words.csv
