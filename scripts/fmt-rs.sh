#!/bin/sh
# lint-staged appends staged filenames as args; cargo fmt formats per-package
# edition, which a hardcoded `rustfmt --edition` flag can't express (the
# workspace mixes edition 2021 and 2024 crates).
cargo fmt --all
