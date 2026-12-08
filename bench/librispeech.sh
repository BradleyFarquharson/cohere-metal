#!/bin/zsh
# Runs the Metal engine on LibriSpeech test-clean and scores it.
#
#   bench/librispeech.sh [--pytorch]
#
# Downloads test-clean (346 MB, openslr.org) into bench/data unless $LIBRISPEECH_DIR points at an unpacked copy
# (the folder that holds test-clean/). --pytorch also runs Cohere's own PyTorch implementation for comparison
# (needs tools/requirements.txt). Scoring needs transformers too, for Whisper's English normalizer. Python is
# $PYTHON, else the repo's .venv (see README), else python3.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
root="$here/.."
data="$here/data"
mkdir -p "$data"
py="${PYTHON:-$root/.venv/bin/python}"
[[ -x "$py" ]] || py=python3
libri="${LIBRISPEECH_DIR:-$data/LibriSpeech}"
if [[ ! -d "$libri/test-clean" ]]; then
  curl -fL -o "$data/test-clean.tar.gz" https://www.openslr.org/resources/12/test-clean.tar.gz
  tar -xzf "$data/test-clean.tar.gz" -C "$data"
  libri="$data/LibriSpeech"
fi
"$py" "$here/prep.py" "$libri/test-clean" "$data"
swift build -c release --package-path "$root"
bin="$root/.build/release/cohere-metal"
"$bin" eval --manifest "$data/manifest.jsonl" --out "$data/metal-verbatim.jsonl" --verbatim
"$bin" eval --manifest "$data/manifest.jsonl" --out "$data/metal-clean.jsonl"
runs=("$data/metal-verbatim.jsonl" "$data/metal-clean.jsonl")
if [[ "${1:-}" == "--pytorch" ]]; then
  "$py" "$here/pytorch_run.py" --manifest "$data/manifest.jsonl" --out "$data/pytorch-verbatim.jsonl" --verbatim
  "$py" "$here/pytorch_run.py" --manifest "$data/manifest.jsonl" --out "$data/pytorch-clean.jsonl"
  runs+=("$data/pytorch-verbatim.jsonl" "$data/pytorch-clean.jsonl")
fi
"$py" "$here/score.py" "$data/refs.jsonl" "${runs[@]}"
