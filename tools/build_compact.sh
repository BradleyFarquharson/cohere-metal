#!/bin/sh
# Builds the 200 MB model (~/.cache/cohere-metal/nano-compact) from the full one.
#
# Needs: the full model from tools/export.py, the release build (swift build -c release),
# and .venv with tools/requirements.txt. Downloads LibriSpeech dev-clean (337 MB) to
# ~/.cache/librispeech for calibration unless you pass your own manifest:
#
#   tools/build_compact.sh [calibration-manifest.jsonl]
#
# A manifest has one {"wav": "/path/to/audio"} per line. 160 clips spread across it are used.
# Takes about a minute on an M5 Pro after the download.
set -eu
cd "$(dirname "$0")/.."

full="${COHERE_METAL_DIR:-$HOME/.cache/cohere-metal/nano}"
out="${COHERE_METAL_COMPACT:-$HOME/.cache/cohere-metal/nano-compact}"
work="${TMPDIR:-/tmp}/cohere-metal-calibration"
unset COHERE_METAL_COMPACT  # calibrate would read it, and look for a finished model there

[ -f "$full/weights.bin" ] || { echo "No full model in $full. Run tools/export.py first."; exit 1; }
[ -x .build/release/cohere-metal ] || { echo "Build first: swift build -c release"; exit 1; }
[ -x .venv/bin/python ] || { echo "Set up Python first: python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt"; exit 1; }

manifest="${1:-}"
if [ -z "$manifest" ]; then
    audio="$HOME/.cache/librispeech/LibriSpeech/dev-clean"
    if [ ! -d "$audio" ]; then
        echo "Downloading LibriSpeech dev-clean (337 MB) for calibration..."
        mkdir -p "$HOME/.cache/librispeech"
        curl -fL --progress-bar https://www.openslr.org/resources/12/dev-clean.tar.gz | tar -xz -C "$HOME/.cache/librispeech"
    fi
    manifest="$work/dev-clean.jsonl"
    mkdir -p "$work"
    find "$audio" -name '*.flac' | sort | .venv/bin/python -c '
import json, sys
for line in sys.stdin: print(json.dumps({"wav": line.strip()}))' > "$manifest"
fi

echo "Calibrating on $manifest..."
.build/release/cohere-metal calibrate --manifest "$manifest" --out "$work/hessians" --limit 160
echo "Writing the 200 MB model to $out..."
COHERE_METAL_DIR="$full" .venv/bin/python tools/export_compact.py "$work/hessians" q3bp "$out" --dec q4 --emb q4
echo "Done. Try: .build/release/cohere-metal transcribe --compact \"$out\" recording.m4a"
