#!/bin/sh
# Builds the 132 MB model (~/.cache/cohere-metal/nano-tiny) from the full one and the 200 MB one.
#
#   tools/build_tiny.sh [megabytes of third bits, default 12]
#
# Every weight gets 2 bits, and the matrices that gain most from it a third. "0" gives none of them one (120 MB) and
# "all" gives it to every matrix (175 MB). Set COHERE_METAL_TINY to write somewhere else.
#
# Needs: the full model (tools/export.py), the 200 MB model (tools/build_compact.sh), the release build
# (swift build -c release), .venv with tools/requirements.txt, and Xcode's command line tools (it compiles a little C).
# Calibrates on 800 clips in 14 languages. Downloads LibriSpeech dev-clean and dev-other (650 MB, English) to
# ~/.cache/librispeech and the start of FLEURS dev (13 other languages) to ~/.cache/fleurs if they aren't there.
# Takes 4 to 7 minutes on an M5 Pro after the downloads; another size after that takes about one.
set -eu
cd "$(dirname "$0")/.."

full="${COHERE_METAL_DIR:-$HOME/.cache/cohere-metal/nano}"
base="${COHERE_METAL_COMPACT:-$HOME/.cache/cohere-metal/nano-compact}"
out="${COHERE_METAL_TINY:-$HOME/.cache/cohere-metal/nano-tiny}"
work="${TMPDIR:-/tmp}/cohere-metal-tiny"
py="${PYTHON:-$PWD/.venv/bin/python}"
bin=.build/release/cohere-metal
extra="${1:-12}"
libri="$HOME/.cache/librispeech/LibriSpeech"
fleurs="$HOME/.cache/fleurs"
unset COHERE_METAL_COMPACT  # eval would read it, and run that model instead of the full one
export COHERE_METAL_DIR="$full" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

[ -f "$full/weights.bin" ] || { echo "No full model in $full. Run tools/export.py first."; exit 1; }
[ -f "$base/weights.compact.bin" ] || { echo "No 200 MB model in $base. Run tools/build_compact.sh first."; exit 1; }
[ -x "$bin" ] || { echo "Build first: swift build -c release"; exit 1; }
[ -x "$py" ] || { echo "Set up Python first: python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt"; exit 1; }
for part in dev-clean dev-other; do
    [ -d "$libri/$part" ] && continue
    echo "Downloading LibriSpeech $part..."
    mkdir -p "$HOME/.cache/librispeech"
    curl -fL --progress-bar "https://www.openslr.org/resources/12/$part.tar.gz" | tar -xz -C "$HOME/.cache/librispeech"
done
tokenizer="$("$py" -c 'from huggingface_hub import hf_hub_download as d; print(d("CohereLabs/cohere-transcribe-2.0-nano", "tokenizer.json"))')"

mkdir -p "$work"
if [ ! -f "$work/coded-14" ]; then
    echo "1/4 How each matrix's input looks on 800 clips of real speech"
    "$py" tools/fleurs.py "$fleurs" --clips 40
    "$py" - "$libri" "$fleurs" > "$work/clips.jsonl" <<'PY'
import json, random, sys
from pathlib import Path
clip = lambda wav, lang: print(json.dumps({"id": str(wav), "wav": str(wav), "lang": lang}))
for part, n in (("dev-clean", 112), ("dev-other", 168)):  # English is a third of the clips
    for p in random.Random(7).sample(sorted(Path(sys.argv[1], part).rglob("*.flac")), n):
        clip(p, "en")
for f in sorted(Path(sys.argv[2], "dev").glob("*.jsonl")):
    for line in f.read_text().splitlines()[:40]:
        clip(json.loads(line)["wav"], f.stem)
PY
    $bin calibrate --manifest "$work/clips.jsonl" --out "$work/hessians" --limit 800
    $bin eval --manifest "$work/clips.jsonl" --out "$work/text.jsonl"
    "$py" -c 'import json, sys
for r in map(json.loads, open(sys.argv[1])): print(json.dumps({"wav": r["id"], "lang": r["lang"], "dur": r.get("dur", 0), "hyp": r.get("hyp")}))' \
        "$work/text.jsonl" > "$work/speech.jsonl"
    "$py" tools/trellis_decoder_stats.py "$work/hessians" --train "$work/speech.jsonl" --tokenizer "$tokenizer"
    for bits in 2 3; do
        echo "$bits/4 Coding every matrix at $bits bits"
        "$py" tools/trellis.py "$work/hessians" "$work/bits$bits" --bits $bits
        "$py" tools/trellis.py "$work/hessians" "$work/bits$bits" --bits $bits --decoder
    done
    touch "$work/coded-14"
fi
echo "4/4 Writing the model to $out"
case "$extra" in
    0) pick="$work/bits2" ;;
    all) pick="$work/bits3" ;;
    *) "$py" tools/trellis_mix.py "$work/bits2" "$work/bits3" --train "$work/speech.jsonl" --tokenizer "$tokenizer" --mb "$extra" --clips 480 --out "$work/mix"
       pick="$work/mix$extra" ;;
esac
"$py" tools/export_trellis.py "$base" "$out" --codes "$pick"
echo "Done. Try: $bin transcribe --compact \"$out\" recording.m4a"
echo "$work can be deleted; keep it to build another size quickly."
