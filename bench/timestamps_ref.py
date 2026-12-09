"""Word timestamps from Cohere's own implementation (transformers): the ground truth for the engine's.

    timestamps_ref.py [--manifest bench/data/manifest.jsonl] [--out bench/data/ts-ref.jsonl] [--dtype fp32|bf16]
                      [--device cpu|mps] [--verbatim]

Picks a fixed mix of about 50 LibriSpeech clips from the manifest (short, medium and long, and the longest), adds three
clips over 35 s made by joining consecutive utterances of one chapter (written to bench/data/ts/, so long audio is split
into chunks exactly as transformers splits it), and writes:

  bench/data/ts-manifest.jsonl   {"id", "wav", "dur"} per clip, for `cohere-metal eval --timestamps`
  <out>                          {"id", "dur", "text", "words": [[word, start, end], ...], "unaligned", "error"} per clip

Each clip goes through the model card's recipe: generate(..., return_alignment_logits=True), decode, then
processor.align_word_timestamps with the audio_chunk_index. Times are in seconds. The default is fp32 on the CPU, the
most exact run of the model; --dtype bf16 --device mps is how most people run it on a Mac.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"


def pick(clips: list[dict]) -> list[dict]:
    """A fixed spread of durations: every 4th of the sorted list in each band, plus the five longest."""
    by_dur = sorted(clips, key=lambda c: (c["dur"], c["id"]))
    bands = [(0, 4, 12), (4, 10, 12), (10, 20, 12), (20, 30, 8)]
    chosen = []
    for lo, hi, n in bands:
        band = [c for c in by_dur if lo <= c["dur"] < hi]
        step = max(1, len(band) // n)
        chosen += band[step // 2 :: step][:n]
    chosen += by_dur[-5:]
    return chosen


def long_clips(clips: list[dict], out_dir: Path, targets=(45.0, 72.0, 105.0)) -> list[dict]:
    """Clips over 35 s: consecutive utterances of one chapter joined end to end, one chapter per target length."""
    chapters: dict[str, list[dict]] = {}
    for c in sorted(clips, key=lambda c: c["id"]):
        chapters.setdefault(c["id"].rsplit("-", 1)[0], []).append(c)
    out_dir.mkdir(parents=True, exist_ok=True)
    made, used = [], set()
    for target in targets:
        for chapter, items in sorted(chapters.items()):
            if chapter in used or sum(c["dur"] for c in items) < target:
                continue
            parts, total = [], 0.0
            for c in items:
                parts.append(c)
                total += c["dur"]
                if total >= target:
                    break
            audio = np.concatenate([read(c["wav"]) for c in parts])
            cid = f"long-{parts[0]['id']}-x{len(parts)}"
            wav = out_dir / f"{cid}.wav"
            sf.write(wav, audio, 16000, subtype="FLOAT")
            made.append({"id": cid, "wav": str(wav), "dur": len(audio) / 16000})
            used.add(chapter)
            break
    return made


def read(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError(f"{path}: expected 16 kHz mono audio")
    return audio


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=here / "data/manifest.jsonl")
    p.add_argument("--out", type=Path, default=here / "data/ts-ref.jsonl")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--verbatim", action="store_true")
    args = p.parse_args()
    mode = "verbatim" if args.verbatim else "clean"
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    data = args.manifest.parent
    ts_manifest = data / "ts-manifest.jsonl"
    if ts_manifest.exists():
        clips = [json.loads(line) for line in ts_manifest.read_text().splitlines() if line.strip()]
    else:
        everything = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
        clips = pick(everything) + long_clips(everything, data / "ts")
        ts_manifest.write_text("".join(json.dumps(c) + "\n" for c in clips))
    print(f"{len(clips)} clips, {sum(c['dur'] for c in clips):.0f} s, longest {max(c['dur'] for c in clips):.1f} s", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=dtype).to(args.device).eval()

    t0 = time.monotonic()
    with args.out.open("w") as out:
        for n, clip in enumerate(clips):
            inputs = processor.apply_transcription_request(read(clip["wav"]), language="en", transcript_mode=mode)
            chunk_index = inputs["audio_chunk_index"]
            inputs = inputs.to(args.device, dtype=dtype)
            with torch.inference_mode():
                generated = model.generate(**inputs, return_alignment_logits=True)
            texts = processor.decode(generated.sequences, skip_special_tokens=True)
            result = processor.align_word_timestamps(
                texts, generated.alignment_logits, inputs["attention_mask"], language="en",
                audio_chunk_index=chunk_index,
            )[0]
            row = {
                "id": clip["id"], "dur": clip["dur"], "chunks": len(chunk_index), "text": result["text"],
                "words": [[w["text"], w["timestamp"][0], w["timestamp"][1]] for w in result["chunks"]],
                "unaligned": result["unaligned_words"], "error": result["alignment_error"],
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if (n + 1) % 10 == 0 or n + 1 == len(clips):
                print(f"{n + 1}/{len(clips)} ({time.monotonic() - t0:.0f} s)", flush=True)
    meta = {"model": MODEL_ID, "dtype": args.dtype, "device": args.device, "mode": mode,
            "transformers": __import__("transformers").__version__, "torch": torch.__version__}
    args.out.with_name(args.out.name + ".meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
