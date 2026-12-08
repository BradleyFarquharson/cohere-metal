"""Cohere's own implementation (transformers, PyTorch on the GPU through MPS), for comparison with the Metal engine.

    pytorch_run.py --manifest m.jsonl --out r.jsonl [--verbatim] [--model CohereLabs/cohere-transcribe-2.0-nano]

Same output as `cohere-metal eval`: {"id", "hyp", "proc_s", "dur"} per clip and r.jsonl.meta.json. Timing is the
wall clock around feature extraction + generate + decode on samples in memory, with MPS synchronised.
"""

import argparse
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def read(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("expected 16 kHz mono audio")
    return audio


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--verbatim", action="store_true")
    p.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    args = p.parse_args()
    mode = "verbatim" if args.verbatim else "clean"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model).to(device).eval()
    load_s = time.monotonic() - t0
    print(f"model loaded in {load_s:.2f} s on {device}", flush=True)

    def transcribe(samples: np.ndarray) -> str:
        inputs = processor.apply_transcription_request(samples, language="en", transcript_mode=mode)
        chunk_index = inputs.get("audio_chunk_index")
        inputs = inputs.to(device, dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs)
        if device == "mps":
            torch.mps.synchronize()
        kwargs = {} if chunk_index is None else {"audio_chunk_index": chunk_index}
        return processor.decode(out, skip_special_tokens=True, **kwargs)[0].strip()

    clips = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    transcribe(read(clips[0]["wav"]))  # warm-up
    failed, audio_s, proc_s = 0, 0.0, 0.0
    with args.out.open("w") as out:
        for n, clip in enumerate(clips, 1):
            try:
                samples = read(clip["wav"])
                t = time.monotonic()
                hyp = transcribe(samples)
                s = time.monotonic() - t
                row = {"id": clip["id"], "hyp": hyp, "proc_s": s, "dur": len(samples) / 16000}
                audio_s += len(samples) / 16000
                proc_s += s
            except Exception as exc:  # noqa: BLE001
                failed += 1
                row = {"id": clip["id"], "error": type(exc).__name__}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 100 == 0 or n == len(clips):
                print(f"{n}/{len(clips)} done", flush=True)

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    meta = {"engine": "transformers", "model": args.model, "mode": mode, "device": device, "dtype": str(model.dtype),
            "transformers": version("transformers"), "torch": version("torch"), "load_s": load_s, "clips": len(clips),
            "failed": failed, "audio_s": audio_s, "proc_s": proc_s, "chip": chip, "macos": platform.mac_ver()[0]}
    args.out.with_name(args.out.name + ".meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"{audio_s:.0f} s of audio in {proc_s:.1f} s: {audio_s / proc_s:.0f}x real time")


if __name__ == "__main__":
    main()
