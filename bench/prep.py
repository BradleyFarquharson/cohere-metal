"""Builds a manifest and references from LibriSpeech's folder layout.

    prep.py <LibriSpeech/test-clean> <out dir>

Writes <out>/manifest.jsonl ({"id", "wav", "dur"} per clip; the files stay FLAC) and <out>/refs.jsonl
({"id", "ref", "dur"}). The duration comes from each FLAC file's STREAMINFO header.
"""

import json
import sys
from pathlib import Path


def flac_seconds(path: str) -> float:
    with open(path, "rb") as fh:
        head = fh.read(42)
    if head[:4] != b"fLaC":
        raise ValueError(f"{path} is not FLAC")
    info = int.from_bytes(head[18:26], "big")  # STREAMINFO bytes 10-17: rate 20 bits, channels 3, depth 5, samples 36
    rate, samples = info >> 44, info & ((1 << 36) - 1)
    return samples / rate


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for trans in sorted(root.glob("*/*/*.trans.txt")):
        for line in trans.read_text().splitlines():
            cid, _, text = line.partition(" ")
            clips.append((cid, str(trans.parent / f"{cid}.flac"), text))
    with (out / "manifest.jsonl").open("w") as m, (out / "refs.jsonl").open("w") as r:
        for cid, wav, text in clips:
            dur = round(flac_seconds(wav), 4)
            m.write(json.dumps({"id": cid, "wav": wav, "dur": dur}) + "\n")
            r.write(json.dumps({"id": cid, "ref": text, "dur": dur}) + "\n")
    print(f"{len(clips)} clips")


if __name__ == "__main__":
    main()
