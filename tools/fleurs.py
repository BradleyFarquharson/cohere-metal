#!/usr/bin/env python3
"""The first clips of FLEURS in the 13 languages besides English, for calibration and testing. Public, CC BY 4.0.

    fleurs.py <out_dir> [--split dev] [--clips 40]

Writes <out_dir>/<split>/<language>.jsonl, one {"id", "wav", "lang", "dur", "ref"} per line, and the clips as FLAC. Each
sentence is taken once, though several people read it. The archives are read only as far as needed: 40 clips of every
language are a download of roughly 500 MB. A language that is already there in full is skipped.
"""
import argparse, io, json, tarfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/"
LANGS = {"ar": "ar_eg", "de": "de_de", "el": "el_gr", "es": "es_419", "fr": "fr_fr", "it": "it_it", "ja": "ja_jp",
         "ko": "ko_kr", "nl": "nl_nl", "pl": "pl_pl", "pt": "pt_br", "vi": "vi_vn", "zh": "cmn_hans_cn"}


def fetch(folder: Path, split: str, lang: str, clips: int) -> str:
    listing = folder / f"{lang}.jsonl"
    if listing.exists() and len(listing.read_text().splitlines()) >= clips:
        return f"{lang}: already here"
    with urllib.request.urlopen(f"{BASE}{LANGS[lang]}/{split}.tsv") as r:
        lines = [line.split("\t") for line in r.read().decode().splitlines()]
    text = {f[1]: (f[0], f[2]) for f in lines}  # file name -> sentence number, sentence as written
    (folder / lang).mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    with urllib.request.urlopen(f"{BASE}{LANGS[lang]}/audio/{split}.tar.gz") as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for member in tar:
            sentence, ref = text.get(Path(member.name).name, (None, None))
            if not member.isfile() or sentence is None or sentence in seen:
                continue
            seen.add(sentence)
            audio, rate = soundfile.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32")
            wav = folder / lang / f"{len(rows):03}.flac"
            soundfile.write(wav, audio, rate, subtype="PCM_16")
            rows.append({"id": f"{lang}-{split}-{len(rows):03}", "wav": str(wav.resolve()), "lang": lang,
                         "dur": round(len(audio) / rate, 3), "ref": ref})
            if len(rows) == clips:
                break
    listing.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return f"{lang}: {len(rows)} clips"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out", type=Path); a.add_argument("--split", default="dev", choices=("train", "dev", "test"))
    a.add_argument("--clips", type=int, default=40)
    a = a.parse_args()
    folder = a.out / a.split
    with ThreadPoolExecutor(4) as ex:
        for line in ex.map(lambda lang: fetch(folder, a.split, lang, a.clips), LANGS):
            print(line, flush=True)


if __name__ == "__main__":
    main()
