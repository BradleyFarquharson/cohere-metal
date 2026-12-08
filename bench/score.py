"""Word error rate and speed for one or more result files.

    score.py <refs.jsonl> <results.jsonl>...

Text on both sides goes through Whisper's English normalizer (transformers' EnglishTextNormalizer, with no
British-to-American spelling map), the normalizer the Open ASR Leaderboard is built on. WER is total edits over
total reference words, across all clips. Speed comes from each clip's proc_s: RTFx is audio seconds
over processing seconds (higher is faster).
Durations come from refs.jsonl (prep.py), so any runner's output can be scored.
"""

import json
import statistics
import sys
from pathlib import Path

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

normalize = EnglishTextNormalizer({})


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main() -> None:
    lines = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    refs = {r["id"]: r["ref"] for r in lines}
    durs = {r["id"]: r["dur"] for r in lines}
    print(f"{'run':34} {'clips':>5} {'WER':>6} {'RTFx':>6} {'p50 ms':>7} {'p95 ms':>7} {'load s':>6}")
    for path in map(Path, sys.argv[2:]):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        meta_path = path.with_name(path.name + ".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        errors = words = 0
        procs, audio = [], 0.0
        failed = 0
        for row in rows:
            if "hyp" not in row:
                failed += 1
                continue
            ref = normalize(refs[row["id"]]).split()
            errors += edits(ref, normalize(row["hyp"]).split())
            words += len(ref)
            procs.append(row["proc_s"])
            audio += durs[row["id"]]
        missing = len(refs) - len(rows)
        procs.sort()
        rtfx = audio / sum(procs) if audio else float("nan")
        print(f"{path.stem:34} {len(rows):>5} {errors / words:>6.2%} {rtfx:>6.0f} {statistics.median(procs) * 1000:>7.1f} "
              f"{procs[int(len(procs) * 0.95)] * 1000:>7.1f} {meta.get('load_s', float('nan')):>6.2f}"
              + (f"  ({failed} failed)" if failed else "") + (f"  ({missing} not run)" if missing else ""))


if __name__ == "__main__":
    main()
