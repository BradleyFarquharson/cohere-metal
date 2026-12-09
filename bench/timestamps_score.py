"""How close the engine's word times are to transformers'.

    timestamps_score.py <reference.jsonl> <results.jsonl>...

The reference is bench/timestamps_ref.py's output; results come from `cohere-metal eval --timestamps`. Words are paired
by text along the two transcripts (difflib), so a clip whose transcripts differ in a word or two still counts its other
words. For each pair the start and end differences are in milliseconds.
"""

import difflib
import json
import sys
from pathlib import Path


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")


def main() -> None:
    ref = {r["id"]: r for r in map(json.loads, Path(sys.argv[1]).read_text().splitlines())}
    for path in map(Path, sys.argv[2:]):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        starts, ends, same_text, ref_words, paired, missing = [], [], 0, 0, 0, 0
        for row in rows:
            r = ref.get(row["id"])
            if r is None:
                continue
            if "words" not in row:
                missing += 1
                continue
            a, b = r["words"], row["words"]
            ref_words += len(a)
            same_text += [w[0] for w in a] == [w[0] for w in b]
            matcher = difflib.SequenceMatcher(a=[w[0] for w in a], b=[w[0] for w in b], autojunk=False)
            for block in matcher.get_matching_blocks():
                for k in range(block.size):
                    wa, wb = a[block.a + k], b[block.b + k]
                    starts.append(abs(wa[1] - wb[1]) * 1000)
                    ends.append(abs(wa[2] - wb[2]) * 1000)
                    paired += 1
        both = starts + ends
        print(f"{path.stem}: {len(rows)} clips, {same_text} with the same words; {paired} of {ref_words} words paired"
              + (f"; {missing} without words" if missing else ""))
        for name, d in (("start", starts), ("end", ends)):
            print(f"  {name:5}  mean {sum(d) / len(d):5.1f} ms   p50 {pct(d, 0.5):5.1f}   p95 {pct(d, 0.95):6.1f}   "
                  f"max {max(d):6.1f}")
        print("  within 10 ms: {:.1%}   within 20 ms: {:.1%}   within 50 ms: {:.1%}   exact: {:.1%}".format(
            *(sum(x <= t + 1e-6 for x in both) / len(both) for t in (10, 20, 50, 0))))


if __name__ == "__main__":
    main()
