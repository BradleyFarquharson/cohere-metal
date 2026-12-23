"""Scores `cohere-metal livebench` output: how soon each word was in the text box, and how often typed words were
taken back.

    live_score.py <results.jsonl>... [--refs refs.jsonl] [--times results.jsonl]

For each clip the box is rebuilt from its edits, remembering when each character went in. A word's time is when the
last of its letters went in (its punctuation can follow with the next word); its delay is that minus the moment it
ended in the audio, from the whole clip's word timestamps. A fix is an edit that deletes letters: every word that
loses letters counts once, split by whether it had been in the box for more than a second, and by when the fix came:
while the words were coming ("live"), at a pause, when a piece is read again whole ("pause"), or at the end ("end"). With --refs (prep.py's refs.jsonl) it also gives the word error
rate of the live text and of the whole clip read at once, with score.py's normalizer. The small models can't time
words, so give --times a livebench output from standard Nano on the same clips to get their delays.
"""

import difflib
import json
import re
import statistics
import sys
from pathlib import Path


def plain(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def utf16_index(box, units):
    """How many characters of `box` make up its first `units` UTF-16 units."""
    n = 0
    for k, ch in enumerate(box):
        if n >= units:
            return k
        n += len(ch.encode("utf-16-le")) // 2
    return len(box)


def replay(edits):
    """Rebuilds the box, remembering when each character went in. Returns the text, the times, and for every edit that
    removed letters: when, its kind ("live", "pause" or "end") and how long each word that lost letters had been in."""
    box, times, fixes = [], [], []
    for t, offset, delete, insert, kind in edits:
        a = utf16_index(box, offset)
        b = utf16_index(box, offset + delete)
        if any(c.isalnum() for c in box[a:b]):
            # the words that lose letters, whole
            s, e = a, b
            while s > 0 and not box[s - 1].isspace():
                s -= 1
            while e < len(box) and not box[e].isspace():
                e += 1
            ages, k = [], s
            for w in "".join(box[s:e]).split(" "):
                if any(c.isalnum() for c in w):
                    ages.append(t - min(times[k:k + len(w)]))
                k += len(w) + 1
            fixes.append((t, kind, ages))
        box[a:b] = list(insert)
        times[a:b] = [t] * len(insert)
    return "".join(box), times, fixes


def main() -> None:
    args = sys.argv[1:]
    refs = None
    if "--refs" in args:
        i = args.index("--refs")
        refs = {r["id"]: r["ref"] for r in map(json.loads, Path(args[i + 1]).read_text().splitlines())}
        del args[i:i + 2]
        sys.path.insert(0, str(Path(__file__).parent))
        from score import edits as wedits, normalize
    timed = {}
    if "--times" in args:
        i = args.index("--times")
        timed = {r["id"]: r["words"] for r in map(json.loads, Path(args[i + 1]).read_text().splitlines())}
        del args[i:i + 2]
    for path in args:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        delays, words = [], 0
        count = {k: [0, 0] for k in ("live", "pause", "end")}
        errs = {"live": 0, "whole": 0}
        nref = 0
        for r in rows:
            text, times, fixes = replay(r["edits"])
            assert text == r["text"], r["id"]
            finals = text.split()
            words += len(finals)
            for t, kind, ages in fixes:
                count[kind][0] += len(ages)
                count[kind][1] += sum(a > 1 for a in ages)
            # each final word's time: when its last letter went in
            pos, wt = 0, []
            for w in finals:
                i = text.index(w, pos)
                letters = [times[i + k] for k, c in enumerate(w) if c.isalnum()] or [times[i]]
                wt.append(max(letters))
                pos = i + len(w)
            ts = r["words"] or timed.get(r["id"], [])
            sm = difflib.SequenceMatcher(a=[plain(w) for w in finals], b=[plain(w[0]) for w in ts], autojunk=False)
            for op, i1, i2, j1, j2 in sm.get_opcodes():
                if op == "equal":
                    delays += [wt[i1 + d] - ts[j1 + d][2] for d in range(i2 - i1)]
            if refs is not None and r["id"] in refs:
                ref = normalize(refs[r["id"]]).split()
                nref += len(ref)
                errs["live"] += wedits(ref, normalize(text).split())
                errs["whole"] += wedits(ref, normalize(r["whole"]).split())
        delays.sort()
        q = lambda p: delays[min(len(delays) - 1, int(p * len(delays)))]
        print(f"{path}: {len(rows)} clips, {words} words")
        if delays:
            print(f"  in the box after the word ends: median {statistics.median(delays):.2f} s, 90% within {q(.9):.2f} s, "
                  f"95% within {q(.95):.2f} s")
        updates = [ms for r in rows for ms in r.get("update_ms", [])]
        if updates:
            print(f"  time per update: mean {statistics.mean(updates):.1f} ms; to finish: "
                  f"{statistics.mean(r['finish_ms'] for r in rows):.1f} ms")
        print("  typed words changed, per 100 words: " + ", ".join(
            f"{k} {100 * n / words:.2f} (in the box over 1 s: {100 * late / words:.2f})" for k, (n, late) in count.items()))
        if nref:
            print(f"  word error rate: live {100 * errs['live'] / nref:.2f}%, whole clip at once {100 * errs['whole'] / nref:.2f}%")


if __name__ == "__main__":
    main()
