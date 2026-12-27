"""Compare paired ASR transcripts by language and find regressions."""

import argparse
import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


def words(text, normalize):
    if normalize:
        text = unicodedata.normalize("NFC", text).casefold()
        text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return text.split()


def align(ref, hyp):
    # Each cell tracks total cost, substitutions, deletions, insertions.
    previous = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, expected in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, actual in enumerate(hyp, 1):
            if expected == actual:
                current.append(previous[j - 1])
                continue
            sub, delete, insert = previous[j - 1], previous[j], current[-1]
            choices = [
                (sub[0]+1, sub[1]+1, sub[2], sub[3]),
                (delete[0]+1, delete[1], delete[2]+1, delete[3]),
                (insert[0]+1, insert[1], insert[2], insert[3]+1),
            ]
            current.append(min(choices, key=lambda cell: cell[0]))
        previous = current
    return dict(zip(("errors", "sub", "del", "ins"), previous[-1]))


def audit(rows, normalize=False):
    groups = defaultdict(lambda: {"baseline": Counter(), "candidate": Counter()})
    regressions = []
    seen = set()
    for line, row in enumerate(rows, 2):
        if None in row or any(row.get(k) is None for k in ("id", "language", "reference", "baseline", "candidate")):
            raise ValueError(f"Row {line}: check CSV columns")
        uid, language = row["id"].strip(), row["language"].strip()
        ref = words(row["reference"], normalize)
        if not uid or uid in seen or not language or not ref:
            raise ValueError(f"Row {line}: need unique ID, language and nonempty reference")
        seen.add(uid)
        errors = {}
        for model in ("baseline", "candidate"):
            counts = align(ref, words(row[model], normalize))
            errors[model] = counts["errors"]
            for group in (None, language):
                groups[group][model].update(counts, words=len(ref))
        delta = errors["candidate"] - errors["baseline"]
        if delta > 0:
            regressions.append({"id": uid, "extra_errors": delta})
    if not seen:
        raise ValueError("No utterances")
    for group in groups.values():
        for counts in group.values():
            counts["wer"] = counts["errors"] / counts["words"]
    regressions.sort(key=lambda item: -item["extra_errors"])
    overall = groups.pop(None)
    return {"normalized": normalize, "overall": overall, "languages": groups, "regressions": regressions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            report = audit(csv.DictReader(stream, strict=True), args.normalize)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
