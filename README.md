# Speech Error Audit

Which utterances got worse after a speech model update? Compare two sets of transcripts against shared references and inspect word error rate (WER) by language. The tool runs offline with Python 3.10+ and the standard library.

```sh
python audit.py demo.csv
python audit.py demo.csv --normalize > report.json
python -m unittest
```

## Example finding

In the [synthetic multilingual demo](demo.csv), normalized WER falls from 4/21 (19.05%) to 1/21 (4.76%). The Spanish example still regresses: the candidate replaces `hoy` with `mañana`, changing the arrival day. The JSON report flags it:

```json
{"regressions": [{"id": "es01", "extra_errors": 1}]}
```

This excerpt shows how to locate errors. The six examples are fictional and say nothing about any deployed model.

## Input and scoring

Use a UTF-8 CSV with columns `id,language,reference,baseline,candidate`. Each row represents one utterance. IDs must be unique. A blank hypothesis means silence. Empty references are rejected.

By default, whitespace separates words and punctuation counts. `--normalize` applies Unicode NFC, case folding and punctuation splitting, including apostrophes. Accents remain significant. Choose a consistent policy before comparing runs.

The scorer uses Levenshtein alignment. Each substitution, deletion or insertion costs one. Ties prefer substitution, then deletion, then insertion. WER divides total edits by total reference words within each group. Insertions can push WER above 100%.

Regressions are sorted by additional edits. Equal edit counts can hide changes in meaning. Review transcripts separately for those cases. Whitespace tokenization assumes word boundaries are already marked.
