# Speech Error Audit

Which utterances got worse after a speech model update? Compare two sets of transcripts against shared references and inspect word error rate (WER) by language. The tool runs offline with Python 3.10+ and the standard library.

```sh
python audit.py demo.csv
python audit.py demo.csv --normalize > report.json
python -m unittest
```

## Real speech: LibriSpeech

[Measured results](https://github.com/Mena-213/speech-error-audit/actions/runs/52134272729) on 73 utterances from **one speaker**, with 1,169 normalized reference words:

| Whisper checkpoint | Word errors | WER |
| --- | ---: | ---: |
| tiny.en | 133 | 11.38% |
| base.en | 111 | 9.50% |

The larger checkpoint made 22 fewer errors overall, yet made more errors on 10 utterances. Select **Actions → Tests → Run workflow** to reproduce the comparison and inspect the affected IDs.

Run two English Whisper models on the same [LibriSpeech validation excerpt](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy). Despite the dataset name `dummy`, the clips contain real narrated audiobook speech from [LibriSpeech](https://www.openslr.org/12/) (Panayotov et al., CC BY 4.0).

```sh
python -m pip install -r requirements-real.txt
python librispeech.py
```

Use Python 3.12. The script downloads approximately 230 MB once, checks the audio archive and model weights, and transcribes locally. It uses [tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en) as baseline and [base.en](https://huggingface.co/Systran/faster-whisper-base.en) as candidate. Both use CPU int8 inference with greedy decoding, zero temperature and identical transcript normalization. This small clean-speech sample cannot characterize accents, noisy recordings or other languages.

## Synthetic CSV walkthrough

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
