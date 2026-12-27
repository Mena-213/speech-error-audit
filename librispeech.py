"""Decode the same real speech clips with two Whisper checkpoints."""

import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq
from faster_whisper import WhisperModel

from audit import audit

DATA = "https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet"
CHECKSUMS = {
    "clips.parquet": "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603",
    "0d3d19a32d3338f10357c0889762bd8d64bbdeba": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
    "3d3d5dee26484f91867d81cb899cfcf72b96be6c": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
}
MODELS = [
    ("baseline", "tiny.en", "0d3d19a32d3338f10357c0889762bd8d64bbdeba"),
    ("candidate", "base.en", "3d3d5dee26484f91867d81cb899cfcf72b96be6c"),
]


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        tmp.replace(path)
    key = path.parent.name if path.name == "model.bin" else path.name
    if key in CHECKSUMS:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUMS[key]:
                raise ValueError(f"Checksum mismatch: {path}. Remove the corrupt cache file and retry.")
    return path


def main():
    clips = pq.read_table(fetch(DATA, Path(".cache/clips.parquet"))).to_pylist()
    rows = [dict(id=str(c["id"]), language="en", reference=c["text"]) for c in clips]
    for field, name, revision in MODELS:
        folder = Path(".cache") / revision
        for file in ["config.json", "tokenizer.json", "vocabulary.txt", "model.bin"]:
            fetch(f"https://huggingface.co/Systran/faster-whisper-{name}/resolve/{revision}/{file}", folder / file)
        model = WhisperModel(str(folder), device="cpu", compute_type="int8", cpu_threads=4)
        for row, clip in zip(rows, clips):
            segments, _ = model.transcribe(io.BytesIO(clip["audio"]["bytes"]), language="en",
                                           beam_size=1, temperature=0.0)
            row[field] = " ".join(s.text.strip() for s in segments)
    report = audit(rows, normalize=True)
    report["utterances"] = len(rows)
    report["speakers"] = len({c["speaker_id"] for c in clips})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
