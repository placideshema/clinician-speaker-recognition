"""Compare local Whisper models using previously computed Sortformer turns.

Run from the project root using an environment with the project's dependencies:
PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 \
  /Users/osina/.venvs/clinician-speaker-recognition/bin/python \
  scripts/benchmark_whisper_sortformer.py base
Repeat with large-v3. Speaker-attributed WER is exploratory: the reference
speaker labels are not independently verified, and UNKNOWN is its own stream.
"""

import argparse
import csv
import itertools
import json
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import soundfile as sf
from faster_whisper import WhisperModel

from src.diarization import align_words


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark_results_first_30"
AUDIO = ROOT / "data" / "intake_first_30m.wav"
WARMUP = ROOT / "data" / "ami_test_30s.wav"
REFERENCE = ROOT / "data" / "intake_first_30.txt"
TURN_FILE = RESULTS / "sortformer_turns.csv"
SPEAKER_LABEL = re.compile(r"\b(SPEAKER_\d+|UNKNOWN):\s*")
TIMECODE = re.compile(r"^\s*\d+(?:\.\d+)?s\s*→\s*\d+(?:\.\d+)?s\s*", re.MULTILINE)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^\w\s']", " ", text).split()


def edit_distance(reference, hypothesis):
    if len(hypothesis) > len(reference):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ref_word != hyp_word)))
        previous = current
    return previous[-1]


def reference_streams():
    text = REFERENCE.read_text(encoding="utf-8").split("Transcript:", 1)[-1]
    parts = SPEAKER_LABEL.split(TIMECODE.sub("", text))
    if parts[0].strip() or len(parts) < 3:
        raise ValueError("Reference contains text outside speaker labels")
    streams = defaultdict(list)
    for speaker, text in zip(parts[1::2], parts[2::2], strict=True):
        streams[speaker].extend(normalize(text))
    return streams


def speaker_attributed_error(reference, hypothesis):
    refs = list(reference.values())
    hyps = list(hypothesis.values())
    size = max(len(refs), len(hyps))
    refs.extend([[] for _ in range(size - len(refs))])
    hyps.extend([[] for _ in range(size - len(hyps))])
    costs = [[edit_distance(ref, hyp) for hyp in hyps] for ref in refs]
    errors = min(sum(costs[i][j] for i, j in enumerate(order))
                 for order in itertools.permutations(range(size)))
    return errors / sum(map(len, refs))


def load_audio(path):
    audio, rate = sf.read(path, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError(f"Expected mono 16 kHz audio: {path}")
    return audio


def checkpoint(name):
    directory = f"models--Systran--faster-whisper-{name}"
    for root in (ROOT / ".model_cache", Path.home() / ".cache" / "huggingface" / "hub"):
        snapshots = root / directory / "snapshots"
        if snapshots.is_dir():
            available = sorted(path for path in snapshots.iterdir() if path.is_dir())
            if available:
                return available[-1]
    raise FileNotFoundError(f"No cached checkpoint for {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("base", "large-v3"))
    args = parser.parse_args()
    output = RESULTS / f"whisper_{args.model}_sortformer.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    with TURN_FILE.open(newline="") as file:
        turns = [(float(row["start"]), float(row["end"]), row["speaker"])
                 for row in csv.DictReader(file)]
    reference = reference_streams()
    with (RESULTS / "asr_per_file.csv").open(newline="") as file:
        expected = normalize(next(csv.DictReader(file))["reference_text"])
    raw_reference = REFERENCE.read_text(encoding="utf-8").split("Transcript:", 1)[-1]
    reference_words = normalize(SPEAKER_LABEL.sub("", TIMECODE.sub("", raw_reference)))
    if reference_words != expected:
        raise ValueError("Parsed reference differs from existing WER reference")

    model = WhisperModel(str(checkpoint(args.model)), device="cpu", compute_type="int8")

    def transcribe(path):
        segments, _ = model.transcribe(load_audio(path), language="en",
                                       vad_filter=True, word_timestamps=True)
        return list(segments)

    transcribe(WARMUP)
    print(f"Running {args.model} with word timestamps on CPU...", flush=True)
    started = time.perf_counter()
    segments = transcribe(AUDIO)
    elapsed = time.perf_counter() - started
    hypothesis = normalize(" ".join(segment.text.strip() for segment in segments))
    aligned = align_words(segments, turns)
    if not aligned:
        raise ValueError("No timestamped words were returned")
    speaker_streams = defaultdict(list)
    for row in aligned:
        speaker_streams[row["speaker"]].extend(normalize(row["text"]))
    duration = sf.info(AUDIO).duration
    result = {
        "model": args.model,
        "diarization": "nvidia/diar_streaming_sortformer_4spk-v2.1",
        "elapsed_seconds": elapsed,
        "audio_seconds": duration,
        "rtf": elapsed / duration,
        "reference_words": len(expected),
        "wer": edit_distance(expected, hypothesis) / len(expected),
        "exploratory_speaker_attributed_wer": speaker_attributed_error(reference, speaker_streams),
        "reference_speaker_labels_independently_verified": False,
        "unknown_words": len(speaker_streams.get("UNKNOWN", [])),
        "speaker_word_counts": {speaker: len(words) for speaker, words in speaker_streams.items()},
        "turns": aligned,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"Saved {output}; WER={result['wer']:.4f}; "
          f"exploratory speaker-attributed WER={result['exploratory_speaker_attributed_wer']:.4f}; "
          f"elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
