"""Benchmark local Parakeet with Sortformer turns and the existing WER scorer.

From the project root, run inference in the NeMo environment:
PYTHONPATH="$PWD/scripts/nemo_bootstrap" HF_HOME="$PWD/.model_cache/hf_home" \
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled \
.venv-nemo/bin/python scripts/benchmark_parakeet_sortformer.py transcribe

Then score in the project's Whisper environment:
PYTHONPATH="$PWD" /Users/osina/.venvs/clinician-speaker-recognition/bin/python \
scripts/benchmark_parakeet_sortformer.py score
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark_results_first_30"
AUDIO = ROOT / "data" / "intake_first_30m.wav"
WARMUP = ROOT / "data" / "ami_test_30s.wav"
RAW = RESULTS / "parakeet_timestamped.json"
OUTPUT = RESULTS / "parakeet_sortformer.json"
RATE = 16000
CHUNK_SECONDS = 30
CONTEXT_SECONDS = 1


def load_audio(path):
    samples, rate = sf.read(path, dtype="float32")
    if rate != RATE or samples.ndim != 1:
        raise ValueError(f"Expected mono 16 kHz audio: {path}")
    return samples


def transcribe():
    import nemo.collections.asr as nemo_asr
    import torch

    if RAW.exists() or OUTPUT.exists():
        raise FileExistsError("Refusing to overwrite existing Parakeet results")
    cache = ROOT / ".model_cache" / "hf_home" / "hub"
    snapshots = cache / "models--nvidia--parakeet-tdt-0.6b-v2" / "snapshots"
    checkpoints = sorted(snapshots.glob("*/*.nemo"))
    if not checkpoints:
        raise FileNotFoundError(f"No cached checkpoint under {snapshots}")

    model = nemo_asr.models.ASRModel.restore_from(str(checkpoints[-1]), map_location="cpu")
    model.to("cpu").eval()
    model.transcribe([load_audio(WARMUP)], batch_size=1, timestamps=True, verbose=False)
    print(f"Running Parakeet on CPU with {torch.get_num_threads()} threads...", flush=True)

    started = time.perf_counter()
    samples = load_audio(AUDIO)
    step = CHUNK_SECONDS * RATE
    context = CONTEXT_SECONDS * RATE
    ranges = [(max(0, offset - context), min(len(samples), offset + step + context))
              for offset in range(0, len(samples), step)]
    chunks = [samples[start:end] for start, end in ranges]
    outputs = model.transcribe(chunks, batch_size=1, timestamps=True, verbose=False)
    if len(outputs) != len(ranges):
        raise ValueError(f"Expected {len(ranges)} chunk results, got {len(outputs)}")

    words = []
    for index, (output, (start_frame, end_frame)) in enumerate(zip(outputs, ranges, strict=True)):
        stamps = output.timestamp["word"]
        if not stamps and output.text.strip():
            raise ValueError(f"Chunk {index} has text but no word timestamps")
        for stamp in stamps:
            local_start, local_end = float(stamp["start"]), float(stamp["end"])
            if not 0 <= local_start <= local_end <= (end_frame - start_frame) / RATE + 0.1:
                raise ValueError(f"Invalid timestamps in chunk {index}: {local_start}, {local_end}")
            start = start_frame / RATE + local_start
            end = start_frame / RATE + local_end
            midpoint = (start + end) / 2
            if index * CHUNK_SECONDS <= midpoint < min((index + 1) * CHUNK_SECONDS, len(samples) / RATE):
                words.append({"start": start, "end": end, "word": stamp["word"]})
    elapsed = time.perf_counter() - started
    if not words:
        raise ValueError("Parakeet returned no timestamped words")
    result = {
        "model": "nvidia/parakeet-tdt-0.6b-v2",
        "device": "cpu",
        "chunk_seconds": CHUNK_SECONDS,
        "context_seconds": CONTEXT_SECONDS,
        "elapsed_seconds": elapsed,
        "audio_seconds": len(samples) / RATE,
        "words": words,
    }
    with RAW.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False)
    print(f"Saved {len(words)} timestamped words in {elapsed:.1f} seconds.", flush=True)


def score():
    from benchmark_whisper_sortformer import (
        REFERENCE, SPEAKER_LABEL, TIMECODE, edit_distance, normalize,
        reference_streams, speaker_attributed_error,
    )
    from src.diarization import align_words

    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    with RAW.open(encoding="utf-8") as file:
        result = json.load(file)
    with (RESULTS / "sortformer_turns.csv").open(newline="") as file:
        turns = [(float(row["start"]), float(row["end"]), row["speaker"])
                 for row in csv.DictReader(file)]
    with (RESULTS / "asr_per_file.csv").open(newline="") as file:
        expected = normalize(next(csv.DictReader(file))["reference_text"])
    raw_reference = REFERENCE.read_text(encoding="utf-8").split("Transcript:", 1)[-1]
    if normalize(SPEAKER_LABEL.sub("", TIMECODE.sub("", raw_reference))) != expected:
        raise ValueError("Parsed reference differs from existing WER reference")

    words = result.pop("words")
    hypothesis = normalize(" ".join(word["word"] for word in words))
    segments = [SimpleNamespace(words=[
        SimpleNamespace(start=word["start"], end=word["end"], word=" " + word["word"])
        for word in words
    ])]
    aligned = align_words(segments, turns)
    streams = defaultdict(list)
    for row in aligned:
        streams[row["speaker"]].extend(normalize(row["text"]))
    if normalize(" ".join(row["text"] for row in aligned)) != hypothesis:
        raise ValueError("Speaker alignment lost or changed transcript words")
    result.update({
        "diarization": "nvidia/diar_streaming_sortformer_4spk-v2.1",
        "rtf": result["elapsed_seconds"] / result["audio_seconds"],
        "reference_words": len(expected),
        "wer": edit_distance(expected, hypothesis) / len(expected),
        "exploratory_speaker_attributed_wer": speaker_attributed_error(reference_streams(), streams),
        "reference_speaker_labels_independently_verified": False,
        "unknown_words": len(streams.get("UNKNOWN", [])),
        "speaker_word_counts": {speaker: len(words) for speaker, words in streams.items()},
        "turns": aligned,
    })
    with OUTPUT.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(f"Saved {OUTPUT}; WER={result['wer']:.4f}; "
          f"exploratory speaker-attributed WER={result['exploratory_speaker_attributed_wer']:.4f}; "
          f"elapsed={result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("transcribe", "score"))
    args = parser.parse_args()
    if args.step == "transcribe":
        transcribe()
    else:
        score()
