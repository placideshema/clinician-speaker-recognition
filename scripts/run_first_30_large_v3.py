"""Run the long large-v3 pass and update first-30-minute benchmark tables."""

import json
import time
from pathlib import Path

import pandas as pd
import soundfile as sf
from faster_whisper import WhisperModel


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / ".model_cache" / "models--Systran--faster-whisper-large-v3" / "snapshots"
CHECKPOINTS = sorted(p for p in MODEL_ROOT.iterdir() if p.is_dir())
if not CHECKPOINTS:
    raise FileNotFoundError(f"No large-v3 checkpoint under {MODEL_ROOT}")

notebook = json.loads((ROOT / "notebooks" / "speech_model_benchmark.ipynb").read_text())
namespace = {}
for index in (2, 4):
    exec("".join(notebook["cells"][index]["source"]), namespace)
manifest = namespace["manifest"]
audio_path = manifest.iloc[0].audio_path
reference = manifest.iloc[0].reference_text

model = WhisperModel(str(CHECKPOINTS[-1]), device="cpu", compute_type="int8")


def transcribe(path):
    samples, sample_rate = sf.read(str(path), dtype="float32")
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz")
    segments, _ = model.transcribe(samples, language="en", vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments)


transcribe(ROOT / "data" / "ami_test_30s.wav")  # warm-up, excluded from timing
started = time.perf_counter()
hypothesis = transcribe(audio_path)
elapsed = time.perf_counter() - started
duration = sf.info(audio_path).duration
errors, reference_words = namespace["word_errors"](reference, hypothesis)
record = {
    "model": "Whisper large-v3 (faster-whisper)",
    "audio_path": audio_path,
    "reference_text": reference,
    "hypothesis": hypothesis,
    "elapsed_seconds": elapsed,
    "audio_seconds": duration,
    "rtf": elapsed / duration,
    **errors,
    "reference_words": reference_words,
}

output_dir = ROOT / "benchmark_results_first_30"
per_file_path = output_dir / "asr_per_file.csv"
per_file = pd.read_csv(per_file_path)
per_file = per_file[~per_file.model.str.startswith("Whisper large-v3")]
per_file = pd.concat([per_file, pd.DataFrame([record])], ignore_index=True)
per_file.to_csv(per_file_path, index=False)

summary = []
for row in per_file.to_dict("records"):
    substitutions = int(row["substitutions"])
    deletions = int(row["deletions"])
    insertions = int(row["insertions"])
    words = int(row["reference_words"])
    summary.append({
        "model": row["model"], "files": 1,
        "total_elapsed_seconds": row["elapsed_seconds"],
        "median_elapsed_seconds": row["elapsed_seconds"],
        "median_rtf": row["rtf"],
        "substitutions": substitutions, "deletions": deletions,
        "insertions": insertions, "reference_words": words,
        "WER": (substitutions + deletions + insertions) / words,
    })
pd.DataFrame(summary).to_csv(output_dir / "asr_summary.csv", index=False)
print(json.dumps(summary[-1]), flush=True)
