"""Benchmark NeMo Parakeet on the first-30-minute intake clip."""

import json
import tempfile
import time
from pathlib import Path

import pandas as pd
import soundfile as sf
import nemo.collections.asr as nemo_asr


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / "notebooks" / "speech_model_benchmark.ipynb").read_text())
namespace = {}
exec("".join(NOTEBOOK["cells"][2]["source"]), namespace)
exec("".join(NOTEBOOK["cells"][4]["source"]), namespace)

audio_path = ROOT / "data" / "intake_first_30m.wav"
manifest = namespace["manifest"]
reference = manifest.iloc[0].reference_text
snapshot_root = ROOT / ".model_cache" / "hf_home" / "hub" / "models--nvidia--parakeet-tdt-0.6b-v2" / "snapshots"
checkpoints = sorted(snapshot_root.glob("*/*.nemo"))
if not checkpoints:
    raise FileNotFoundError(f"No downloaded Parakeet checkpoint under {snapshot_root}")

model = nemo_asr.models.ASRModel.restore_from(str(checkpoints[-1]), map_location="cpu")
model.eval()

def run(paths):
    outputs = model.transcribe(paths, batch_size=1)
    return [output.text.strip() for output in outputs]

run([str(ROOT / "data" / "ami_test_30s.wav")])  # warm-up, excluded from timing
started = time.perf_counter()
with tempfile.TemporaryDirectory(prefix="parakeet_first30_") as temporary_dir:
    samples, sample_rate = sf.read(str(audio_path), dtype="float32")
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sample_rate} Hz")
    chunk_frames = 15 * 60 * sample_rate
    chunk_paths = []
    for index, offset in enumerate(range(0, len(samples), chunk_frames)):
        chunk_path = Path(temporary_dir) / f"chunk_{index:02d}.wav"
        sf.write(chunk_path, samples[offset:offset + chunk_frames], sample_rate, subtype="PCM_16")
        chunk_paths.append(str(chunk_path))
    hypotheses = run(chunk_paths)
elapsed = time.perf_counter() - started
hypothesis = " ".join(hypotheses)
duration = sf.info(str(audio_path)).duration
errors, reference_words = namespace["word_errors"](reference, hypothesis)
record = {
    "model": "NVIDIA NeMo Parakeet TDT 0.6B v2 (CPU, 15-min chunks)",
    "audio_path": "data/intake_first_30m.wav",
    "reference_text": reference,
    "hypothesis": hypothesis,
    "elapsed_seconds": elapsed,
    "audio_seconds": duration,
    "rtf": elapsed / duration,
    **errors,
    "reference_words": reference_words,
    "WER": sum(errors.values()) / reference_words,
}

output_dir = ROOT / "benchmark_results_first_30"
per_file_path = output_dir / "asr_per_file.csv"
per_file = pd.read_csv(per_file_path)
per_file = per_file[~per_file.model.str.startswith("NVIDIA NeMo Parakeet")]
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
