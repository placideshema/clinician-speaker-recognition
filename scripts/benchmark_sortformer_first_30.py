"""Time Sortformer on the first-30-minute intake clip using the NeMo environment.

Run from the project root after downloading the model:
PYTHONPATH="$PWD/scripts/nemo_bootstrap" HF_HOME="$PWD/.model_cache/hf_home" \
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled \
.venv-nemo/bin/python scripts/benchmark_sortformer_first_30.py
"""

import csv
import time
from pathlib import Path

import soundfile as sf
import torch
from nemo.collections.asr.models import SortformerEncLabelModel


ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "intake_first_30m.wav"
WARMUP = ROOT / "data" / "ami_test_30s.wav"
RESULTS = ROOT / "benchmark_results_first_30"
TURNS = RESULTS / "sortformer_turns.csv"
TIMING = RESULTS / "diarization_timing.csv"
MODEL = "nvidia/diar_streaming_sortformer_4spk-v2.1"
MODEL_LABEL = "NeMo streaming Sortformer 4spk v2.1 (CPU, chunk 340)"

if TURNS.exists():
    raise FileExistsError(f"Refusing to overwrite existing results: {TURNS}")

with TIMING.open(newline="") as file:
    reader = csv.DictReader(file)
    fieldnames = reader.fieldnames
expected_fields = [
    "model", "audio_path", "elapsed_seconds", "audio_seconds", "rtf",
    "turn_count", "DER", "DER_status",
]
if fieldnames != expected_fields:
    raise ValueError(f"Unexpected timing CSV columns: {fieldnames}")

model = SortformerEncLabelModel.from_pretrained(MODEL, map_location="cpu")
model.to("cpu")
model.eval()
model.sortformer_modules.chunk_len = 340
model.sortformer_modules.chunk_right_context = 40
model.sortformer_modules.fifo_len = 40
model.sortformer_modules.spkcache_update_period = 300
model.sortformer_modules._check_streaming_parameters()
print(f"Model device: {next(model.parameters()).device}; CPU threads: {torch.get_num_threads()}", flush=True)

model.diarize(audio=[str(WARMUP)], batch_size=1)
started = time.perf_counter()
results = model.diarize(audio=[str(AUDIO)], batch_size=1)
elapsed = time.perf_counter() - started
if len(results) != 1:
    raise ValueError(f"Expected one recording result, got {len(results)}")

duration = sf.info(str(AUDIO)).duration
turns = []
for segment in results[0]:
    start, end, speaker = segment.split()
    start, end = float(start), float(end)
    if not 0 <= start < end <= duration + 0.1:
        raise ValueError(f"Invalid diarization segment: {segment}")
    turns.append({"start": start, "end": end, "speaker": speaker})
if not turns:
    raise ValueError("Sortformer returned no speaker turns")

with TURNS.open("x", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["start", "end", "speaker"])
    writer.writeheader()
    writer.writerows(turns)

record = {
    "model": MODEL_LABEL,
    "audio_path": str(AUDIO),
    "elapsed_seconds": elapsed,
    "audio_seconds": duration,
    "rtf": elapsed / duration,
    "turn_count": len(turns),
    "DER": "",
    "DER_status": "No independent, human-verified speaker-turn reference",
}
with TIMING.open("a", newline="") as file:
    csv.DictWriter(file, fieldnames=expected_fields).writerow(record)
print(f"Elapsed: {elapsed:.2f} seconds; RTF: {elapsed / duration:.4f}; turns: {len(turns)}", flush=True)
