"""Local NeMo diarization, transcription, and speaker embeddings."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from src.model_ids import PARAKEET_MODEL, SORTFORMER_MODEL, TITANET_MODEL
from src.speaker_alignment import align_words
from src.speaker_embedding import normalize_embedding
from src.speaker_identification import load_profile, match_speakers

SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def sortformer_model():
    from nemo.collections.asr.models import SortformerEncLabelModel

    model = SortformerEncLabelModel.from_pretrained(SORTFORMER_MODEL, map_location="cpu")
    model.to("cpu").eval()
    model.sortformer_modules.chunk_len = 340
    model.sortformer_modules.chunk_right_context = 40
    model.sortformer_modules.fifo_len = 40
    model.sortformer_modules.spkcache_update_period = 300
    model.sortformer_modules._check_streaming_parameters()
    return model


@lru_cache(maxsize=1)
def parakeet_model():
    from nemo.collections.asr.models import ASRModel

    model = ASRModel.from_pretrained(PARAKEET_MODEL, map_location="cpu")
    model.to("cpu").eval()
    return model


@lru_cache(maxsize=1)
def titanet_model():
    from nemo.collections.asr.models import EncDecSpeakerLabelModel

    model = EncDecSpeakerLabelModel.from_pretrained(TITANET_MODEL, map_location="cpu")
    model.to("cpu").eval()
    return model


def decode_audio(path: Path, destination: Path) -> np.ndarray:
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path),
             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
             str(destination)],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("FFmpeg is required to decode audio uploads.") from error
    except subprocess.CalledProcessError as error:
        raise ValueError(f"Could not decode audio: {error.stderr.decode(errors='replace').strip()}") from error
    audio, rate = sf.read(destination, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1 or audio.size == 0:
        raise ValueError("Expected non-empty mono audio sampled at 16 kHz.")
    return audio


def diarize(audio: np.ndarray) -> list[tuple[float, float, str]]:
    results = sortformer_model().diarize(audio=[audio], sample_rate=SAMPLE_RATE, batch_size=1)
    if len(results) != 1:
        raise ValueError(f"Expected one diarization result, got {len(results)}.")
    duration = len(audio) / SAMPLE_RATE
    turns = []
    for segment in results[0]:
        start, end, speaker = segment.split()
        start, end = float(start), float(end)
        if not 0 <= start < end <= duration + 0.1:
            raise ValueError("Sortformer returned an invalid speaker interval.")
        turns.append((start, min(end, duration), speaker))
    if not turns:
        raise ValueError("No speech was detected in the recording.")
    return turns


def clean_speaker_intervals(turns: list[tuple[float, float, str]]) -> dict[str, list[tuple[float, float]]]:
    boundaries = sorted({time for start, end, _ in turns for time in (start, end)})
    intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for start, end in zip(boundaries, boundaries[1:]):
        active = {speaker for turn_start, turn_end, speaker in turns
                  if turn_start < end and turn_end > start}
        if len(active) != 1:
            continue
        speaker = next(iter(active))
        existing = intervals[speaker]
        if existing and existing[-1][1] == start:
            existing[-1] = (existing[-1][0], end)
        else:
            existing.append((start, end))
    return dict(intervals)


def speaker_embeddings(
    audio: np.ndarray, turns: list[tuple[float, float, str]]
) -> dict[str, np.ndarray]:
    import torch

    intervals = clean_speaker_intervals(turns)
    model = titanet_model()
    embeddings = {}
    for speaker, spans in intervals.items():
        crops = []
        for start, end in spans:
            while end - start >= 0.5:
                stop = min(start + 5.0, end)
                crops.append((start, stop))
                start = stop
        crops.sort(key=lambda span: span[1] - span[0], reverse=True)
        vectors = []
        for start, end in crops[:12]:
            samples = audio[int(start * SAMPLE_RATE):min(len(audio), int(end * SAMPLE_RATE))]
            if len(samples) < SAMPLE_RATE // 2:
                continue
            signal = torch.from_numpy(np.ascontiguousarray(samples)).unsqueeze(0)
            lengths = torch.tensor([signal.shape[1]], dtype=torch.long)
            with torch.inference_mode():
                _, embedding = model(input_signal=signal, input_signal_length=lengths)
            vectors.append(normalize_embedding(embedding.squeeze(0).cpu().numpy()))
        if vectors:
            embeddings[speaker] = normalize_embedding(np.mean(vectors, axis=0))
    return embeddings


def analyze_conversation(
    audio_path: str | Path,
    profile_path: str | Path | None = None,
    threshold: float = 0.75,
    transcribe_audio: bool = True,
) -> dict:
    """Decode, diarize, and transcribe; add TitaNet matching only when requested."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    timings = {}

    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="clinician-analysis-") as directory:
        decoded_path = Path(directory) / "decoded.wav"
        audio = decode_audio(audio_path, decoded_path)
        timings["decode"] = time.perf_counter() - started

        started = time.perf_counter()
        turns = diarize(audio)
        timings["diarization"] = time.perf_counter() - started

        started = time.perf_counter()
        transcript = transcribe(audio, turns) if transcribe_audio else []
        timings["transcription"] = time.perf_counter() - started

        embeddings = {}
        matches = []
        if profile_path is not None:
            started = time.perf_counter()
            profile = load_profile(Path(profile_path), expected_model_id=TITANET_MODEL)
            embeddings = speaker_embeddings(audio, turns)
            matches = match_speakers(embeddings, profile, threshold)
            timings["identification"] = time.perf_counter() - started

    return {
        "turns": turns,
        "transcript": transcript,
        "embeddings": embeddings,
        "matches": matches,
        "timings": timings,
        "duration": len(audio) / SAMPLE_RATE,
    }


def transcribe(audio: np.ndarray, turns: list[tuple[float, float, str]]) -> list[dict]:
    step = 30 * SAMPLE_RATE
    context = SAMPLE_RATE
    ranges = [(max(0, offset - context), min(len(audio), offset + step + context))
              for offset in range(0, len(audio), step)]
    chunks = [audio[start:end] for start, end in ranges]
    outputs = parakeet_model().transcribe(chunks, batch_size=1, timestamps=True, verbose=False)
    if len(outputs) != len(ranges):
        raise ValueError("Parakeet returned an unexpected number of chunks.")
    words = []
    for index, (output, (start_frame, end_frame)) in enumerate(zip(outputs, ranges, strict=True)):
        stamps = output.timestamp["word"]
        if not stamps and output.text.strip():
            raise ValueError(f"Parakeet returned text without timestamps in chunk {index}.")
        for stamp in stamps:
            local_start, local_end = float(stamp["start"]), float(stamp["end"])
            if not 0 <= local_start <= local_end <= (end_frame - start_frame) / SAMPLE_RATE + 0.1:
                raise ValueError(f"Parakeet returned invalid timestamps in chunk {index}.")
            start = start_frame / SAMPLE_RATE + local_start
            end = start_frame / SAMPLE_RATE + local_end
            midpoint = (start + end) / 2
            if index * 30 <= midpoint < min((index + 1) * 30, len(audio) / SAMPLE_RATE):
                words.append(SimpleNamespace(start=start, end=end, word=" " + stamp["word"]))
    if not words:
        raise ValueError("Parakeet returned no timestamped words.")
    return align_words([SimpleNamespace(words=words)], turns)
