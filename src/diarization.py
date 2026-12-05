import argparse
import os
import tempfile
from math import gcd
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
from scipy.signal import resample_poly

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"


@lru_cache(maxsize=2)
def load_whisper_model(model_size: str = "base") -> WhisperModel:
    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
    )

@lru_cache(maxsize=2)
def load_parakeet_model(model_id: str = PARAKEET_MODEL):
    try:
        from parakeet_mlx import from_pretrained
    except ImportError as exc:
        raise RuntimeError("Parakeet requires the .venv-parakeet environment.") from exc
    return from_pretrained(model_id)


def resample_to_16khz(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono float32 audio to 16 kHz, the rate Whisper expects."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise ValueError("The audio is empty.")
    if sample_rate == 16000:
        return np.ascontiguousarray(audio, dtype=np.float32)
    divisor = gcd(sample_rate, 16000)
    resampled = resample_poly(
        audio,
        16000 // divisor,
        sample_rate // divisor,
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def load_audio(audio_path: str | Path) -> np.ndarray:
    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )
    audio = audio.mean(axis=1)
    if audio.size == 0:
        raise ValueError("The audio file is empty.")
    return resample_to_16khz(audio, sample_rate)


def align_words(segments, turns: Sequence[tuple[float, float, str]]) -> list[dict]:
    rows = []
    for segment in segments:
        for word in segment.words or []:
            if word.start is None or word.end is None:
                continue

            overlaps = {}
            for start, end, speaker in turns:
                overlap = max(
                    0.0,
                    min(word.end, end) - max(word.start, start),
                )
                overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap

            speaker = max(overlaps, key=overlaps.get) if overlaps else "UNKNOWN"
            if not overlaps or overlaps[speaker] == 0:
                speaker = "UNKNOWN"

            if (
                rows
                and rows[-1]["speaker"] == speaker
                and word.start - rows[-1]["end"] <= 1.0
            ):
                rows[-1]["end"] = word.end
                rows[-1]["text"] += word.word
            else:
                rows.append({
                    "start": word.start,
                    "end": word.end,
                    "speaker": speaker,
                    "text": word.word,
                })

    return rows


def transcribe_array(
    audio: np.ndarray,
    turns: Sequence[tuple[float, float, str]],
    sample_rate: int = 16000,
    language: str = "en",
    model_size: str = PARAKEET_MODEL,
) -> list[dict]:
    """Transcribe already-loaded audio (e.g. a live recording).

    ``audio`` is mono float32 samples at ``sample_rate``; it is resampled
    to 16 kHz before transcription, exactly as file audio is.
    """
    audio_16k = resample_to_16khz(audio, sample_rate)

    if "parakeet" in model_size.lower():
        import mlx.core as mx
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio_file:
            sf.write(audio_file.name, audio_16k, 16000)
            result = load_parakeet_model(model_size).transcribe(
                audio_file.name,
                dtype=mx.bfloat16,
                chunk_duration=120.0,
                overlap_duration=15.0,
            )
        segments = []
        for sentence in result.sentences:
            words = [
                SimpleNamespace(
                    start=token.start,
                    end=token.end,
                    word=token.text,
                )
                for token in sentence.tokens
            ]
            segments.append(SimpleNamespace(words=words))
        return align_words(segments, turns)

    segments, _ = load_whisper_model(model_size).transcribe(
        audio_16k,
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )
    return align_words(segments, turns)


def transcribe_with_speakers(
    audio_path: str | Path,
    turns: Sequence[tuple[float, float, str]],
    language: str = "en",
    model_size: str = PARAKEET_MODEL,
) -> list[dict]:
    audio = load_audio(audio_path)
    return transcribe_array(
        audio,
        turns,
        sample_rate=16000,
        language=language,
        model_size=model_size,
    )


def load_diarization_pipeline(token: str | None = None) -> Pipeline:
    token = token or os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Set the HF_TOKEN environment variable first.")

    pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)
    if pipeline is None:
        raise RuntimeError(
            f"Could not load {DIARIZATION_MODEL!r}. Check model access and HF_TOKEN."
        )
    if torch.backends.mps.is_available() and hasattr(pipeline, "to"):
        pipeline.to(torch.device("mps"))
    return pipeline


def diarize_with_pipeline(
    pipeline: Pipeline,
    audio_path: str | Path,
    num_speakers: int = 2,
    progress_callback: Callable[..., None] | None = None,
) -> Any:
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if num_speakers < 1:
        raise ValueError("num_speakers must be at least one.")

    arguments: dict[str, Any] = {"num_speakers": num_speakers}
    if progress_callback is not None:
        arguments["hook"] = progress_callback
    return pipeline(str(audio_path), **arguments)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", help="Path to your audio file")
    parser.add_argument("--language", default="en")
    parser.add_argument("--model", default="base")
    parser.add_argument("--num-speakers", type=int, default=2)
    args = parser.parse_args()

    if args.num_speakers < 1:
        parser.error("--num-speakers must be at least one.")

    token = os.getenv("HF_TOKEN")
    if not token:
        parser.error("Set the HF_TOKEN environment variable first.")

    if not os.path.isfile(args.audio):
        parser.error(f"Audio file not found: {args.audio}")

    print("Loading speaker diarization model...")
    diarizer = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=token,
    )

    print("Detecting speakers...")
    output = diarizer(args.audio, num_speakers=args.num_speakers)
    turns = [
        (turn.start, turn.end, speaker)
        for turn, speaker in output.speaker_diarization
    ]

    print("Transcribing audio...")
    rows = transcribe_with_speakers(
        args.audio,
        turns,
        language=args.language,
        model_size=args.model,
    )

    print("\nTranscript:\n")
    for row in rows:
        print(
            f'{row["start"]:.2f}s → {row["end"]:.2f}s '
            f'{row["speaker"]}: {row["text"].strip()}'
        )


if __name__ == "__main__":
    main()