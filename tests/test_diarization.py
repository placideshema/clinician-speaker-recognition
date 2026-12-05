import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.diarization import (
    DIARIZATION_MODEL,
    align_words,
    diarize_with_pipeline,
    load_audio,
    load_diarization_pipeline,
    resample_to_16khz,
    transcribe_array,
)


class FakePipeline:
    def __init__(self):
        self.call = None

    def __call__(self, audio_path, **kwargs):
        self.call = (audio_path, kwargs)
        return "diarization result"


class DiarizationTests(unittest.TestCase):
    def test_aligns_and_groups_words_by_speaker(self):
        words = [
            SimpleNamespace(start=0.1, end=0.3, word=" Hello"),
            SimpleNamespace(start=0.4, end=0.6, word=" there."),
            SimpleNamespace(start=1.1, end=1.3, word=" Hi"),
            SimpleNamespace(start=2.1, end=2.3, word=" Unknown"),
        ]
        segments = [SimpleNamespace(words=words)]
        turns = [(0.0, 1.0, "SPEAKER_00"), (1.0, 2.0, "SPEAKER_01")]

        rows = align_words(segments, turns)

        self.assertEqual(
            rows,
            [
                {
                    "start": 0.1,
                    "end": 0.6,
                    "speaker": "SPEAKER_00",
                    "text": " Hello there.",
                },
                {
                    "start": 1.1,
                    "end": 1.3,
                    "speaker": "SPEAKER_01",
                    "text": " Hi",
                },
                {
                    "start": 2.1,
                    "end": 2.3,
                    "speaker": "UNKNOWN",
                    "text": " Unknown",
                },
            ],
        )

    def test_load_audio_converts_stereo_to_mono_16khz(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.wav"
            samples = np.tile(
                np.array([[0.2, 0.6]], dtype=np.float32),
                (4800, 1),
            )
            sf.write(audio_path, samples, 48000)

            audio = load_audio(audio_path)

        self.assertEqual(audio.shape, (1600,))
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_allclose(audio[10:-10], 0.4, atol=1e-4)

    def test_loads_configured_model_with_environment_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": "test-token"}):
            with patch(
                "src.diarization.Pipeline.from_pretrained",
                return_value=FakePipeline(),
            ) as from_pretrained:
                pipeline = load_diarization_pipeline()

        self.assertIsInstance(pipeline, FakePipeline)
        from_pretrained.assert_called_once_with(
            DIARIZATION_MODEL,
            token="test-token",
        )

    def test_requires_token_to_load_model(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "HF_TOKEN"):
                load_diarization_pipeline()

    def test_passes_speaker_count_and_progress_hook(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.wav"
            audio_path.touch()
            pipeline = FakePipeline()
            hook = lambda *_args, **_kwargs: None

            result = diarize_with_pipeline(
                pipeline,
                audio_path,
                num_speakers=3,
                progress_callback=hook,
            )

        self.assertEqual(result, "diarization result")
        self.assertEqual(
            pipeline.call,
            (str(audio_path), {"num_speakers": 3, "hook": hook}),
        )

    def test_resample_to_16khz_rejects_empty_audio(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            resample_to_16khz(np.array([], dtype=np.float32), 48000)

    def test_transcribe_array_resamples_live_audio_and_groups_words(self):
        words = [
            SimpleNamespace(start=0.1, end=0.3, word=" Hello"),
            SimpleNamespace(start=0.4, end=0.6, word=" there."),
        ]
        segments = [SimpleNamespace(words=words)]

        class FakeWhisper:
            def __init__(self):
                self.audio = None

            def transcribe(self, audio, **_kwargs):
                self.audio = audio
                return segments, None

        fake = FakeWhisper()
        with patch(
            "src.diarization.load_whisper_model", return_value=fake
        ):
            rows = transcribe_array(
                np.zeros(32000, dtype=np.float32),
                [(0.0, 1.0, "SPEAKER_00")],
                sample_rate=32000,
                model_size="base",
            )

        # One second at 32 kHz becomes one second at 16 kHz for Whisper.
        self.assertEqual(fake.audio.shape, (16000,))
        self.assertEqual(
            rows,
            [
                {
                    "start": 0.1,
                    "end": 0.6,
                    "speaker": "SPEAKER_00",
                    "text": " Hello there.",
                }
            ],
        )

    def test_rejects_missing_audio(self):
        with self.assertRaisesRegex(FileNotFoundError, "Audio file not found"):
            diarize_with_pipeline(FakePipeline(), Path("missing.wav"))


if __name__ == "__main__":
    unittest.main()
