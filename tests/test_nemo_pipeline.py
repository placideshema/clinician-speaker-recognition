import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.nemo_pipeline import (
    SAMPLE_RATE,
    analyze_conversation,
    clean_speaker_intervals,
    transcribe,
)


class NeMoPipelineTests(unittest.TestCase):
    def test_embedding_intervals_exclude_overlapping_speakers(self):
        turns = [(0.0, 3.0, "a"), (2.0, 4.0, "b"), (4.0, 5.0, "b")]
        self.assertEqual(clean_speaker_intervals(turns), {
            "a": [(0.0, 2.0)],
            "b": [(3.0, 5.0)],
        })

    def test_parakeet_chunk_context_is_deduplicated_and_offset(self):
        def result(words):
            return SimpleNamespace(text="speech", timestamp={"word": words})

        model = SimpleNamespace(transcribe=lambda *args, **kwargs: [
            result([{"start": 29.7, "end": 29.9, "word": "before"},
                    {"start": 30.1, "end": 30.3, "word": "duplicate"}]),
            result([{"start": 0.7, "end": 0.9, "word": "duplicate"},
                    {"start": 1.1, "end": 1.3, "word": "after"}]),
        ])
        audio = np.zeros(31 * SAMPLE_RATE, dtype=np.float32)
        with patch("src.nemo_pipeline.parakeet_model", return_value=model):
            rows = transcribe(audio, [(0.0, 31.0, "speaker_0")])
        self.assertEqual(" ".join(row["text"].strip() for row in rows), "before after")
        self.assertAlmostEqual(rows[-1]["end"], 30.3)

    def test_analyze_conversation_skips_identification_without_profile(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.wav"
            audio_path.touch()
            turns = [(0.0, 1.0, "speaker_0")]
            transcript = [{"start": 0.0, "end": 1.0, "speaker": "speaker_0", "text": " hello"}]

            with patch("src.nemo_pipeline.decode_audio", return_value=np.zeros(16000)), \
                 patch("src.nemo_pipeline.diarize", return_value=turns), \
                 patch("src.nemo_pipeline.transcribe", return_value=transcript), \
                 patch("src.nemo_pipeline.load_profile") as load_profile_mock, \
                 patch("src.nemo_pipeline.speaker_embeddings") as embeddings_mock:
                result = analyze_conversation(audio_path)

        load_profile_mock.assert_not_called()
        embeddings_mock.assert_not_called()
        self.assertEqual(result["turns"], turns)
        self.assertEqual(result["transcript"], transcript)
        self.assertEqual(result["embeddings"], {})
        self.assertEqual(result["matches"], [])

    def test_analyze_conversation_runs_identification_with_profile(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "audio.wav"
            audio_path.touch()
            profile_path = Path(directory) / "clinician.npz"
            turns = [(0.0, 1.0, "speaker_0")]

            with patch("src.nemo_pipeline.decode_audio", return_value=np.zeros(16000)), \
                 patch("src.nemo_pipeline.diarize", return_value=turns), \
                 patch("src.nemo_pipeline.transcribe", return_value=[]), \
                 patch("src.nemo_pipeline.load_profile", return_value=object()) as load_profile_mock, \
                 patch("src.nemo_pipeline.speaker_embeddings", return_value={"speaker_0": np.array([1.0, 0.0])}), \
                 patch("src.nemo_pipeline.match_speakers", return_value=["match"] ) as match_mock:
                result = analyze_conversation(audio_path, profile_path=profile_path)

        load_profile_mock.assert_called_once()
        match_mock.assert_called_once()
        self.assertEqual(result["matches"], ["match"])


if __name__ == "__main__":
    unittest.main()
