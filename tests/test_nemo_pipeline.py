import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.nemo_pipeline import SAMPLE_RATE, clean_speaker_intervals, transcribe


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


if __name__ == "__main__":
    unittest.main()
