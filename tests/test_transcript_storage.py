import json
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timezone
from pathlib import Path

from src.transcript_storage import (
    format_speaker_transcript_text,
    post_patient_text,
    format_transcript_text,
    save_transcript,
    session_id_for_audio,
    transcript_paths,
    validate_session_id,
)


RESULT = {
    "clinician_id": "clinician_001",
    "threshold": 0.75,
    "source": "upload",
    "speakers": [
        {
            "label": "SPEAKER_00",
            "similarity": 0.9,
            "matched": True,
            "role": "Clinician match",
        },
        {
            "label": "SPEAKER_01",
            "similarity": 0.1,
            "matched": False,
            "role": "Unknown",
        },
    ],
    "segments": [
        {"start": 0.2, "end": 1.5, "speaker": "SPEAKER_00"},
        {"start": 1.6, "end": 2.4, "speaker": "SPEAKER_01"},
    ],
    "transcript": [
        {
            "start": 0.2,
            "end": 1.0,
            "speaker": "SPEAKER_00",
            "text": " Hello.",
        },
        {
            "start": 1.6,
            "end": 2.4,
            "speaker": "SPEAKER_01",
            "text": " Hi.",
        },
    ],
    "duration": 2.4,
    "multiple_matches": False,
    "unmatched_are_patient": False,
}


class TranscriptStorageTests(unittest.TestCase):
    def test_save_writes_matching_json_and_text(self):
        created = datetime(2026, 11, 23, 6, 43, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            paths = save_transcript(
                RESULT,
                directory,
                session_id="job-123",
                created_at=created,
                metadata={"diarization_model": "pyannote/test"},
            )
            record = json.loads(paths["json"].read_text(encoding="utf-8"))
            text = paths["text"].read_text(encoding="utf-8")

        self.assertEqual(paths["json"].name, "job-123.json")
        self.assertEqual(paths["text"].name, "job-123.txt")
        self.assertEqual(record["session_id"], "job-123")
        self.assertEqual(record["created_at"], created.isoformat())
        self.assertEqual(record["transcript"], RESULT["transcript"])
        self.assertFalse(record["unmatched_are_patient"])
        self.assertEqual(record["metadata"]["diarization_model"], "pyannote/test")
        self.assertIn("0.20s -> 1.00s SPEAKER_00 [clinician]: Hello.", text)
        self.assertIn("1.60s -> 2.40s SPEAKER_01 [unknown]: Hi.", text)
        self.assertIn("not automatically classified as patients", text)

    def test_speaker_only_text_contains_only_requested_speaker(self):
        text = format_speaker_transcript_text(RESULT, "SPEAKER_00")
        self.assertIn("Hello.", text)
        self.assertNotIn("0.20s", text)
        self.assertNotIn("Hi.", text)

    def test_post_patient_text_sends_text_payload(self):
        with patch("src.transcript_storage.urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.status = 200
            urlopen.return_value.__enter__.return_value.read.return_value = b'{"prediction":"Anxiety","probabilities":{"Anxiety":0.97}}'
            result = post_patient_text(
                "I can't stop worrying",
                "http://127.0.0.1:8000/predict",
                api_key="test-key",
            )

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/predict")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertEqual(json.loads(request.data), {"text": "I can't stop worrying"})
        self.assertEqual(result["json"]["prediction"], "Anxiety")

    def test_empty_transcript_is_reported_in_text(self):
        text = format_transcript_text(
            {**RESULT, "transcript": []},
            session_id="empty-1",
        )
        self.assertIn("No speech was transcribed.", text)

    def test_session_ids_reject_path_traversal(self):
        for bad in ("../evil", "a/b", ".", "", "has space"):
            with self.assertRaises(ValueError):
                validate_session_id(bad)
            with self.assertRaises(ValueError):
                transcript_paths(Path("/tmp"), bad)

    def test_session_id_for_audio_is_safe_and_timestamped(self):
        created = datetime(2026, 11, 23, 6, 43, tzinfo=timezone.utc)
        session_id = session_id_for_audio("my conversation (1).wav", created)
        self.assertEqual(session_id, "20261123T064300-my_conversation_1")
        self.assertEqual(validate_session_id(session_id), session_id)


if __name__ == "__main__":
    unittest.main()
