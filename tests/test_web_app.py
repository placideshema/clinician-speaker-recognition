import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.model_ids import TITANET_MODEL
from src.speaker_identification import create_profile, save_profile
from src.web_app import (
    SpeakerRecognitionHandler,
    _jobs,
    _jobs_lock,
    parse_multipart,
    run_job,
    serialize_analysis,
    validate_upload,
)


class FakeAnnotation:
    def labels(self):
        return ["SPEAKER_00", "SPEAKER_01"]

    def __iter__(self):
        return iter(
            [
                (FakeTurn(0.2, 1.5), "SPEAKER_00"),
                (FakeTurn(1.6, 2.4), "SPEAKER_01"),
            ]
        )


class FakeTurn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class FakeDiarization:
    speaker_diarization = FakeAnnotation()
    speaker_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)


class WebAppTests(unittest.TestCase):
    def test_parse_multipart_extracts_fields_and_audio(self):
        boundary = "test-boundary"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="clinician_id"\r\n\r\n'
            "clinician_001\r\n"
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="audio"; filename="sample.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode() + b"wave-data\r\n" + f"--{boundary}--\r\n".encode()

        fields = parse_multipart(
            f"multipart/form-data; boundary={boundary}",
            body,
        )

        self.assertEqual(fields["clinician_id"], (None, b"clinician_001"))
        self.assertEqual(fields["audio"], ("sample.wav", b"wave-data"))

    def test_upload_requires_supported_audio_and_nonempty_content(self):
        self.assertEqual(validate_upload("recording.wav", b"audio"), ".wav")
        with self.assertRaisesRegex(ValueError, "Unsupported audio type"):
            validate_upload("recording.exe", b"audio")
        with self.assertRaisesRegex(ValueError, "empty"):
            validate_upload("recording.wav", b"")

    def test_serializes_match_and_segments_without_marking_unknown_as_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "clinician.npz"
            save_profile(
                create_profile("clinician_001", [np.array([1.0, 0.0])], model_id=TITANET_MODEL),
                profile_path,
            )
            transcript = [
                {
                    "start": 0.2,
                    "end": 1.0,
                    "speaker": "SPEAKER_00",
                    "text": " Example transcript.",
                }
            ]
            result = serialize_analysis(
                [(0.2, 1.5, "SPEAKER_00"), (1.6, 2.4, "SPEAKER_01")],
                {"SPEAKER_00": np.array([1.0, 0.0])},
                profile_path,
                0.75,
                transcript,
            )

        self.assertEqual(result["clinician_id"], "clinician_001")
        self.assertEqual(result["speakers"][0]["role"], "Clinician match")
        self.assertEqual(result["speakers"][1]["role"], "Unknown")
        self.assertIsNone(result["speakers"][1]["similarity"])
        self.assertFalse(result["unmatched_are_patient"])
        self.assertEqual(result["segments"][0]["start"], 0.2)
        self.assertEqual(result["duration"], 2.4)
        self.assertEqual(result["transcript"], transcript)

    def test_analysis_profile_field_is_optional(self):
        handler = object.__new__(SpeakerRecognitionHandler)
        fields = {
            "threshold": (None, b"0.75"),
            "audio": ("ami_full.wav", b"audio-data"),
        }
        with patch("src.web_app.start_job", return_value="profile-free-job") as start_job:
            job_id = handler._queue_analysis(fields)

        self.assertEqual(job_id, "profile-free-job")
        self.assertIsNone(start_job.call_args.kwargs["profile_path"])

    def test_analysis_saves_classifier_response_using_environment_key(self):
        job_id = uuid.uuid4().hex
        analysis = {
            "turns": [(0.2, 1.5, "speaker_0")],
            "embeddings": {},
            "transcript": [
                {"start": 0.2, "end": 1.5, "speaker": "speaker_0", "text": "Example text."}
            ],
        }
        with _jobs_lock:
            _jobs[job_id] = {"progress": 0}
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch("src.web_app.TRANSCRIPT_DIRECTORY", Path(directory)),
                patch("src.web_app.analyze_conversation", return_value=analysis),
                patch.dict("os.environ", {
                    "MH_CLASSIFIER_URL": "https://example.test/predict",
                    "MH_CLASSIFIER_API_KEY": "test-key",
                }),
                patch("src.transcript_storage.urllib.request.urlopen") as urlopen,
            ):
                response = urlopen.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = (
                    b'{"prediction":"example","probabilities":{"example":0.8,"other":0.2}}'
                )
                run_job(job_id, "analyze", ".wav", b"audio")

                request = urlopen.call_args.args[0]
                self.assertEqual(request.full_url, "https://example.test/predict")
                self.assertEqual(request.get_header("X-api-key"), "test-key")
                self.assertEqual(
                    (Path(directory) / "result.txt").read_text(encoding="utf-8"),
                    "Prediction: example\nProbabilities:\nexample: 80.00%\nother: 20.00%\n",
                )
                result = _jobs[job_id]["result"]
                self.assertEqual(result["download"]["result_text"], "/api/transcripts/result.txt")
                self.assertEqual(Path(result["saved_files"]["result_text"]).name, "result.txt")
        finally:
            with _jobs_lock:
                _jobs.pop(job_id, None)

    def test_enrollment_rejects_multiple_detected_speakers(self):
        job_id = "test-enrollment-job"
        with _jobs_lock:
            _jobs[job_id] = {"progress": 0}
        try:
            with patch("src.web_app.decode_audio", return_value=np.zeros(16000)), \
                 patch("src.web_app.diarize", return_value=[(0, 1, "a"), (1, 2, "b")]), \
                 patch("src.web_app.speaker_embeddings") as embedding:
                run_job(job_id, "enroll", ".wav", b"audio", clinician_id="clinician_001")
            embedding.assert_not_called()
            self.assertEqual(_jobs[job_id]["status"], "failed")
            self.assertIn("one detected speaker", _jobs[job_id]["error"])
        finally:
            with _jobs_lock:
                _jobs.pop(job_id, None)


if __name__ == "__main__":
    unittest.main()
