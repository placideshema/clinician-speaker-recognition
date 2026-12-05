import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.speaker_identification import create_profile, save_profile
from src.web_app import (
    SpeakerRecognitionHandler,
    _jobs,
    _jobs_lock,
    get_job,
    parse_multipart,
    pipeline_progress,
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
                create_profile("clinician_001", [np.array([1.0, 0.0])]),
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
                FakeDiarization(),
                profile_path,
                0.75,
                transcript,
            )

        self.assertEqual(result["clinician_id"], "clinician_001")
        self.assertEqual(result["speakers"][0]["role"], "Clinician match")
        self.assertEqual(result["speakers"][1]["role"], "Unknown")
        self.assertFalse(result["unmatched_are_patient"])
        self.assertEqual(result["segments"][0]["start"], 0.2)
        self.assertEqual(result["duration"], 2.4)
        self.assertEqual(result["transcript"], transcript)

    def test_serialize_analysis_marks_live_source(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "clinician.npz"
            save_profile(
                create_profile("clinician_001", [np.array([1.0, 0.0])]),
                profile_path,
            )
            live = serialize_analysis(
                FakeDiarization(),
                profile_path,
                0.75,
                [],
                source="live",
            )
            uploaded = serialize_analysis(
                FakeDiarization(),
                profile_path,
                0.75,
                [],
            )

        self.assertEqual(live["source"], "live")
        self.assertEqual(uploaded["source"], "upload")

    def test_live_analysis_queues_with_live_task_and_same_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "clinician.npz"
            save_profile(
                create_profile("clinician_001", [np.array([1.0, 0.0])]),
                profile_path,
            )
            fields = {
                "profile": (None, b"clinician.npz"),
                "num_speakers": (None, b"2"),
                "threshold": (None, b"0.75"),
                "audio": ("live-recording.wav", b"audio-data"),
            }
            handler = SpeakerRecognitionHandler.__new__(SpeakerRecognitionHandler)
            with patch("src.web_app.PROFILE_DIRECTORY", Path(directory)):
                with patch(
                    "src.web_app.start_job", return_value="live-job-id"
                ) as start_job:
                    job_id = handler._queue_live_analysis(fields)

        self.assertEqual(job_id, "live-job-id")
        start_job.assert_called_once()
        self.assertEqual(start_job.call_args.args[0], "live-analyze")
        self.assertEqual(start_job.call_args.kwargs["suffix"], ".wav")
        self.assertEqual(start_job.call_args.kwargs["num_speakers"], 2)
        self.assertEqual(start_job.call_args.kwargs["threshold"], 0.75)

    def test_analysis_job_saves_transcript_json_and_text(self):
        transcript = [
            {
                "start": 0.2,
                "end": 1.0,
                "speaker": "SPEAKER_00",
                "text": " Example transcript.",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory) / "clinician.npz"
            save_profile(
                create_profile("clinician_001", [np.array([1.0, 0.0])]),
                profile_path,
            )
            transcripts = Path(directory) / "transcripts"
            job_id = "save-job-123"
            with _jobs_lock:
                _jobs[job_id] = {"progress": 0}
            completed = None
            try:
                with patch(
                    "src.web_app.TRANSCRIPT_DIRECTORY", transcripts
                ), patch("src.web_app.get_pipeline", return_value=object()), patch(
                    "src.web_app.diarize_with_pipeline", return_value=FakeDiarization()
                ), patch(
                    "src.web_app.transcribe_with_speakers", return_value=transcript
                ):
                    run_job(
                        job_id,
                        "analyze",
                        ".wav",
                        b"audio-data",
                        profile_path=profile_path,
                        num_speakers=2,
                        threshold=0.75,
                    )
                completed = get_job(job_id)
            finally:
                with _jobs_lock:
                    _jobs.pop(job_id, None)
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(completed["result"]["session_id"], job_id)
            self.assertEqual(
                completed["result"]["download"]["json"],
                "/api/transcripts/save-job-123.json",
            )
            self.assertTrue((transcripts / "save-job-123.json").is_file())
            self.assertTrue((transcripts / "save-job-123.txt").is_file())
            self.assertIn(
                "Example transcript.",
                (transcripts / "save-job-123.txt").read_text(encoding="utf-8"),
            )

    def test_pipeline_hook_updates_job_stage_and_monotonic_progress(self):
        job_id = "test-progress-job"
        with _jobs_lock:
            _jobs[job_id] = {"progress": 0}
        try:
            hook = pipeline_progress(job_id)
            hook("segmentation", None, completed=5, total=10)
            self.assertEqual(_jobs[job_id]["progress"], 36)
            self.assertEqual(
                _jobs[job_id]["phase"],
                "Detecting speech and speaker turns",
            )

            hook("embeddings", None, completed=1, total=4)
            self.assertEqual(_jobs[job_id]["progress"], 75)
            hook("segmentation", None, completed=1, total=10)
            self.assertEqual(_jobs[job_id]["progress"], 75)
        finally:
            with _jobs_lock:
                _jobs.pop(job_id, None)


if __name__ == "__main__":
    unittest.main()
