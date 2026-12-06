"""Save diarization and transcription results locally as JSON and text.

Only the structured result is saved. The original audio is never copied
into the transcripts directory, and no transcript is sent anywhere: the
files stay on this computer, under the git-ignored ``transcripts/``
directory, so a later analysis step can read them without re-running the
models.

The JSON file is the source of truth: it keeps start/end times, speaker
labels, clinician/unknown roles, similarity scores, and segments. The
plain-text file is a readable rendering of the same result.
"""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRANSCRIPT_DIRECTORY = PROJECT_ROOT / "transcripts"

_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def validate_session_id(session_id: str) -> str:
    """Return a session id that is safe to use as a file name stem."""
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(
            "Session ID must start with a letter or number and contain only "
            "letters, numbers, dots, underscores, or hyphens."
        )
    if session_id in {".", ".."}:
        raise ValueError("Session ID cannot be a path component.")
    return session_id


def transcript_paths(
    directory: str | Path, session_id: str
) -> dict[str, Path]:
    """Return the JSON and text paths for a session, without writing."""
    validate_session_id(session_id)
    directory = Path(directory)
    return {
        "json": directory / f"{session_id}.json",
        "text": directory / f"{session_id}.txt",
    }


def session_id_for_audio(
    audio_name: str, created_at: datetime | None = None
) -> str:
    """Build a safe, timestamped session id from an audio file name."""
    created_at = created_at or datetime.now(timezone.utc)
    stem = Path(audio_name).stem
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "recording"
    session_id = f"{created_at.strftime('%Y%m%dT%H%M%S')}-{sanitized}"
    return session_id[:120]


def _role_by_label(result: dict[str, Any]) -> dict[str, str]:
    roles = {}
    for speaker in result.get("speakers") or []:
        label = speaker.get("label")
        if label is None:
            continue
        roles[label] = "clinician" if speaker.get("matched") else "unknown"
    return roles


def format_transcript_text(
    result: dict[str, Any],
    *,
    session_id: str,
    created_at: datetime | None = None,
) -> str:
    """Render a result as the plain-text transcript file."""
    created_at = created_at or datetime.now(timezone.utc)
    roles = _role_by_label(result)
    lines = [
        f"Session: {session_id}",
        f"Created: {created_at.isoformat()}",
        f"Source: {result.get('source', 'upload')}",
        f"Clinician profile: {result.get('clinician_id', '')}",
        f"Match cutoff: {result.get('threshold', '')} (experimental)",
        f"Duration: {float(result.get('duration') or 0.0):.2f} seconds",
        "",
        "Transcription is automatic and may contain errors.",
        "Unmatched speakers are left unknown; they are not automatically "
        "classified as patients.",
        "",
    ]
    rows = result.get("transcript") or []
    rendered = []
    for row in rows:
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        speaker = row.get("speaker", "UNKNOWN")
        role = roles.get(speaker, "unknown")
        rendered.append(
            f"{float(row.get('start') or 0.0):.2f}s -> "
            f"{float(row.get('end') or 0.0):.2f}s "
            f"{speaker} [{role}]: {text}"
        )
    if rendered:
        lines.extend(rendered)
    else:
        lines.append("No speech was transcribed.")
    return "\n".join(lines) + "\n"


def format_speaker_transcript_text(result: dict[str, Any], speaker: str) -> str:
    """Render only transcript rows for one speaker as plain text."""
    rendered = []
    for row in result.get("transcript") or []:
        if row.get("speaker") != speaker:
            continue
        text = str(row.get("text", "")).strip()
        if text:
            rendered.append(text)
    return "\n".join(rendered) + ("\n" if rendered else "")


def post_patient_text(
    patient_text: str,
    endpoint: str,
    *,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    """POST timestamp-free patient text as JSON and return status/body metadata."""
    payload = json.dumps({"text": patient_text}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
            result = {"status": response.status, "body": body}
    except Exception as exc:
        return {"status": None, "error": str(exc)}

    try:
        result["json"] = json.loads(body)
    except json.JSONDecodeError:
        result["json"] = None
    return result


def format_classifier_result_text(classifier: dict[str, Any]) -> str:
    """Render a classifier response as readable plain text."""
    classifier_json = classifier.get("json") if isinstance(classifier, dict) else None
    if not isinstance(classifier_json, dict):
        error = classifier.get("error") if isinstance(classifier, dict) else None
        return f"Prediction unavailable: {error or 'No classifier response'}\n"

    prediction = classifier_json.get("prediction")
    probabilities = classifier_json.get("probabilities") or {}
    lines = [f"Prediction: {prediction or 'Unavailable'}", "Probabilities:"]
    for label, probability in sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    ):
        lines.append(f"{label}: {float(probability) * 100:.2f}%")
    return "\n".join(lines) + "\n"


def save_classifier_result(
    classifier: dict[str, Any],
    directory: str | Path,
    *,
    filename: str = "result.txt",
) -> Path:
    """Write the classifier prediction and probabilities to one text file."""
    validate_session_id(Path(filename).stem)
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_classifier_result_text(classifier), encoding="utf-8")
    return path


def save_speaker_transcript(
    result: dict[str, Any],
    directory: str | Path,
    *,
    speaker: str,
    filename: str,
) -> Path:
    """Write a plain-text transcript containing only one speaker."""
    validate_session_id(Path(filename).stem)
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        format_speaker_transcript_text(result, speaker),
        encoding="utf-8",
    )
    return path


def build_transcript_record(
    result: dict[str, Any],
    *,
    session_id: str,
    created_at: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON-serializable record stored for one session."""
    created_at = created_at or datetime.now(timezone.utc)
    return {
        "session_id": session_id,
        "created_at": created_at.isoformat(),
        "source": result.get("source", "upload"),
        "clinician_id": result.get("clinician_id"),
        "threshold": result.get("threshold"),
        "duration": result.get("duration"),
        "speakers": result.get("speakers") or [],
        "segments": result.get("segments") or [],
        "transcript": result.get("transcript") or [],
        "multiple_matches": result.get("multiple_matches", False),
        "unmatched_are_patient": False,
        "metadata": dict(metadata or {}),
    }


def save_transcript(
    result: dict[str, Any],
    directory: str | Path = DEFAULT_TRANSCRIPT_DIRECTORY,
    *,
    session_id: str,
    created_at: datetime | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write ``<session_id>.json`` and ``<session_id>.txt`` and return them."""
    if not isinstance(result, dict):
        raise ValueError("A transcript result dictionary is required.")
    created_at = created_at or datetime.now(timezone.utc)
    paths = transcript_paths(directory, session_id)
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    record = build_transcript_record(
        result,
        session_id=session_id,
        created_at=created_at,
        metadata=metadata,
    )
    paths["json"].write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["text"].write_text(
        format_transcript_text(result, session_id=session_id, created_at=created_at),
        encoding="utf-8",
    )
    return paths
