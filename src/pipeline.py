import argparse
import time
from pathlib import Path

from click import parser

from src.diarization import (
    DIARIZATION_MODEL,
    diarize_with_pipeline,
    load_diarization_pipeline,
    transcribe_with_speakers,
)
from src.speaker_embedding import extract_speaker_embeddings
from src.speaker_identification import load_profile, match_speakers
from src.transcript_storage import (
    DEFAULT_TRANSCRIPT_DIRECTORY,
    save_transcript,
    session_id_for_audio,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diarize audio and compare its speakers to one enrolled clinician."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Audio to process.")
    parser.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="Clinician embedding profile created by enroll_clinician.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=2,
        help="Known speaker count; defaults to 2.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help=(
            "Experimental cosine-similarity cutoff (default: 0.75). "
            "This is not a clinically validated threshold."
        ),
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code passed to the transcription model.",
    )
    parser.add_argument(
        "--model",
        default="mlx-community/parakeet-tdt-0.6b-v3",
        help=(
            "Transcription model (default: NVIDIA Parakeet TDT "
            "mlx-community/parakeet-tdt-0.6b-v3)."
        ),
    )
    parser.add_argument(
        "--transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Transcribe the audio with Parakeet TDT and print the transcript "
            "grouped by speaker (default: on; use --no-transcript to skip)."
        ),
    )
    parser.add_argument(
        "--save-transcript",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Save the transcript locally as JSON and text "
            "(default: on; use --no-save-transcript to skip). "
            "Nothing is saved when --no-transcript is used."
        ),
    )
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        default=None,
        help=(
            "Directory for saved transcripts; defaults to the project's "
            "transcripts/ directory."
        ),
    )
    args = parser.parse_args()

    if args.num_speakers < 1:
        parser.error("--num-speakers must be at least 1.")
    if not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1.")
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    started = time.perf_counter()
    profile = load_profile(args.profile)
    profile_seconds = time.perf_counter() - started

    model_started = time.perf_counter()
    diarization_pipeline = load_diarization_pipeline()
    model_seconds = time.perf_counter() - model_started

    diarization_started = time.perf_counter()
    output = diarize_with_pipeline(
        diarization_pipeline,
        args.audio,
        num_speakers=args.num_speakers,
    )
    diarization_seconds = time.perf_counter() - diarization_started

    embedding_started = time.perf_counter()
    embeddings = extract_speaker_embeddings(output)
    matches = match_speakers(embeddings, profile, args.threshold)
    embedding_seconds = time.perf_counter() - embedding_started
    match_by_label = {match.speaker_label: match for match in matches}

    print(f"\nSpeaker comparison for clinician ID {profile.clinician_id!r}")
    print(f"Cosine threshold: {args.threshold:.2f} (experimental)")
    for match in matches:
        status = (
            f"CLINICIAN MATCH: {match.clinician_id}"
            if match.matched
            else "UNKNOWN / not confirmed as clinician"
        )
        print(
            f"{match.speaker_label}: {status} "
            f"(cosine similarity {match.similarity:.3f})"
        )

    print("\nDetected speaker segments:")
    for turn, speaker in output.speaker_diarization:
        match = match_by_label[speaker]
        role = "clinician" if match.matched else "unknown"
        print(f"{turn.start:.2f}s → {turn.end:.2f}s : {speaker} [{role}]")

    if args.transcript:
        turns = [
            (turn.start, turn.end, speaker)
            for turn, speaker in output.speaker_diarization
        ]
        transcription_started = time.perf_counter()
        transcript = transcribe_with_speakers(
            args.audio,
            turns,
            language=args.language,
            model_size=args.model,
        )
        transcription_seconds = time.perf_counter() - transcription_started
        print("\nTranscript:")
        for row in transcript:
            match = match_by_label.get(row["speaker"])
            role = "clinician" if match and match.matched else "unknown"
            print(
                f"{row['start']:.2f}s → {row['end']:.2f}s : "
                f"{row['speaker']} [{role}] {row['text'].strip()}"
            )
        if not transcript:
            print("No speech was transcribed.")
        print("\nTranscription is automatic and may contain errors.")
        if args.save_transcript:
            segments = [
                {
                    "start": float(turn.start),
                    "end": float(turn.end),
                    "speaker": speaker,
                }
                for turn, speaker in output.speaker_diarization
            ]
            result = {
                "clinician_id": profile.clinician_id,
                "threshold": args.threshold,
                "source": "cli",
                "speakers": [
                    {
                        "label": match.speaker_label,
                        "similarity": match.similarity,
                        "matched": match.matched,
                        "role": "Clinician match" if match.matched else "Unknown",
                    }
                    for match in matches
                ],
                "segments": segments,
                "transcript": transcript,
                "duration": max(
                    (segment["end"] for segment in segments), default=0.0
                ),
                "multiple_matches": sum(match.matched for match in matches) > 1,
                "unmatched_are_patient": False,
            }
            saved = save_transcript(
                result,
                args.transcript_dir or DEFAULT_TRANSCRIPT_DIRECTORY,
                session_id=session_id_for_audio(args.audio.name),
                metadata={
                    "diarization_model": DIARIZATION_MODEL,
                    "transcription_model": args.model,
                    "language": args.language,
                    "audio": args.audio.name,
                },
            )
            print(f"\nTranscript saved: {saved['json']} and {saved['text']}")

    if args.transcript:
        print(
            "\nStage timing: "
            f"profile {profile_seconds:.2f}s, "
            f"model load {model_seconds:.2f}s, "
            f"diarization {diarization_seconds:.2f}s, "
            f"embedding/matching {embedding_seconds:.2f}s, "
            f"transcription {transcription_seconds:.2f}s"
        )

    print(
        "\nUnmatched speakers are left unknown; they are not automatically "
        "classified as patients."
    )


if __name__ == "__main__":
    main()
