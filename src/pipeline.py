import argparse
import time
from pathlib import Path

from src.model_ids import PARAKEET_MODEL, SORTFORMER_MODEL, TITANET_MODEL
from src.nemo_pipeline import analyze_conversation
from src.transcript_storage import (
    DEFAULT_TRANSCRIPT_DIRECTORY,
    save_speaker_transcript,
    save_transcript,
    session_id_for_audio,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diarize and transcribe audio using the shared NeMo pipeline."
    )
    parser.add_argument("--audio", required=True, type=Path, help="Audio to process.")
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional TitaNet clinician profile; omit to transcribe without matching.",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Deprecated; Sortformer detects the speaker count automatically.",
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
        "--model",
        default=PARAKEET_MODEL,
        help=f"NeMo transcription model (default: {PARAKEET_MODEL}).",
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

    if args.num_speakers is not None and args.num_speakers < 1:
        parser.error("--num-speakers must be at least 1.")
    if not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1.")
    if not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")

    started = time.perf_counter()
    analysis = analyze_conversation(
        args.audio,
        profile_path=args.profile,
        threshold=args.threshold,
        transcribe_audio=args.transcript,
    )
    elapsed = time.perf_counter() - started

    turns = analysis["turns"]
    transcript = analysis["transcript"]
    matches = analysis["matches"]
    match_by_label = {match.speaker_label: match for match in matches}

    if args.profile:
        print("\nSpeaker comparison:")
        print(f"Cosine threshold: {args.threshold:.2f} (experimental)")
        for match in matches:
            status = "CLINICIAN MATCH: " + match.clinician_id if match.matched else "UNKNOWN / not confirmed as clinician"
            print(f"{match.speaker_label}: {status} (cosine similarity {match.similarity:.3f})")

    print("\nDetected speaker segments:")
    for start, end, speaker in turns:
        match = match_by_label.get(speaker)
        role = "clinician" if match and match.matched else "unknown"
        print(f"{start:.2f}s → {end:.2f}s : {speaker} [{role}]")

    if args.transcript:
        print("\nTranscript:")
        for row in transcript:
            match = match_by_label.get(row["speaker"])
            role = "clinician" if match and match.matched else "unknown"
            print(f"{row['start']:.2f}s → {row['end']:.2f}s : {row['speaker']} [{role}] {row['text'].strip()}")
        if not transcript:
            print("No speech was transcribed.")
        print("\nTranscription is automatic and may contain errors.")

    if args.save_transcript:
        segments = [
            {"start": float(start), "end": float(end), "speaker": speaker}
            for start, end, speaker in turns
        ]
        result = {
            "clinician_id": None,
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
            "duration": analysis["duration"],
            "multiple_matches": sum(match.matched for match in matches) > 1,
            "unmatched_are_patient": False,
        }
        if args.profile:
            result["clinician_id"] = matches[0].clinician_id if matches else None
        saved = save_transcript(
            result,
            args.transcript_dir or DEFAULT_TRANSCRIPT_DIRECTORY,
            session_id=session_id_for_audio(args.audio.name),
            metadata={
                "diarization_model": SORTFORMER_MODEL,
                "transcription_model": PARAKEET_MODEL,
                "speaker_embedding_model": TITANET_MODEL if args.profile else None,
                "audio": args.audio.name,
            },
        )
        patients_path = save_speaker_transcript(
            result,
            args.transcript_dir or DEFAULT_TRANSCRIPT_DIRECTORY,
            speaker="speaker_0",
            filename="patients.txt",
        )
        print(f"\nTranscript saved: {saved['json']} and {saved['text']}")
        print(f"Speaker_0 transcript saved: {patients_path}")

    print("\nMental-health classifier:")
    print("  Run through the web app with MH_CLASSIFIER_URL configured to include prediction results.")

    print("\nStage timing:")
    for stage, seconds in analysis["timings"].items():
        print(f"  {stage}: {seconds:.2f}s")
    print(f"  total: {elapsed:.2f}s")

    print("\nUnmatched speakers are left unknown; they are not automatically classified as patients.")


if __name__ == "__main__":
    main()
