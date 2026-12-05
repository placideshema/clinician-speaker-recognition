import argparse
import re
from pathlib import Path


SPEAKER_LINE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)?s\s*(?:→|->)\s*\d+(?:\.\d+)?s\s+)?"
    r"SPEAKER_00(?:\s+\[[^\]]+\])?:\s*(?P<text>.*)$"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract SPEAKER_00 speech text from a transcript."
    )
    parser.add_argument("transcript", type=Path, help="Input transcript text file.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path; defaults to <transcript>_SPEAKER_00.txt.",
    )
    args = parser.parse_args()

    source = args.transcript.expanduser().resolve()
    if not source.is_file():
        parser.error(f"Transcript file not found: {source}")

    destination = (
        args.output.expanduser().resolve()
        if args.output
        else source.with_name(f"{source.stem}_SPEAKER_00.txt")
    )
    if destination == source:
        parser.error("Output path must be different from the input transcript.")

    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    extracted = []
    for line in lines:
        match = SPEAKER_LINE.match(line)
        if match and match.group("text").strip():
            extracted.append(match.group("text").strip())
    output = "\n".join(extracted)
    if extracted:
        output += "\n"
    destination.write_text(output, encoding="utf-8")
    print(f"Extracted {len(extracted)} SPEAKER_00 utterances to {destination}")


if __name__ == "__main__":
    main()