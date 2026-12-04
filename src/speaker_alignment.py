from typing import Sequence


def align_words(segments, turns: Sequence[tuple[float, float, str]]) -> list[dict]:
    rows = []
    for segment in segments:
        for word in segment.words or []:
            if word.start is None or word.end is None:
                continue

            overlaps = {}
            for start, end, speaker in turns:
                overlap = max(
                    0.0,
                    min(word.end, end) - max(word.start, start),
                )
                overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap

            speaker = max(overlaps, key=overlaps.get) if overlaps else "UNKNOWN"
            if not overlaps or overlaps[speaker] == 0:
                speaker = "UNKNOWN"

            if (
                rows
                and rows[-1]["speaker"] == speaker
                and word.start - rows[-1]["end"] <= 1.0
            ):
                rows[-1]["end"] = word.end
                rows[-1]["text"] += word.word
            else:
                rows.append({
                    "start": word.start,
                    "end": word.end,
                    "speaker": speaker,
                    "text": word.word,
                })

    return rows
