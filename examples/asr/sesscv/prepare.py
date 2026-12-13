"""Prepare the sesscv-f0.jsonl export for the QVR study."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Minimum number of single-unit substitutions, deletions, and insertions."""
    if len(left) < len(right):
        left, right = right, left
    prefix = 0
    for old, new in zip(left, right):
        if old != new:
            break
        prefix += 1
    left_end, right_end = len(left), len(right)
    while (
        left_end > prefix
        and right_end > prefix
        and left[left_end - 1] == right[right_end - 1]
    ):
        left_end -= 1
        right_end -= 1

    previous = list(range(right_end - prefix + 1))
    right = right[prefix:right_end]
    for row, old in enumerate(left[prefix:left_end], 1):
        current = [row]
        for column, new in enumerate(right, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (old != new),
                )
            )
        previous = current
    return previous[-1]


def checked_counts(row: dict[str, Any]) -> dict[str, int]:
    """Check the reported lengths and edit distances against both transcriptions."""
    reference = row["reference"]
    recognized = row["hypothesis"]
    words = reference.split()
    hypothesis = recognized.split()
    fields = (
        "ref_words",
        "substitutions",
        "deletions",
        "insertions",
        "ref_chars",
        "char_edits",
    )
    counts = {field: row[field] for field in fields}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("expected nonnegative integer edit and reference counts")
    if counts["ref_words"] != len(words) or counts["ref_chars"] != len(reference):
        raise ValueError("reference length disagrees with the export")
    surviving = len(words) - counts["deletions"]
    if counts["substitutions"] > surviving or surviving + counts["insertions"] != len(
        hypothesis
    ):
        raise ValueError("word counts are inconsistent with the two lengths")
    word_edits = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    if distance(words, hypothesis) != word_edits:
        raise ValueError("word edit distance disagrees with the export")
    if distance(reference, recognized) != counts["char_edits"]:
        raise ValueError("character edit distance disagrees with the export")
    return counts


def prepare(source: Path, output: Path) -> None:
    recordings = []
    edits = []
    examples = set()
    indices = set()
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if row["example"] in examples or row["example_index"] in indices:
                    raise ValueError("duplicate recording or example index")
                examples.add(row["example"])
                indices.add(row["example_index"])
                reference = row["reference"]
                recognized = row["hypothesis"]
                if not isinstance(reference, str) or not isinstance(recognized, str):
                    raise ValueError("expected string transcriptions")
                if not reference.strip():
                    continue
                edits.append(checked_counts(row))
                recordings.append({"reference": reference, "recognized": recognized})
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{source}:{line_number}: {error}") from error

    if len(recordings) != 3472:
        raise ValueError(
            f"expected 3,472 nonempty references, found {len(recordings):,}"
        )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        for filename, data in (
            ("recordings_nonempty.json", recordings),
            ("edits_nonempty.json", edits),
        ):
            rows = ["  " + json.dumps(record, ensure_ascii=False) for record in data]
            Path(staging, filename).write_text(
                "[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8"
            )
        for path in Path(staging).iterdir():
            path.replace(output / path.name)
    print(
        f"Verified {len(recordings):,} recordings. Excluded {len(indices) - len(recordings)} blank references."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="path to sesscv-f0.jsonl")
    args = parser.parse_args()
    prepare(args.source, Path(__file__).resolve().parent / "data")
