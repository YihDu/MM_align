from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Any


def write_jsonl(rows: Iterable[Mapping[str, Any]], path: str | Path, mode: str = "w") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def merge_jsonl(rank_files: Iterable[Path], output_path: str | Path, delete_sources: bool = False) -> int:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for rank_file in sorted(rank_files):
            with rank_file.open("r", encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        output.write(line)
                        count += 1
    if delete_sources:
        for rank_file in rank_files:
            rank_file.unlink(missing_ok=True)
    return count

