from __future__ import annotations

import json
from pathlib import Path


def load_bilingual_labels(path: str | Path) -> dict[str, str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    return {english: values[1] for english, values in rows.items()}


def token_matches_class(token: str, class_name: str, en_to_cn: dict[str, str]) -> bool:
    token = token.lower().strip().lstrip("Ġ▁ ")
    class_name = class_name.lower().strip()
    if not token or not class_name:
        return False
    if token == class_name or token.startswith(class_name):
        return True
    if len(token) >= 2 and len(token) < len(class_name) and class_name.startswith(token):
        return True
    if len(token) >= 3 and class_name in token:
        return True
    chinese = en_to_cn.get(class_name, "").lower()
    if chinese and (token == chinese or chinese in token or token in chinese):
        return True
    return False


def topk_matches_class(tokens: list[str], class_name: str, en_to_cn: dict[str, str]) -> bool:
    return any(token_matches_class(token, class_name, en_to_cn) for token in tokens)

