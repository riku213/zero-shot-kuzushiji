from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.two_stage.split_redesign_survey import is_kanji


def mod3_assignments(counts: Counter[str], target: int) -> tuple[list[str], list[str], list[str]]:
    if target <= 0:
        raise ValueError("The test sample target must be positive.")
    kanji = sorted((c for c in counts if is_kanji(c)), key=lambda c: (counts[c], ord(c)))
    known = sorted((c for c in counts if not is_kanji(c)), key=ord)
    validation: list[str] = []
    unseen: list[str] = []
    total = 0
    for index, character in enumerate(kanji):
        if total >= target:
            known.append(character)
        elif index % 3 == 0:
            unseen.append(character)
            total += counts[character]
        elif index % 3 == 1:
            validation.append(character)
        else:
            known.append(character)
    if total < target:
        raise ValueError(f"Only {total} test samples available; target is {target}.")
    return known, validation, unseen


def records_digest(by_character: dict[str, list[dict[str, Any]]], root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted(str(Path(record["image_path"]).relative_to(root)).replace("\\", "/")
                   for records in by_character.values() for record in records)
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image paths in split input.")
    for path in paths:
        digest.update((path + "\n").encode("utf-8"))
    return digest.hexdigest()


def save_snapshot(
    path: Path, by_character: dict[str, list[dict[str, Any]]], root: Path,
    known: list[str], validation: list[str], unseen: list[str],
    splits: dict[str, list[dict[str, Any]]], seed: int, ratio: float, target: int,
) -> None:
    payload = {
        "version": 1, "seed": seed, "ratio": ratio, "target": target,
        "dataset_sha256": records_digest(by_character, root),
        "counts": {c: len(rows) for c, rows in by_character.items()},
        "known": known, "validation": validation, "unseen": unseen,
        "test_seen": sorted(str(Path(r["image_path"]).relative_to(root)).replace("\\", "/")
                            for r in splits["test_seen"]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)


def load_snapshot(
    path: Path, by_character: dict[str, list[dict[str, Any]]], root: Path,
    seed: int, ratio: float, target: int,
) -> tuple[list[str], list[str], list[str], dict[str, list[dict[str, Any]]]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if (payload["version"], payload["seed"], payload["ratio"], payload["target"]) != (1, seed, ratio, target):
        raise ValueError(f"Split snapshot settings differ: {path}")
    if payload["counts"] != {c: len(rows) for c, rows in by_character.items()}:
        raise ValueError(f"Split snapshot class counts differ: {path}")
    if payload["dataset_sha256"] != records_digest(by_character, root):
        raise ValueError(f"Split snapshot image paths differ: {path}")
    known, validation, unseen = (payload[name] for name in ("known", "validation", "unseen"))
    all_classes = known + validation + unseen
    if len(all_classes) != len(set(all_classes)) or set(all_classes) != set(by_character):
        raise ValueError(f"Invalid class assignments in {path}")
    seen = set(payload["test_seen"])
    if len(seen) != len(payload["test_seen"]):
        raise ValueError(f"Duplicate held-out image in {path}")
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": [], "test_seen": []}
    found: set[str] = set()
    for character in known:
        for record in sorted(by_character[character], key=lambda item: item["image_path"]):
            relative = str(Path(record["image_path"]).relative_to(root)).replace("\\", "/")
            group = "test_seen" if relative in seen else "train"
            splits[group].append(record)
            if group == "test_seen":
                found.add(relative)
    if seen != found:
        raise ValueError(f"Invalid held-out image assignments in {path}")
    for group, chars in (("validation", validation), ("test", unseen)):
        splits[group] = [record for character in chars for record in by_character[character]]
    return known, validation, unseen, splits
