from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from src.two_stage.evaluate import (
    CLASS_COMPONENT_FIELDS,
    PER_CLASS_ACCURACY_FIELDS,
    _e2e_metric_pack,
    _metric_pack,
    _position_metrics,
    _stage1_matches,
    _stratified_metrics,
    build_class_components_rows,
    build_per_class_accuracy_rows,
    evaluate_end_to_end,
    evaluate_oracle,
    evaluate_stage1_checkpoint,
    write_csv,
)
from src.two_stage.pipeline.reconstruct import SLOT


def recognition_paths(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = [row for row in rows if row["character_correct"]]
    direct = [
        row for row in correct
        if row["predicted_skeleton"] == [SLOT] and row["predicted_components"] == [row["char"]]
    ]
    direct_paths = {row["image_path"] for row in direct}
    dictionary = [row for row in correct if row["image_path"] not in direct_paths and row["dictionary_hit"]]
    if len(direct) + len(dictionary) != len(correct):
        raise ValueError("A correct recognition has neither a direct nor a dictionary path.")
    return {
        "correct": len(correct), "direct_correct": len(direct), "dictionary_hit_correct": len(dictionary),
        "direct_share": 100 * len(direct) / len(correct) if correct else None,
        "dictionary_hit_share": 100 * len(dictionary) / len(correct) if correct else None,
        "definition": "Direct single-character recognition takes precedence over dictionary hits.",
    }


def _group_metrics(
    rows: list[dict[str, Any]], e2e_rows: list[dict[str, Any]],
    predictions: dict[str, list[str]], training: list[dict[str, Any]],
) -> dict[str, Any]:
    paths = {row["image_path"] for row in rows}
    e2e = [row for row in e2e_rows if row["image_path"] in paths]
    if len(e2e) != len(rows) or any(row["image_path"] not in predictions for row in rows):
        raise ValueError("Missing or duplicate prediction rows in evaluation group.")
    if not rows:
        return {
            "samples": 0, "classes": 0, "stage1.skeleton_accuracy": None,
            "stage2.slot_accuracy": None, "char.accuracy_oracle": None, "char.accuracy_e2e": None,
            "recognition_paths": recognition_paths([]),
            "component_novelty": {
                name: {"samples": 0, "classes": 0, "stage1.skeleton_accuracy": None,
                       "stage2.slot_accuracy": None, "char.accuracy_oracle": None, "char.accuracy_e2e": None}
                for name in ("all_known", "partial_unseen", "all_unseen")
            },
            "strata": {}, "position": {},
        }
    training_components = {part for record in training for part in record["components"]}
    novelty_groups: dict[str, list[dict[str, Any]]] = {
        "all_known": [], "partial_unseen": [], "all_unseen": [],
    }
    for row in rows:
        known = [part in training_components for part in row["components"]]
        if not known:
            raise ValueError(f"Missing components for {row['char']!r}.")
        novelty = "all_known" if all(known) else "partial_unseen" if any(known) else "all_unseen"
        novelty_groups[novelty].append(row)
    novelty_metrics = {}
    for novelty, selected in novelty_groups.items():
        selected_paths = {row["image_path"] for row in selected}
        selected_e2e = [row for row in e2e if row["image_path"] in selected_paths]
        novelty_metrics[novelty] = (
            {
                **_metric_pack(selected), **_e2e_metric_pack(selected_e2e),
                "stage1.skeleton_accuracy": 100 * sum(
                    _stage1_matches(row, predictions) for row in selected
                ) / len(selected),
            }
            if selected else {"samples": 0, "classes": 0, "stage1.skeleton_accuracy": None,
                              "stage2.slot_accuracy": None, "char.accuracy_oracle": None,
                              "char.accuracy_e2e": None}
        )
    return {
        **_metric_pack(rows), **_e2e_metric_pack(e2e),
        "stage1.skeleton_accuracy": 100 * sum(
            _stage1_matches(row, predictions) for row in rows
        ) / len(rows),
        "recognition_paths": recognition_paths(e2e),
        "component_novelty": novelty_metrics,
        "strata": _stratified_metrics(rows, e2e, predictions, training),
        "position": _position_metrics(rows, e2e, training),
    }


def _summarize(
    rows: list[dict[str, Any]], e2e: list[dict[str, Any]],
    predictions: dict[str, list[str]], training: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        group: _group_metrics(selected, e2e, predictions, training)
        for group, selected in {
            "all": rows,
            "kanji": [row for row in rows if row["has_ids"]],
            "kana_symbol": [row for row in rows if not row["has_ids"]],
        }.items()
    }


def _write_class_reports(
    directory: Path, rows: list[dict[str, Any]], e2e: list[dict[str, Any]],
    predictions: dict[str, list[str]], training: list[dict[str, Any]],
    include_non_kanji: bool = False,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fields = [*PER_CLASS_ACCURACY_FIELDS, *(["train_samples_after_holdout"] if include_non_kanji else [])]
    write_csv(directory / "per_class_accuracy.csv", fields,
              build_per_class_accuracy_rows(rows, e2e, predictions, training, include_non_kanji))
    write_csv(directory / "class_components.csv", CLASS_COMPONENT_FIELDS,
              build_class_components_rows(rows, training))


def evaluate_frequency_documents(
    model: Any, stage1_path: Path, splits: dict[str, list[dict[str, Any]]], reverse_index: Any,
    vocabularies: dict[str, Any], config: dict[str, Any], device: torch.device, summary: dict[str, Any],
    unseen_rows: list[dict[str, Any]], unseen_e2e: list[dict[str, Any]], unseen_predictions: dict[str, list[str]],
    seen_rows: list[dict[str, Any]], seen_e2e: list[dict[str, Any]], seen_predictions: dict[str, list[str]],
    output_dir: Path,
) -> dict[str, Any]:
    training = splits["train"]
    result: dict[str, Any] = {
        "matching_rule": "assembled IDS exactly equals the target class IDS",
        "class_identity": "original Unicode class; multiple classes can share the same target IDS",
        "main": {
            "test_seen": _summarize(seen_rows, seen_e2e, seen_predictions, training),
            "unseen": _summarize(unseen_rows, unseen_e2e, unseen_predictions, training),
        },
        "documents": {},
    }
    _write_class_reports(output_dir / "seen", seen_rows, seen_e2e, seen_predictions, training,
                         bool(config.get("evaluation", {}).get("seen_include_all_classes", False)))
    known = {record["char"] for record in training}
    for doc in summary["new_split"]["excluded_documents"]:
        records = splits[f"document_{doc}"]
        _, rows = evaluate_oracle(
            model, records, reverse_index, vocabularies["input_vocab"], vocabularies["component_vocab"],
            int(config["data"]["image_size"]), device, compare_ids=True,
        )
        _, predictions = evaluate_stage1_checkpoint(
            stage1_path, records, int(config["data"]["image_size"]), device,
            model.skeleton_position_embedding.shape[1],
        )
        e2e = evaluate_end_to_end(
            model, records, predictions, reverse_index, vocabularies["input_vocab"],
            vocabularies["component_vocab"], int(config["data"]["image_size"]), device, compare_ids=True,
        )
        unique = set(summary["new_split"]["document_unique_characters"][doc])
        groups = {
            "known": [row for row in rows if row["char"] in known],
            "unseen": [row for row in rows if row["char"] not in known and row["char"] not in unique],
            "document_only": [row for row in rows if row["char"] in unique],
        }
        result["documents"][doc] = {
            "group_definition": "document_only occurs in this document alone; unseen includes validation classes",
            **{name: _summarize(group, e2e, predictions, training) for name, group in groups.items()},
        }
        _write_class_reports(output_dir / f"document_{doc}", rows, e2e, predictions, training)
    return result
