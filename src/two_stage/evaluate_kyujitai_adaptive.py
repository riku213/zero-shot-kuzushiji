from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

from src.two_stage.evaluate import (
    CLASS_COMPONENT_FIELDS, DEPTH_BUCKETS, PER_CLASS_ACCURACY_FIELDS, _e2e_metric_pack,
    _metric_pack, _position_metrics, _stratified_metrics, build_class_components_rows,
    build_component_frequency_rows, build_labnote_payload, build_per_class_accuracy_rows,
    evaluate_end_to_end, evaluate_oracle,
    load_stage1_checkpoint, load_stage2_checkpoint, write_csv,
)
from src.two_stage.experiment import (
    git_metadata, load_config, prepare_data, resolve_path, set_seed, write_json, write_split_manifest,
)
from src.two_stage.kyujitai_adaptive import (
    checkpoint_digest, fixed_teacher_records, load_fixed_train_records, predict_skeletons,
)
from src.two_stage.new_split_evaluation import _summarize


CONFIDENCE_FIELDS = [
    "image_path", "character", "teacher_choice", "slot_index", "slot_position",
    "predicted_component", "predicted_probability", "target_component",
    "target_probability", "target_rank", "correct",
]


def _stage1_summary(
    rows: list[dict[str, Any]], records: list[dict[str, Any]], vocabulary: dict[str, int],
) -> dict[str, Any]:
    def pack(selected: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "samples": len(selected),
            "stage1.skeleton_accuracy": 100 * sum(row["stage1_correct"] for row in selected) / max(1, len(selected)),
        }

    kanji = [row for row in rows if row["has_ids"]]
    root_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in kanji:
        root_groups[row["skeleton"][0]].append(row)
    unseen = sum(
        all(json.dumps(record[f"{variant}_form"]["skeleton"], ensure_ascii=False) not in vocabulary
            for variant in ("old", "new"))
        for record in records
    )
    return {
        **pack(rows),
        "stage1.kanji.skeleton_accuracy": pack(kanji)["stage1.skeleton_accuracy"],
        "unseen_skeleton_samples": unseen,
        "by_depth": {
            name: pack([row for row in rows if predicate(row["depth"])])
            for name, predicate in DEPTH_BUCKETS.items()
        },
        "kanji_by_depth": {
            name: pack([row for row in kanji if predicate(row["depth"])])
            for name, predicate in DEPTH_BUCKETS.items()
        },
        "kanji_by_root_operator": {name: pack(group) for name, group in root_groups.items()},
    }


def _reports(
    directory: Path, rows: list[dict[str, Any]], e2e: list[dict[str, Any]],
    predictions: dict[str, list[str]], training: list[dict[str, Any]],
    include_non_kanji: bool = False,
) -> None:
    class_rows = build_per_class_accuracy_rows(rows, e2e, predictions, training, include_non_kanji)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    e2e_by_path = {row["image_path"]: row for row in e2e}
    for row in rows:
        grouped[row["char"]].append(row)
    for entry in class_rows:
        selected = grouped[entry["character"]]
        entry["char.accuracy_oracle_old_only"] = (
            100 * sum(row["old_character_correct"] for row in selected) / len(selected)
        )
        entry["char.accuracy_e2e_old_only"] = (
            100 * sum(e2e_by_path[row["image_path"]]["old_character_correct"] for row in selected) / len(selected)
        )
        if len({row["teacher_variant"] for row in selected}) > 1:
            for field in ("depth", "component_novelty", "position_novelty", "num_components",
                          "min_component_freq", "mean_component_freq", "unseen_component_count",
                          "position_novel_slot_count", "components_detail"):
                entry[field] = "mixed"
    write_csv(directory / "per_class_accuracy.csv",
              [*PER_CLASS_ACCURACY_FIELDS, *(["train_samples_after_holdout"] if include_non_kanji else []),
               "char.accuracy_oracle_old_only", "char.accuracy_e2e_old_only"],
              class_rows)
    write_csv(directory / "class_components.csv", [*CLASS_COMPONENT_FIELDS, "teacher_variant"],
              build_class_components_rows(rows, training))


def _root_metrics(rows: list[dict[str, Any]], e2e: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    e2e_by_path = {row["image_path"]: row for row in e2e}
    for row in rows:
        if row["has_ids"]:
            groups[row["skeleton"][0]].append(row)
    return {
        root: {**_metric_pack(group), **_e2e_metric_pack([e2e_by_path[row["image_path"]] for row in group])}
        for root, group in groups.items()
    }


def _append_numeric_metrics(payload: dict[str, Any], value: Any, prefix: str = "adaptive") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            safe = "".join(c if c.isascii() and (c.isalnum() or c in "._-/") else f"U{ord(c):04X}"
                           for c in str(key))
            _append_numeric_metrics(payload, child, f"{prefix}.{safe}")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        leaf = prefix.rsplit(".", 1)[-1]
        payload["metrics"].append({
            "key": prefix, "value": round(value, 2),
            "unit": "count" if (
                leaf in {"samples", "classes", "slots", "correct"}
                or leaf.endswith("_correct") or leaf.endswith("_samples")
            ) else "%",
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed-teacher kyujitai adaptation.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    if not config["experiment"].get("kyujitai_adaptive", False):
        raise ValueError("This evaluator requires experiment.kyujitai_adaptive.")
    set_seed(int(config["experiment"]["seed"]))
    splits, reverse_index, data_summary = prepare_data(config)
    output = resolve_path(config["experiment"]["output_dir"])
    write_split_manifest(output / "split_manifest.json", splits, int(config["experiment"]["seed"]),
                         str(config["experiment"]["split"]))
    stage1_path, stage2_path = output / "stage1" / "best.pt", output / "stage2" / "best.pt"
    audit_path = output / "stage2" / "teacher_counts.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if checkpoint_digest(stage1_path) != audit["stage1_checkpoint_sha256"]:
        raise ValueError("Stage 1 checkpoint differs from the one used to fix Stage 2 teachers.")
    training = load_fixed_train_records(output / "stage2" / "teacher_assignments.csv", splits["train"])
    device = torch.device(args.device)
    stage1_model, stage1_vocab = load_stage1_checkpoint(stage1_path, int(config["data"]["image_size"]), device)
    stage2_model, vocabulary = load_stage2_checkpoint(stage2_path, device)
    if max(map(len, stage1_vocab["id_to_skeleton"].values())) > stage2_model.skeleton_position_embedding.shape[1]:
        raise ValueError("A Stage 1 skeleton exceeds the Stage 2 maximum length.")
    counts = dict(audit["splits"])
    metrics: dict[str, Any] = {}
    frequency: dict[str, Any] = {
        "matching_rule": "teacher skeleton; reconstructed IDS matches either new or old form",
        "old_only_rule": "reconstructed IDS matches the old form",
        "strata_rule": "depth, novelty and operator use the fixed teacher IDS",
        "main": {}, "documents": {},
    }
    known = {record["char"] for record in training}
    unseen_rows: list[dict[str, Any]] = []
    unseen_e2e: list[dict[str, Any]] = []
    split_names = ["test", "test_seen", *(f"document_{doc}" for doc in data_summary["new_split"]["excluded_documents"])]
    for split_name in split_names:
        records = splits[split_name]
        predictions = predict_skeletons(
            stage1_model, stage1_vocab["id_to_skeleton"], records,
            int(config["data"]["image_size"]), int(config["stage1"]["batch_size"]),
            int(config["data"]["num_workers"]), device,
        )
        fixed, counts[split_name] = fixed_teacher_records(records, predictions)
        confidence: list[dict[str, Any]] = []
        oracle_metrics, rows = evaluate_oracle(
            stage2_model, fixed, reverse_index, vocabulary["input_vocab"], vocabulary["component_vocab"],
            int(config["data"]["image_size"]), device, compare_ids=True, adaptive=True,
            confidence_rows=confidence,
        )
        e2e = evaluate_end_to_end(
            stage2_model, fixed, predictions, reverse_index, vocabulary["input_vocab"],
            vocabulary["component_vocab"], int(config["data"]["image_size"]), device,
            compare_ids=True, adaptive=True,
        )
        for record, row in zip(fixed, rows):
            prediction = predictions[record["image_path"]]
            row["stage1_correct"] = prediction in (record["old_form"]["skeleton"], record["new_form"]["skeleton"])
        directory = output if split_name == "test" else output / ("seen" if split_name == "test_seen" else split_name)
        _reports(directory, rows, e2e, predictions, training,
                 split_name == "test_seen" and bool(config.get("evaluation", {}).get("seen_include_all_classes", False)))
        write_csv(directory / "slot_confidence.csv", CONFIDENCE_FIELDS, confidence)
        groups = _summarize(rows, e2e, predictions, training)
        groups["all"]["by_root_operator"] = _root_metrics(rows, e2e)
        if split_name == "test":
            unseen_rows, unseen_e2e = rows, e2e
            metrics.update(oracle_metrics)
            metrics["stage1"] = _stage1_summary(rows, fixed, stage1_vocab["skeleton_to_id"])
            metrics["end_to_end"] = _e2e_metric_pack(e2e)
            metrics["strata"] = _stratified_metrics(rows, e2e, predictions, training)
            metrics["position"] = _position_metrics(rows, e2e, training)
            component_rows, bands = build_component_frequency_rows(rows, training)
            metrics["component_frequency"] = {"bands": bands}
            write_csv(output / "component_frequencies.csv",
                      ["component", "train_sample_count", "unseen_test_class_count"], component_rows)
            frequency["main"]["unseen"] = groups
        elif split_name == "test_seen":
            frequency["main"]["test_seen"] = groups
            seen_kanji = [row for row in rows if row["has_ids"]]
            e2e_by_path = {row["image_path"]: row for row in e2e}
            seen_groups = {
                "kanji": seen_kanji, "kana": [row for row in rows if not row["has_ids"]],
                **{name: [row for row in seen_kanji if predicate(row["depth"])]
                   for name, predicate in DEPTH_BUCKETS.items()},
            }
            metrics["seen_character"] = {
                name: {
                    **_metric_pack(group), **_e2e_metric_pack([e2e_by_path[row["image_path"]] for row in group]),
                    "stage1.skeleton_accuracy": (
                        100 * sum(row["stage1_correct"] for row in group) / max(1, len(group))
                    ),
                }
                for name, group in seen_groups.items()
            }
            gzsl_rows = seen_kanji + [row for row in unseen_rows if row["has_ids"]]
            gzsl_e2e = [row for row in e2e if row["has_ids"]] + [row for row in unseen_e2e if row["has_ids"]]
            metrics["gzsl"] = {"kanji": {
                **_metric_pack(gzsl_rows), **_e2e_metric_pack(gzsl_e2e),
                "stage1.skeleton_accuracy": (
                    100 * sum(row["stage1_correct"] for row in gzsl_rows) / max(1, len(gzsl_rows))
                ),
            }}
            metrics["recognition_paths"] = {
                "unseen_character": frequency["main"]["unseen"]["kanji"]["recognition_paths"],
                "seen_character": groups["kanji"]["recognition_paths"],
            }
        else:
            doc = split_name.removeprefix("document_")
            unique = set(data_summary["new_split"]["document_unique_characters"][doc])
            categories = {
                "known": [row for row in rows if row["char"] in known],
                "unseen": [row for row in rows if row["char"] not in known and row["char"] not in unique],
                "document_only": [row for row in rows if row["char"] in unique],
            }
            frequency["documents"][doc] = {}
            for name, selected in categories.items():
                summary = _summarize(selected, e2e, predictions, training)
                selected_paths = {row["image_path"] for row in selected}
                summary["all"]["by_root_operator"] = _root_metrics(
                    selected, [row for row in e2e if row["image_path"] in selected_paths]
                )
                frequency["documents"][doc][name] = summary
    metrics["frequency_document"] = frequency
    write_json(output / "stage2" / "teacher_counts.json", {
        "stage1_checkpoint_sha256": audit["stage1_checkpoint_sha256"], "splits": counts,
    })
    payload = build_labnote_payload(
        config, metrics, str(config["tracking"]["result_id"]), stage2_path, data_summary, stage1_path
    )
    payload["conditions"]["kyujitai_adaptive"] = True
    _append_numeric_metrics(payload, metrics)
    keys = [entry["key"] for entry in payload["metrics"]]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate adaptive result metrics.")
    result_path = resolve_path(config["tracking"]["result_yaml"])
    result_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_json(output / "summary.json", {
        "git": git_metadata(), "data": data_summary, "metrics": metrics, "teacher_counts": counts,
    })
    write_json(output / "evaluation.json", {"data": data_summary, "metrics": metrics})
    print(f"labnote result YAML: {result_path}")


if __name__ == "__main__":
    main()
