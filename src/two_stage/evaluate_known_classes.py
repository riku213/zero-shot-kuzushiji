from __future__ import annotations

import argparse
import copy
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from src.two_stage.evaluate import (
    CLASS_COMPONENT_FIELDS, _e2e_metric_pack, _metric_pack, build_class_components_rows,
    evaluate_end_to_end, evaluate_oracle, evaluate_stage1_checkpoint, load_stage2_checkpoint, write_csv,
)
from src.two_stage.experiment import load_config, prepare_data, resolve_path, set_seed, write_json
from src.two_stage.pipeline.reconstruct import SLOT
from src.two_stage.reference_split import verify_checkpoint_config


FIELDS = [
    "character", "codepoint", "character_type", "is_kanji", "train_samples_after_holdout",
    "test_seen_samples", "stage1.skeleton_accuracy", "stage2.slot_accuracy",
    "char.accuracy_oracle", "char.accuracy_e2e", "direct_correct_count",
]


def class_rows(
    rows: list[dict[str, Any]], e2e: list[dict[str, Any]],
    predictions: dict[str, list[str]], training: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    counts = Counter(record["char"] for record in training)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_path = {row["image_path"]: row for row in e2e}
    if len(by_path) != len(e2e) or len(rows) != len(e2e):
        raise ValueError("Duplicate or missing end-to-end predictions.")
    for row in rows:
        grouped[row["char"]].append(row)
    result = []
    for char, selected in sorted(grouped.items(), key=lambda pair: ord(pair[0])):
        is_kanji = bool(selected[0]["has_ids"])
        name = unicodedata.name(char, "")
        kind = "kanji" if is_kanji else "kana" if "HIRAGANA" in name or "KATAKANA" in name else "symbol"
        selected_e2e = [by_path[row["image_path"]] for row in selected]
        result.append({
            "character": char, "codepoint": f"U+{ord(char):04X}", "character_type": kind,
            "is_kanji": is_kanji, "train_samples_after_holdout": counts[char],
            "test_seen_samples": len(selected),
            "stage1.skeleton_accuracy": 100 * sum(
                predictions[row["image_path"]] == row["skeleton"] for row in selected
            ) / len(selected),
            "stage2.slot_accuracy": _metric_pack(selected)["stage2.slot_accuracy"],
            "char.accuracy_oracle": _metric_pack(selected)["char.accuracy_oracle"],
            "char.accuracy_e2e": _e2e_metric_pack(selected_e2e)["char.accuracy_e2e"],
            "direct_correct_count": sum(
                row["character_correct"] and row["predicted_skeleton"] == [SLOT]
                and row["predicted_components"] == [char] for row in selected_e2e
            ),
        })
    return result


def run_condition(config_path: Path, output: Path, device: torch.device, fingerprint: Path) -> None:
    config = copy.deepcopy(load_config(config_path))
    reference = resolve_path(config["experiment"]["output_dir"])
    stage1, stage2 = reference / "stage1" / "best.pt", reference / "stage2" / "best.pt"
    for path in (stage1, stage2, reference / "split_manifest.json", reference / "summary.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Required reference file not found: {path}")
    config["experiment"].update({
        "output_dir": str(output), "reference_split_dir": str(reference),
        "split_fingerprint_file": str(fingerprint),
    })
    set_seed(int(config["experiment"]["seed"]))
    splits, reverse, summary = prepare_data(config)
    model, vocab = load_stage2_checkpoint(stage2, device)
    image_size = int(config["data"]["image_size"])
    _, rows = evaluate_oracle(model, splits["test_seen"], reverse, vocab["input_vocab"],
                              vocab["component_vocab"], image_size, device, compare_ids=True)
    _, predictions = evaluate_stage1_checkpoint(
        stage1, splits["test_seen"], image_size, device, model.skeleton_position_embedding.shape[1])
    e2e = evaluate_end_to_end(model, splits["test_seen"], predictions, reverse, vocab["input_vocab"],
                              vocab["component_vocab"], image_size, device, compare_ids=True)
    write_csv(output / "per_class_accuracy_known.csv", FIELDS, class_rows(rows, e2e, predictions, splits["train"]))
    component_rows = build_class_components_rows([{**row, "has_ids": True} for row in rows], splits["train"])
    write_csv(output / "class_components_known.csv", CLASS_COMPONENT_FIELDS, component_rows)
    kanji = [row for row in rows if row["has_ids"]]
    kanji_e2e = [row for row in e2e if row["has_ids"]]
    metrics = {**_metric_pack(kanji), **_e2e_metric_pack(kanji_e2e),
               "stage1.skeleton_accuracy": 100 * sum(
                   predictions[row["image_path"]] == row["skeleton"] for row in kanji
               ) / len(kanji)}
    original = json.loads((reference / "summary.json").read_text(encoding="utf-8"))
    baseline = original["metrics"]["frequency_document"]["main"]["test_seen"]["kanji"]
    keys = ("samples", "classes", "stage1.skeleton_accuracy", "stage2.slot_accuracy",
            "char.accuracy_oracle", "char.accuracy_e2e")
    comparison = {key: {"actual": metrics[key], "reference": baseline[key],
                        "exact_match": metrics[key] == baseline[key]} for key in keys}
    write_json(output / "summary.json", {
        "checkpoints": {"stage1": str(stage1), "stage2": str(stage2)},
        "data": summary, "known_kanji": metrics, "reference_comparison": comparison,
        "comparison_matches": all(value["exact_match"] for value in comparison.values()),
        "train_samples_definition": "After test_seen holdout.",
    })
    if not all(value["exact_match"] for value in comparison.values()):
        print(f"WARNING: Known-class metrics differ from {reference}; see {output / 'summary.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate F1 and F2 known classes without training.")
    parser.add_argument("--config-f1", type=Path, required=True)
    parser.add_argument("--config-f2", type=Path, required=True)
    parser.add_argument("--output-f1", type=Path, required=True)
    parser.add_argument("--output-f2", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    outputs = [args.output_f1.resolve(), args.output_f2.resolve()]
    if outputs[0] == outputs[1] or outputs[0] in outputs[1].parents or outputs[1] in outputs[0].parents:
        raise ValueError("Known-class output directories must be separate.")
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    for config in (args.config_f1, args.config_f2):
        settings = load_config(config.resolve())
        reference = resolve_path(settings["experiment"]["output_dir"])
        if any(output == reference or output in reference.parents or reference in output.parents
               for output in outputs):
            raise ValueError(f"Known-class output must not overlap a reference experiment: {reference}")
        for path in (reference / "stage1" / "best.pt", reference / "stage2" / "best.pt",
                     reference / "split_manifest.json", reference / "summary.json"):
            if not path.is_file():
                raise FileNotFoundError(f"Required reference file not found: {path}")
        verify_checkpoint_config(reference / "stage1" / "best.pt", settings)
        verify_checkpoint_config(reference / "stage2" / "best.pt", settings)
    for config, output in zip((args.config_f1, args.config_f2), outputs):
        output.mkdir(parents=True, exist_ok=False)
        run_condition(config.resolve(), output, torch.device(args.device), outputs[0] / "split_fingerprint.json")


if __name__ == "__main__":
    main()
