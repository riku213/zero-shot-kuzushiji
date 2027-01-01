from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.two_stage.data.pipeline import ImageRecordDataset, load_eligible_leaves
from src.two_stage.experiment import (
    DEFAULT_CONFIG,
    git_metadata,
    load_config,
    prepare_data,
    set_seed,
    start_wandb,
    write_split_manifest,
    write_json,
)
from src.two_stage.models.stage1_classifier import Stage1SkeletonClassifier
from src.two_stage.models.stage1_generator import GENERATOR_TOKENS, build_stage1_generator
from src.two_stage.models.stage2_filler import Stage2SlotFiller
from src.two_stage.pipeline.reconstruct import SLOT, reconstruct
from src.two_stage.region_bias import skeleton_slot_regions


DEPTH_BUCKETS = {
    "depth0": lambda depth: depth == 0,
    "depth1": lambda depth: depth == 1,
    "depth2plus": lambda depth: depth >= 2,
}
STAGE2_METRIC_KEYS = (
    "stage2.slot_accuracy",
    "stage2.slot_exact_match",
    "char.accuracy_oracle",
    "dict.hit_rate",
)
PER_CLASS_ACCURACY_FIELDS = [
    "character", "codepoint", "samples", "depth", "component_novelty",
    "position_novelty", "stage1.skeleton_accuracy", "stage2.slot_accuracy",
    "char.accuracy_oracle", "char.accuracy_e2e", "num_components",
    "min_component_freq", "mean_component_freq", "unseen_component_count",
    "position_novel_slot_count", "components_detail",
]
CLASS_COMPONENT_FIELDS = [
    "character", "codepoint", "slot_index", "position_key", "component",
    "train_sample_count", "frequency_band", "position_label", "slot_accuracy",
]


def evaluation_strata(record: dict[str, Any], training_components: set[str]) -> set[str]:
    """Return the headline and mutually exclusive v4 strata for one record."""
    if not record.get("has_ids", False):
        return {"kana"}

    strata = {"kanji"}
    depth = int(record["depth"])
    components = list(record["components"])
    known = [component in training_components for component in components]
    if depth == 0:
        terminal = components[0] if record.get("ids_exact_comparison") and components else record["char"]
        strata.add("depth0_kanji_seen" if terminal in training_components else "depth0_kanji_unseen")
    elif depth == 1 or depth >= 2:
        depth_prefix = "depth1" if depth == 1 else "depth2plus"
        if known and all(known):
            novelty = "all_known"
        elif known and any(known):
            novelty = "partial_unseen"
        else:
            novelty = "all_unseen"
        strata.add(f"{depth_prefix}_{novelty}")
    return strata


def classify_slot_positions(
    components: list[str], slot_positions: list[str],
    training_components: set[str], training_positions: set[tuple[str, str]],
) -> list[str]:
    if len(components) != len(slot_positions):
        raise ValueError("Every component must have exactly one slot position key.")
    labels = []
    for component, position in zip(components, slot_positions):
        if component not in training_components:
            labels.append("component_unknown")
        elif (component, position) in training_positions:
            labels.append("position_known")
        else:
            labels.append("position_novel")
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate oracle skeleton and slot-filling checkpoints.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage1-checkpoint", type=Path, default=None)
    parser.add_argument("--stage2-checkpoint", type=Path, default=None)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _metric_pack(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    slots = sum(row["slot_count"] for row in rows)
    count = len(rows)
    result = {
        "samples": count,
        "classes": len({row["char"] for row in rows}),
        "stage2.slot_accuracy": 100.0 * sum(row["correct_slots"] for row in rows) / max(1, slots),
        "stage2.slot_exact_match": 100.0 * sum(row["slot_exact"] for row in rows) / max(1, count),
        "char.accuracy_oracle": 100.0 * sum(row["character_correct"] for row in rows) / max(1, count),
        "dict.hit_rate": 100.0 * sum(row["dictionary_hit"] for row in rows) / max(1, count),
    }
    if rows and "old_character_correct" in rows[0]:
        result["char.accuracy_oracle_old_only"] = (
            100.0 * sum(row["old_character_correct"] for row in rows) / count
        )
    return result


def _e2e_metric_pack(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    count = len(rows)
    result = {
        "samples": count,
        "classes": len({row["char"] for row in rows}),
        "char.accuracy_e2e": 100.0 * sum(row["character_correct"] for row in rows) / max(1, count),
        "dict.hit_rate_e2e": 100.0 * sum(row["dictionary_hit"] for row in rows) / max(1, count),
    }
    if rows and "old_character_correct" in rows[0]:
        result["char.accuracy_e2e_old_only"] = (
            100.0 * sum(row["old_character_correct"] for row in rows) / count
        )
    return result


def _recognition_path_metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    correct = [row for row in rows if row["has_ids"] and row["character_correct"]]
    dictionary = sum(bool(row["dictionary_hit"]) for row in correct)
    direct = sum(
        row["predicted_skeleton"] == [SLOT] and row["predicted_components"] == [row["char"]]
        for row in correct
    )
    return {
        "correct": len(correct),
        "dictionary_hit_correct": dictionary,
        "direct_correct": direct,
        "dictionary_hit_share": 100.0 * dictionary / max(1, len(correct)),
        "direct_share": 100.0 * direct / max(1, len(correct)),
    }


def _predict_components(
    model: Stage2SlotFiller,
    image: torch.Tensor,
    skeleton: list[str],
    input_vocab: dict[str, int],
    component_names: list[str],
    device: torch.device,
    targets: list[str] | None = None,
    confidence: list[dict[str, Any]] | None = None,
    target_vocab: dict[str, int] | None = None,
) -> list[str]:
    state = list(skeleton)
    slot_positions = [index for index, token in enumerate(state) if token == SLOT]
    regions = (
        skeleton_slot_regions(skeleton)
        if getattr(model, "input_bias", "none") == "region"
        else []
    )
    if regions and len(regions) != len(slot_positions):
        raise ValueError("Every skeleton slot must have exactly one expected region.")
    predictions: list[str] = []
    for slot_index, position in enumerate(slot_positions):
        state_ids = torch.tensor(
            [[input_vocab[token] for token in state]], dtype=torch.long, device=device
        )
        model_image = image.unsqueeze(0).to(device)
        if regions:
            region = torch.tensor([regions[slot_index]], dtype=torch.float32, device=device)
            logits = model(model_image, state_ids, regions=region)
        else:
            logits = model(model_image, state_ids)
        component_id = int(logits[0, position].argmax(dim=-1))
        predictions.append(component_names[component_id])
        if confidence is not None:
            if targets is None or len(targets) != len(slot_positions):
                raise ValueError("Confidence recording requires one target per skeleton slot.")
            if target_vocab is None or targets[slot_index] not in target_vocab:
                raise ValueError(f"Target component absent from vocabulary: {targets[slot_index]!r}")
            target_id = target_vocab[targets[slot_index]]
            scores = logits[0, position]
            probabilities = scores.softmax(dim=-1)
            confidence.append({
                "slot_index": slot_index,
                "predicted_component": component_names[component_id],
                "predicted_probability": float(probabilities[component_id]),
                "target_component": targets[slot_index],
                "target_probability": float(probabilities[target_id]),
                "target_rank": 1 + int((scores > scores[target_id]).sum()),
                "correct": component_id == target_id,
            })
        state[position] = "<FILLED>"
    return predictions


@torch.no_grad()
def evaluate_oracle(
    model: Stage2SlotFiller,
    records: list[dict[str, Any]],
    reverse_index,
    input_vocab: dict[str, int],
    component_vocab: dict[str, int],
    image_size: int,
    device: torch.device,
    compare_ids: bool = False,
    adaptive: bool = False,
    confidence_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    component_names = [""] * len(component_vocab)
    for name, index in component_vocab.items():
        component_names[index] = name
    loader = DataLoader(ImageRecordDataset(records, image_size), batch_size=1, shuffle=False)
    rows: list[dict[str, Any]] = []
    model.eval()
    for record, batch in zip(records, tqdm(loader, desc="oracle evaluation", leave=False)):
        skeleton = [tokens[0] for tokens in batch["skeleton"]]
        components = [tokens[0] for tokens in batch["components"]]
        slot_confidence: list[dict[str, Any]] | None = [] if confidence_rows is not None else None
        predicted = _predict_components(
            model, batch["image"][0], skeleton, input_vocab, component_names, device,
            targets=components if slot_confidence is not None else None, confidence=slot_confidence,
            target_vocab=component_vocab,
        )
        reconstructed = reconstruct(skeleton, predicted, reverse_index)
        candidate = reconstructed.character
        character = batch["char"][0]
        character_correct = (
            reconstructed.ids == batch["ids_full"][0] if compare_ids
            else character in candidate if isinstance(candidate, list) else candidate == character
        )
        old_correct = reconstructed.ids == record["old_form"]["ids_full"] if adaptive else False
        if adaptive:
            character_correct = old_correct or reconstructed.ids == record["new_form"]["ids_full"]
        if confidence_rows is not None and slot_confidence is not None:
            for slot in slot_confidence:
                confidence_rows.append({
                    "image_path": record["image_path"], "character": character,
                    "teacher_choice": record["teacher_choice"],
                    "slot_position": record["slot_positions"][slot["slot_index"]], **slot,
                })
        rows.append(
            {
                "char": character,
                "codepoint": batch.get("codepoint", [f"U+{ord(character):04X}"])[0],
                "depth": int(batch["depth"][0]),
                "has_ids": bool(batch.get("has_ids", [True])[0]),
                "skeleton": skeleton,
                "components": components,
                "slot_positions": [tokens[0] for tokens in batch["slot_positions"]]
                if batch.get("slot_positions") else ["ROOT:0"] * len(components),
                "slot_count": len(components),
                "correct_slots": sum(left == right for left, right in zip(predicted, components)),
                "slot_exact": predicted == components,
                "character_correct": character_correct,
                "dictionary_hit": reconstructed.dictionary_hit,
                "image_path": batch["image_path"][0],
                "ids": reconstructed.ids,
                "predicted_components": predicted,
                "target_components": components,
                **({"old_character_correct": old_correct, "teacher_choice": record["teacher_choice"],
                    "teacher_variant": record["teacher_variant"]}
                   if adaptive else {}),
                **({"ids_exact_comparison": True} if compare_ids else {}),
            }
        )
    overall = _metric_pack(rows)
    by_depth = {
        bucket: _metric_pack([row for row in rows if predicate(row["depth"])])
        for bucket, predicate in DEPTH_BUCKETS.items()
    }
    by_depth["depth1plus"] = _metric_pack(
        [row for row in rows if row.get("has_ids", False) and int(row["depth"]) >= 1]
    )
    return {"overall": overall, "by_depth": by_depth}, rows


def load_stage2_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = checkpoint["model_config"]
    vocabularies = checkpoint["vocabularies"]
    model = Stage2SlotFiller(
        input_vocabulary_size=len(vocabularies["input_vocab"]),
        component_vocabulary_size=len(vocabularies["component_vocab"]),
        max_skeleton_length=int(model_config["max_skeleton_length"]),
        pad_id=int(model_config["pad_id"]),
        image_size=int(
            model_config.get("image_size", checkpoint["experiment_config"]["data"]["image_size"])
        ),
        patch_size=int(model_config["patch_size"]),
        d_model=int(model_config["d_model"]),
        encoder_layers=int(model_config["encoder_layers"]),
        decoder_layers=int(model_config["decoder_layers"]),
        attention_heads=int(model_config["attention_heads"]),
        feedforward_dim=int(model_config["feedforward_dim"]),
        dropout=float(model_config["dropout"]),
        pretrained=bool(model_config["pretrained"]),
        encoder=str(model_config.get("encoder", "vit")),
        encoder_feature_layer=str(model_config.get("encoder_feature_layer", "layer3")),
        input_bias=str(model_config.get("input_bias", "none")),
        input_bias_margin=float(model_config.get("input_bias_margin", 0.1)),
        input_bias_resize=str(model_config.get("input_bias_resize", "stretch")),
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), vocabularies


def load_stage1_checkpoint(
    path: Path, image_size: int, device: torch.device,
    stage2_max_skeleton_length: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    vocabularies = checkpoint["vocabularies"]
    model_config = checkpoint["model_config"]
    generator = model_config.get("model_type", "classifier") == "generator"
    if model_config.get("model_type", "classifier") not in {"classifier", "generator"}:
        raise ValueError("Unsupported Stage 1 checkpoint model_type.")
    if generator and vocabularies.get("generator_tokens") != GENERATOR_TOKENS:
        raise ValueError("Stage 1 generator checkpoint vocabulary does not match the current vocabulary.")
    if generator and stage2_max_skeleton_length is not None and int(model_config["max_skeleton_length"]) > stage2_max_skeleton_length:
        raise ValueError("Stage 1 generator max_skeleton_length exceeds the Stage 2 checkpoint limit.")
    model = (build_stage1_generator(model_config, image_size) if generator else Stage1SkeletonClassifier(
        len(vocabularies["skeleton_to_id"]),
        encoder=str(model_config.get("encoder", "resnet18")),
        pretrained=bool(model_config.get("pretrained", True)),
        encoder_feature_layer=str(model_config.get("encoder_feature_layer", "layer4")),
        dropout=float(model_config["dropout"]),
        image_size=image_size,
        encoder_patch_size=int(model_config.get("encoder_patch_size", 16)),
        encoder_hidden_dim=int(model_config.get("encoder_hidden_dim", 768)),
        encoder_layers=int(model_config.get("encoder_layers", 12)),
        encoder_attention_heads=int(model_config.get("encoder_attention_heads", 12)),
        encoder_feedforward_dim=int(model_config.get("encoder_feedforward_dim", 3072)),
    )).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vocabularies


@torch.no_grad()
def evaluate_stage1_checkpoint(
    path: Path, records: list[dict[str, Any]], image_size: int, device: torch.device,
    stage2_max_skeleton_length: int | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    model, vocabularies = load_stage1_checkpoint(path, image_size, device, stage2_max_skeleton_length)
    generator = hasattr(model, "generate")
    id_to_skeleton = vocabularies["id_to_skeleton"]
    skeleton_to_id = vocabularies["skeleton_to_id"]
    counts = {bucket: {"correct": 0, "total": 0} for bucket in DEPTH_BUCKETS}
    kanji_counts = {bucket: {"correct": 0, "total": 0} for bucket in DEPTH_BUCKETS}
    root_counts: dict[str, dict[str, int]] = {}
    total_correct = 0
    kanji_correct = 0
    kanji_total = 0
    unseen_skeletons = 0
    predictions: dict[str, list[str]] = {}
    loader = DataLoader(ImageRecordDataset(records, image_size), batch_size=1, shuffle=False)
    for batch in tqdm(loader, desc="stage1 skeleton evaluation", leave=False):
        target = [tokens[0] for tokens in batch["skeleton"]]
        key = json.dumps(target, ensure_ascii=False)
        if generator:
            predicted = model.generate(batch["image"].to(device))[0]
        else:
            logits = model(batch["image"].to(device))
            predicted = id_to_skeleton[int(logits.argmax(dim=1))]
        correct = predicted == target
        image_path = batch["image_path"][0]
        predictions[image_path] = predicted
        total_correct += int(correct)
        is_kanji = bool(batch.get("has_ids", [True])[0])
        kanji_total += int(is_kanji)
        kanji_correct += int(correct and is_kanji)
        if is_kanji:
            root = target[0]
            root_count = root_counts.setdefault(root, {"correct": 0, "total": 0})
            root_count["total"] += 1
            root_count["correct"] += int(correct)
        unseen_skeletons += int(key not in skeleton_to_id)
        depth = int(batch["depth"][0])
        for bucket, predicate in DEPTH_BUCKETS.items():
            if predicate(depth):
                counts[bucket]["total"] += 1
                counts[bucket]["correct"] += int(correct)
                if is_kanji:
                    kanji_counts[bucket]["total"] += 1
                    kanji_counts[bucket]["correct"] += int(correct)
                break
    total = len(records)
    return {
        "stage1.skeleton_accuracy": 100.0 * total_correct / max(1, total),
        "stage1.kanji.skeleton_accuracy": 100.0 * kanji_correct / max(1, kanji_total),
        "samples": total,
        "unseen_skeleton_samples": unseen_skeletons,
        "by_depth": {
            bucket: {
                "samples": values["total"],
                "stage1.skeleton_accuracy": 100.0 * values["correct"] / max(1, values["total"]),
            }
            for bucket, values in counts.items()
        },
        "kanji_by_depth": {
            bucket: {
                "samples": values["total"],
                "stage1.skeleton_accuracy": 100.0 * values["correct"] / max(1, values["total"]),
            }
            for bucket, values in kanji_counts.items()
        },
        "kanji_by_root_operator": {
            root: {
                "samples": values["total"],
                "stage1.skeleton_accuracy": 100.0 * values["correct"] / max(1, values["total"]),
            }
            for root, values in root_counts.items()
        },
    }, predictions


@torch.no_grad()
def evaluate_end_to_end(
    model: Stage2SlotFiller,
    records: list[dict[str, Any]],
    stage1_predictions: dict[str, list[str]],
    reverse_index,
    input_vocab: dict[str, int],
    component_vocab: dict[str, int],
    image_size: int,
    device: torch.device,
    compare_ids: bool = False,
    adaptive: bool = False,
) -> list[dict[str, Any]]:
    component_names = [""] * len(component_vocab)
    for name, index in component_vocab.items():
        component_names[index] = name
    loader = DataLoader(ImageRecordDataset(records, image_size), batch_size=1, shuffle=False)
    rows: list[dict[str, Any]] = []
    model.eval()
    for record, batch in zip(records, tqdm(loader, desc="end-to-end evaluation", leave=False)):
        image_path = batch["image_path"][0]
        if image_path not in stage1_predictions:
            raise KeyError(f"Stage 1 did not predict a skeleton for {image_path}.")
        target_skeleton = [tokens[0] for tokens in batch["skeleton"]]
        skeleton = stage1_predictions[image_path]
        predicted_components = _predict_components(
            model, batch["image"][0], skeleton, input_vocab, component_names, device
        )
        reconstructed = reconstruct(skeleton, predicted_components, reverse_index)
        character = batch["char"][0]
        candidate = reconstructed.character
        old_correct = reconstructed.ids == record["old_form"]["ids_full"] if adaptive else False
        character_correct = (
            reconstructed.ids == batch["ids_full"][0] if compare_ids
            else character in candidate if isinstance(candidate, list) else candidate == character
        )
        if adaptive:
            character_correct = old_correct or reconstructed.ids == record["new_form"]["ids_full"]
        rows.append(
            {
                "image_path": image_path,
                "char": character,
                "depth": int(batch["depth"][0]),
                "has_ids": bool(batch.get("has_ids", [True])[0]),
                "character_correct": character_correct,
                **({"old_character_correct": old_correct} if adaptive else {}),
                "dictionary_hit": reconstructed.dictionary_hit,
                "skeleton_correct": skeleton == target_skeleton,
                "predicted_skeleton": skeleton,
                "predicted_components": predicted_components,
                "target_components": [tokens[0] for tokens in batch["components"]],
                "slot_positions": [tokens[0] for tokens in batch["slot_positions"]]
                if batch.get("slot_positions") else ["ROOT:0"] * len(batch["components"]),
                **({"ids_exact_comparison": True} if compare_ids else {}),
            }
        )
    return rows


def _stratified_metrics(
    oracle_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    stage1_predictions: dict[str, list[str]],
    training_records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    training_components = {part for record in training_records for part in record["components"]}
    names = (
        "kana", "kanji", "depth0_kanji_seen", "depth0_kanji_unseen",
        "depth1_all_known", "depth1_partial_unseen", "depth1_all_unseen",
        "depth2plus_all_known", "depth2plus_partial_unseen", "depth2plus_all_unseen",
    )
    oracle_by_path = {row["image_path"]: row for row in oracle_rows}
    e2e_by_path = {row["image_path"]: row for row in e2e_rows}
    grouped = {name: [] for name in names}
    for row in oracle_rows:
        for name in evaluation_strata(row, training_components):
            grouped[name].append(row)

    result: dict[str, dict[str, Any]] = {}
    for name, rows in grouped.items():
        packed = _metric_pack(rows)
        paths = [row["image_path"] for row in rows]
        packed["stage1.skeleton_accuracy"] = 100.0 * sum(
            _stage1_matches(oracle_by_path[path], stage1_predictions) for path in paths
        ) / max(1, len(paths))
        e2e = [e2e_by_path[path] for path in paths if path in e2e_by_path]
        packed["char.accuracy_e2e"] = 100.0 * sum(row["character_correct"] for row in e2e) / max(1, len(e2e))
        packed["dict.hit_rate_e2e"] = 100.0 * sum(row["dictionary_hit"] for row in e2e) / max(1, len(e2e))
        if e2e and "old_character_correct" in e2e[0]:
            packed["char.accuracy_e2e_old_only"] = (
                100.0 * sum(row["old_character_correct"] for row in e2e) / len(e2e)
            )
        result[name] = packed
    return result


def _stage1_matches(row: dict[str, Any], predictions: dict[str, list[str]]) -> bool:
    if "stage1_correct" in row:
        return bool(row["stage1_correct"])
    return predictions.get(row["image_path"]) == row["skeleton"]


def _position_metrics(
    oracle_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    training_records: list[dict[str, Any]],
) -> dict[str, Any]:
    training_components = {part for record in training_records for part in record["components"]}
    training_positions = {
        (component, position)
        for record in training_records
        for component, position in zip(
            record["components"], record.get("slot_positions", ["ROOT:0"] * len(record["components"]))
        )
    }
    e2e_by_path = {row["image_path"]: row for row in e2e_rows}
    aggregate_groups = ("kanji", "depth0", "depth1", "depth2plus", "depth1plus")
    position_labels = ("position_known", "position_novel", "component_unknown")
    position_groups: dict[str, dict[str, list[bool]]] = {
        group: {label: [] for label in position_labels} for group in aggregate_groups
    }
    character_groups: dict[str, list[dict[str, Any]]] = {
        "depth1_pos_known": [], "depth1_pos_novel": [],
        "depth2plus_pos_known": [], "depth2plus_pos_novel": [],
    }
    for row in oracle_rows:
        labels = classify_slot_positions(
            row["components"], row.get("slot_positions", ["ROOT:0"] * len(row["components"])),
            training_components, training_positions,
        )
        correct = [left == right for left, right in zip(row["predicted_components"], row["components"])]
        e2e = e2e_by_path.get(row["image_path"])
        groups = []
        depth = int(row["depth"])
        depth_group = "depth0" if depth == 0 else "depth1" if depth == 1 else "depth2plus"
        if row.get("has_ids", False):
            groups.extend(("kanji", depth_group))
            if depth >= 1:
                groups.append("depth1plus")
        for label, is_correct in zip(labels, correct):
            for group in groups:
                position_groups[group][label].append(is_correct)
        if row.get("has_ids", False) and depth >= 1 and all(
            component in training_components for component in row["components"]
        ):
            prefix = "depth1" if depth == 1 else "depth2plus"
            novel = "position_novel" in labels
            character_groups[f"{prefix}_pos_{'novel' if novel else 'known'}"].append(
                {**row, "e2e_correct": bool(e2e and e2e["character_correct"]),
                 **({"e2e_old_correct": bool(e2e and e2e["old_character_correct"])}
                    if "old_character_correct" in row else {})}
            )

    slots = {
        group: {
            label: {
                "slots": len(values),
                "stage2.slot_accuracy": 100.0 * sum(values) / max(1, len(values)),
            }
            for label, values in labels.items()
        }
        for group, labels in position_groups.items()
    }
    characters = {
        group: {
            "classes": len({row["char"] for row in rows}),
            "samples": len(rows),
            "char.accuracy_oracle": 100.0 * sum(row["character_correct"] for row in rows) / max(1, len(rows)),
            "char.accuracy_e2e": 100.0 * sum(row["e2e_correct"] for row in rows) / max(1, len(rows)),
        }
        for group, rows in character_groups.items()
    }
    for group, rows in character_groups.items():
        if rows and "old_character_correct" in rows[0]:
            characters[group]["char.accuracy_oracle_old_only"] = (
                100.0 * sum(row["old_character_correct"] for row in rows) / len(rows)
            )
            characters[group]["char.accuracy_e2e_old_only"] = (
                100.0 * sum(row["e2e_old_correct"] for row in rows) / len(rows)
            )
    return {"slots": slots, "characters": characters}


def _component_novelty_category(
    row: dict[str, Any], training_components: set[str]
) -> str:
    strata = evaluation_strata(row, training_components)
    if int(row["depth"]) == 0:
        return "all_known" if "depth0_kanji_seen" in strata else "all_unseen"
    for category in ("all_known", "partial_unseen", "all_unseen"):
        if f"depth{1 if row['depth'] == 1 else '2plus'}_{category}" in strata:
            return category
    raise ValueError(f"Could not derive component novelty for {row['char']!r}.")


def _training_component_frequencies(training_records: list[dict[str, Any]]) -> dict[str, int]:
    frequencies: dict[str, int] = {}
    for record in training_records:
        for component in set(record["components"]):
            frequencies[component] = frequencies.get(component, 0) + 1
    return frequencies


def build_per_class_accuracy_rows(
    oracle_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    stage1_predictions: dict[str, list[str]],
    training_records: list[dict[str, Any]],
    include_non_kanji: bool = False,
) -> list[dict[str, Any]]:
    train_counts = Counter(record["char"] for record in training_records) if include_non_kanji else Counter()
    training_components = {part for record in training_records for part in record["components"]}
    train_frequency = _training_component_frequencies(training_records)
    training_positions = {
        (component, position)
        for record in training_records
        for component, position in zip(
            record["components"], record.get("slot_positions", ["ROOT:0"] * len(record["components"]))
        )
    }
    e2e_by_path = {row["image_path"]: row for row in e2e_rows}
    by_character: dict[str, list[dict[str, Any]]] = {}
    for row in oracle_rows:
        if include_non_kanji or row.get("has_ids", False):
            by_character.setdefault(row["char"], []).append(row)

    class_rows = []
    for character, rows in sorted(by_character.items(), key=lambda item: ord(item[0])):
        first = rows[0]
        position_labels = classify_slot_positions(
            first["components"], first.get("slot_positions", ["ROOT:0"] * len(first["components"])),
            training_components, training_positions,
        )
        component_frequencies = [
            train_frequency.get(component, 0) for component in first["components"]
        ]
        slot_count = sum(row["slot_count"] for row in rows)
        correct_slots = sum(row["correct_slots"] for row in rows)
        stage1_correct = sum(
            _stage1_matches(row, stage1_predictions) for row in rows
        )
        e2e_correct = sum(
            e2e_by_path.get(row["image_path"], {}).get("character_correct", False)
            for row in rows
        )
        class_rows.append(
            {
                "character": character,
                "codepoint": first.get("codepoint", f"U+{ord(character):04X}"),
                "samples": len(rows),
                **({"train_samples_after_holdout": train_counts[character]} if include_non_kanji else {}),
                "depth": first["depth"],
                "component_novelty": (
                    _component_novelty_category(first, training_components) if first.get("has_ids", False)
                    else ("all_known" if all(part in training_components for part in first["components"])
                          else "all_unseen")
                ),
                "position_novelty": "pos_known" if position_labels and all(
                    label == "position_known" for label in position_labels
                ) else "pos_novel",
                "stage1.skeleton_accuracy": 100.0 * stage1_correct / max(1, len(rows)),
                "stage2.slot_accuracy": 100.0 * correct_slots / max(1, slot_count),
                "char.accuracy_oracle": 100.0 * sum(row["character_correct"] for row in rows) / max(1, len(rows)),
                "char.accuracy_e2e": 100.0 * e2e_correct / max(1, len(rows)),
                "num_components": len(first["components"]),
                "min_component_freq": min(component_frequencies, default=0),
                "mean_component_freq": (
                    sum(component_frequencies) / len(component_frequencies)
                    if component_frequencies else 0.0
                ),
                "unseen_component_count": sum(count == 0 for count in component_frequencies),
                "position_novel_slot_count": sum(
                    label == "position_novel" for label in position_labels
                ),
                "components_detail": ";".join(
                    f"{component}:{frequency}:{label.removeprefix('position_')}"
                    if label != "component_unknown"
                    else f"{component}:{frequency}:unknown"
                    for component, frequency, label in zip(
                        first["components"], component_frequencies, position_labels
                    )
                ),
            }
        )
    return class_rows


def build_class_components_rows(
    oracle_rows: list[dict[str, Any]], training_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    train_frequency = _training_component_frequencies(training_records)
    training_components = set(train_frequency)
    training_positions = {
        (component, position)
        for record in training_records
        for component, position in zip(
            record["components"], record.get("slot_positions", ["ROOT:0"] * len(record["components"]))
        )
    }
    by_character: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in oracle_rows:
        if row.get("has_ids", False):
            by_character.setdefault((row["char"], row.get("teacher_variant", "")), []).append(row)

    component_rows: list[dict[str, Any]] = []
    for (character, variant), rows in sorted(by_character.items(), key=lambda item: (ord(item[0][0]), item[0][1])):
        first = rows[0]
        components = first["components"]
        slot_positions = first.get("slot_positions", ["ROOT:0"] * len(components))
        position_labels = classify_slot_positions(
            components, slot_positions, training_components, training_positions
        )
        for row in rows:
            if len(row["predicted_components"]) != len(components):
                raise ValueError(
                    f"Oracle predictions for {character!r} do not match its component slots."
                )
        for slot_index, (component, position_key, position_label) in enumerate(
            zip(components, slot_positions, position_labels)
        ):
            correct = sum(
                row["predicted_components"][slot_index] == component for row in rows
            )
            train_sample_count = train_frequency.get(component, 0)
            component_rows.append(
                {
                    "character": character,
                    "codepoint": first.get("codepoint", f"U+{ord(character):04X}"),
                    "slot_index": slot_index,
                    "position_key": position_key,
                    "component": component,
                    "train_sample_count": train_sample_count,
                    "frequency_band": component_frequency_band(train_sample_count),
                    "position_label": position_label,
                    "slot_accuracy": 100.0 * correct / max(1, len(rows)),
                    **({"teacher_variant": variant} if variant else {}),
                }
            )
    return component_rows


def component_frequency_band(sample_count: int) -> str:
    if sample_count < 0:
        raise ValueError("Component sample count cannot be negative.")
    if sample_count == 0:
        return "freq_unseen"
    if sample_count < 100:
        return "freq_1_99"
    if sample_count < 1000:
        return "freq_100_999"
    return "freq_1000plus"


def build_component_frequency_rows(
    oracle_rows: list[dict[str, Any]], training_records: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int | float]]]:
    train_frequency = _training_component_frequencies(training_records)

    test_classes_by_component: dict[str, set[str]] = {}
    for record in oracle_rows:
        if not record.get("has_ids", False):
            continue
        for component in set(record["components"]):
            test_classes_by_component.setdefault(component, set()).add(record["char"])

    component_rows = [
        {
            "component": component,
            "train_sample_count": train_frequency.get(component, 0),
            "unseen_test_class_count": len(test_classes),
        }
        for component, test_classes in sorted(
            test_classes_by_component.items(), key=lambda item: (ord(item[0][0]), item[0])
        )
    ]

    band_counts: dict[str, list[int]] = {
        band: [0, 0] for band in ("freq_unseen", "freq_1_99", "freq_100_999", "freq_1000plus")
    }
    for record in oracle_rows:
        if not record.get("has_ids", False):
            continue
        for component, predicted in zip(record["components"], record["predicted_components"]):
            correct, total = band_counts[component_frequency_band(train_frequency.get(component, 0))]
            band_counts[component_frequency_band(train_frequency.get(component, 0))] = [
                correct + int(component == predicted), total + 1
            ]
    frequency_metrics = {
        band: {
            "slots": total,
            "stage2.slot_accuracy": 100.0 * correct / max(1, total),
        }
        for band, (correct, total) in band_counts.items()
    }
    return component_rows, frequency_metrics


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluation_payload(
    metrics: dict[str, Any],
    data_summary: dict[str, Any],
    oracle_rows: list[dict[str, Any]],
    e2e_rows: list[dict[str, Any]],
    seen_oracle_rows: list[dict[str, Any]] | None = None,
    seen_e2e_rows: list[dict[str, Any]] | None = None,
    include_sample_records: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"metrics": metrics, "data": data_summary}
    if include_sample_records:
        sample_records = {"unseen_oracle": oracle_rows, "unseen_end_to_end": e2e_rows}
        if seen_oracle_rows is not None:
            sample_records["seen_oracle"] = seen_oracle_rows
        if seen_e2e_rows is not None:
            sample_records["seen_end_to_end"] = seen_e2e_rows
        payload["sample_records"] = sample_records
    return payload


def _flatten_labnote_metrics(metrics: dict[str, Any], split_name: str = "random") -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    if "stage1" in metrics:
        flat.append(
            {
                "key": "stage1.skeleton_accuracy",
                "value": round(float(metrics["stage1"]["stage1.skeleton_accuracy"]), 2),
                "unit": "%",
            }
        )
        for depth_name, packed in metrics["stage1"]["by_depth"].items():
            flat.append(
                {
                    "key": f"{split_name}.{depth_name}.stage1.skeleton_accuracy",
                    "value": round(float(packed["stage1.skeleton_accuracy"]), 2),
                    "unit": "%",
                }
            )
        if "stage1.kanji.skeleton_accuracy" in metrics["stage1"]:
            flat.append({
                "key": f"{split_name}.kanji.stage1.skeleton_accuracy",
                "value": round(float(metrics["stage1"]["stage1.kanji.skeleton_accuracy"]), 2),
                "unit": "%",
            })
        for depth_name, packed in metrics["stage1"].get("kanji_by_depth", {}).items():
            flat.append({
                "key": f"{split_name}.kanji.{depth_name}.stage1.skeleton_accuracy",
                "value": round(float(packed["stage1.skeleton_accuracy"]), 2),
                "unit": "%",
            })
        for root, packed in metrics["stage1"].get("kanji_by_root_operator", {}).items():
            root_key = "slot" if root == SLOT else f"U{ord(root):04X}"
            flat.append({
                "key": f"{split_name}.kanji.root_{root_key}.stage1.skeleton_accuracy",
                "value": round(float(packed["stage1.skeleton_accuracy"]), 2),
                "unit": "%",
            })
    for key in STAGE2_METRIC_KEYS:
        flat.append({"key": key, "value": round(float(metrics["overall"][key]), 2), "unit": "%"})
    for depth_name, packed in metrics["by_depth"].items():
        for key in STAGE2_METRIC_KEYS:
            flat.append(
                {
                    "key": f"{split_name}.{depth_name}.{key}",
                    "value": round(float(packed[key]), 2),
                    "unit": "%",
                }
            )
    for stratum, packed in metrics.get("strata", {}).items():
        for key in (
            "classes", "samples", "stage1.skeleton_accuracy", "stage2.slot_accuracy",
            "stage2.slot_exact_match", "char.accuracy_oracle", "char.accuracy_e2e",
            "dict.hit_rate", "dict.hit_rate_e2e",
        ):
            if (
                stratum == "kanji"
                and key == "stage1.skeleton_accuracy"
                and "stage1.kanji.skeleton_accuracy" in metrics.get("stage1", {})
            ):
                continue
            flat.append(
                {
                    "key": f"{split_name}.{stratum}.{key}",
                    "value": round(float(packed.get(key, 0)), 2),
                    "unit": "count" if key in {"classes", "samples"} else "%",
                }
            )
    for split_key in ("seen_character", "gzsl"):
        split_metrics = metrics.get(split_key)
        if not split_metrics:
            continue
        for group, packed in split_metrics.items():
            for key, value in packed.items():
                if key in {"samples", "classes"} or isinstance(value, (int, float)):
                    flat.append(
                        {
                            "key": f"{split_key}.{group}.{key}",
                            "value": round(float(value), 2),
                            "unit": "count" if key in {"samples", "classes"} else "%",
                        }
                    )
    for aggregate, categories in metrics.get("position", {}).get("slots", {}).items():
        for category, packed in categories.items():
            prefix = f"{split_name}.{aggregate}." if aggregate != "kanji" else f"{split_name}."
            flat.extend(
                [
                    {"key": f"{prefix}{category}.stage2.slot_accuracy", "value": round(float(packed["stage2.slot_accuracy"]), 2), "unit": "%"},
                    {"key": f"{prefix}{category}.slots", "value": int(packed["slots"]), "unit": "count"},
                ]
            )
    for group, packed in metrics.get("position", {}).get("characters", {}).items():
        for key in ("classes", "samples", "char.accuracy_oracle", "char.accuracy_e2e"):
            flat.append(
                {
                    "key": f"{split_name}.{group}.{key}",
                    "value": round(float(packed[key]), 2),
                    "unit": "count" if key in {"classes", "samples"} else "%",
                }
            )
    for band, packed in metrics.get("component_frequency", {}).get("bands", {}).items():
        flat.extend(
            [
                {
                    "key": f"{split_name}.{band}.stage2.slot_accuracy",
                    "value": round(float(packed["stage2.slot_accuracy"]), 2),
                    "unit": "%",
                },
                {
                    "key": f"{split_name}.{band}.slots",
                    "value": int(packed["slots"]),
                    "unit": "count",
                },
            ]
        )
    for group, packed in metrics.get("recognition_paths", {}).items():
        for key, value in packed.items():
            if not isinstance(value, (int, float)):
                continue
            flat.append({
                "key": f"{group}.kanji.e2e_paths.{key}",
                "value": round(float(value), 2) if key.endswith("_share") else int(value),
                "unit": "%" if key.endswith("_share") else "count",
            })
    keys = [item["key"] for item in flat]
    if len(keys) != len(set(keys)):
        raise ValueError("labnote metrics contains duplicate keys.")
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/")
    if any(not key or set(key) - allowed for key in keys):
        raise ValueError("labnote metrics contains an invalid key.")
    return flat


def build_labnote_payload(
    config: dict[str, Any],
    metrics: dict[str, Any],
    experiment_id: str,
    checkpoint_path: Path,
    data_summary: dict[str, Any] | None = None,
    stage1_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    experiment_config = config["experiment"]
    stage_config = config["stage2"]
    payload = {
        "experiment": {
            "code": experiment_id,
            "title": experiment_config.get("title", "Two-stage baseline"),
            "date": date.today(),
            "git_commit": git_metadata().get("commit"),
            "checkpoint": str(checkpoint_path),
            "tags": ["two-stage", "oracle", "baseline"],
        },
        "conditions": {
            "split": experiment_config["split"],
            "stage1_model_type": config["stage1"].get("model_type", "classifier"),
            "stage1_beam_width": config["stage1"].get("beam_width"),
            "stage1_max_skeleton_length": config["stage1"].get("max_skeleton_length"),
            "stage1_encoder": config["stage1"].get("encoder", "resnet18"),
            "stage1_pretrained": config["stage1"].get("pretrained", True),
            "stage1_encoder_feature_layer": (
                config["stage1"].get("encoder_feature_layer", "layer4")
                if config["stage1"].get("encoder", "resnet18") == "resnet18"
                else None
            ),
            "stage1_encoder_patch_size": (
                config["stage1"].get("encoder_patch_size", 16)
                if config["stage1"].get("encoder") == "vit"
                else None
            ),
            "stage1_encoder_hidden_dim": (
                config["stage1"].get("encoder_hidden_dim", 768)
                if config["stage1"].get("encoder") == "vit"
                else None
            ),
            "stage1_encoder_layers": (
                config["stage1"].get("encoder_layers", 12)
                if config["stage1"].get("encoder") == "vit"
                else None
            ),
            "stage1_checkpoint": str(stage1_checkpoint_path) if stage1_checkpoint_path else None,
            "stage2_checkpoint": str(checkpoint_path),
            "stage2_input_mode": stage_config["input_mode"],
            "stage2_encoder": stage_config["encoder"],
            "stage2_pretrained": stage_config["pretrained"],
            "stage2_encoder_feature_layer": (
                stage_config.get("encoder_feature_layer", "layer3")
                if stage_config["encoder"] == "resnet18"
                else None
            ),
            "stage2_input_bias": stage_config.get("input_bias", "none"),
            "stage2_input_bias_margin": stage_config.get("input_bias_margin", 0.1),
            "stage2_input_bias_resize": stage_config.get("input_bias_resize", "stretch"),
            "glyph_code_mode": stage_config["glyph_code_mode"],
            "guidance_loss_weight": stage_config["guidance_loss_weight"],
            "triplet_loss_weight": stage_config["triplet_loss_weight"],
            "train_classes": (data_summary or {}).get("split_classes", {}).get("train"),
            "test_classes": (data_summary or {}).get("split_classes", {}).get("test"),
            "validation_classes": (data_summary or {}).get("split_classes", {}).get("validation"),
            "train_samples": (data_summary or {}).get("split_samples", {}).get("train"),
            "validation_samples": (data_summary or {}).get("split_samples", {}).get("validation"),
            "test_samples": metrics["overall"]["samples"],
            "test_seen_samples": (data_summary or {}).get("split_samples", {}).get("test_seen", 0),
            "oracle_skeleton": True,
        },
        "params": {
            "stage1_epochs": config["stage1"]["epochs"],
            "stage1_learning_rate": config["stage1"]["learning_rate"],
            "stage1_early_stopping_patience": config["stage1"].get(
                "early_stopping_patience", config["stage1"]["epochs"]
            ),
            "stage2_epochs": stage_config["epochs"],
            "stage2_learning_rate": stage_config["learning_rate"],
            "stage2_early_stopping_patience": stage_config.get(
                "early_stopping_patience", stage_config["epochs"]
            ),
            "d_model": stage_config["d_model"],
            "encoder_layers": stage_config["encoder_layers"],
            "decoder_layers": stage_config["decoder_layers"],
            "patch_size": stage_config["patch_size"],
        },
        "metrics": _flatten_labnote_metrics(
            metrics,
            "unseen_character"
            if str(experiment_config["split"]) == "unseen_character_gzsl"
            else str(experiment_config["split"]),
        ),
    }
    serialized = yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)
    round_trip = yaml.safe_load(serialized)
    if (
        not isinstance(round_trip, dict)
        or not round_trip.get("experiment", {}).get("code")
        or not isinstance(round_trip.get("experiment", {}).get("date"), date)
        or not all(isinstance(round_trip.get(section), dict) for section in ("conditions", "params"))
        or not isinstance(round_trip.get("metrics"), list)
    ):
        raise ValueError("labnote result YAML failed self-validation.")
    metric_keys: list[str] = []
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/")
    for metric in round_trip["metrics"]:
        if (
            not isinstance(metric, dict)
            or not isinstance(metric.get("key"), str)
            or not isinstance(metric.get("value"), (int, float))
            or not metric["key"]
            or set(metric["key"]) - allowed
        ):
            raise ValueError("labnote result YAML contains an invalid metric.")
        metric_keys.append(metric["key"])
    if len(metric_keys) != len(set(metric_keys)):
        raise ValueError("labnote result YAML contains duplicate metric keys.")
    return payload


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    compare_ids = "frequency_document_split" in config["experiment"]
    set_seed(int(config["experiment"]["seed"]))
    splits, reverse_index, data_summary = prepare_data(config)
    output_dir = args.output_dir or Path(config["experiment"]["output_dir"])
    if not output_dir.is_absolute():
        output_dir = Path(__file__).resolve().parents[2] / output_dir
    write_split_manifest(
        output_dir / "split_manifest.json",
        splits,
        int(config["experiment"]["seed"]),
        str(config["experiment"].get("split", "random")),
    )
    checkpoint_path = args.stage2_checkpoint or output_dir / "stage2" / "best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Stage 2 checkpoint not found: {checkpoint_path}")
    device = torch.device(args.device)
    model, vocabularies = load_stage2_checkpoint(checkpoint_path, device)
    if not splits["test"]:
        raise ValueError("Evaluation test split is empty.")
    metrics, rows = evaluate_oracle(
        model,
        splits["test"],
        reverse_index,
        vocabularies["input_vocab"],
        vocabularies["component_vocab"],
        int(config["data"]["image_size"]),
        device,
        compare_ids=compare_ids,
    )
    stage1_path = args.stage1_checkpoint or output_dir / "stage1" / "best.pt"
    if not stage1_path.is_file():
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {stage1_path}")
    metrics["stage1"], stage1_predictions = evaluate_stage1_checkpoint(
        stage1_path, splits["test"], int(config["data"]["image_size"]), device,
        model.skeleton_position_embedding.shape[1],
    )
    e2e_rows = evaluate_end_to_end(
        model, splits["test"], stage1_predictions, reverse_index,
        vocabularies["input_vocab"], vocabularies["component_vocab"],
        int(config["data"]["image_size"]), device,
        compare_ids=compare_ids,
    )
    metrics["end_to_end"] = _e2e_metric_pack(e2e_rows)
    metrics["strata"] = _stratified_metrics(rows, e2e_rows, stage1_predictions, splits["train"])
    metrics["position"] = _position_metrics(rows, e2e_rows, splits["train"])
    per_class_rows = build_per_class_accuracy_rows(
        rows, e2e_rows, stage1_predictions, splits["train"]
    )
    class_components_rows = build_class_components_rows(rows, splits["train"])
    component_frequency_rows, frequency_bands = build_component_frequency_rows(
        rows, splits["train"]
    )
    metrics["component_frequency"] = {"bands": frequency_bands}
    write_csv(
        output_dir / "per_class_accuracy.csv",
        PER_CLASS_ACCURACY_FIELDS,
        per_class_rows,
    )
    write_csv(
        output_dir / "class_components.csv",
        CLASS_COMPONENT_FIELDS,
        class_components_rows,
    )
    write_csv(
        output_dir / "component_frequencies.csv",
        ["component", "train_sample_count", "unseen_test_class_count"],
        component_frequency_rows,
    )

    seen_rows: list[dict[str, Any]] = []
    seen_e2e_rows: list[dict[str, Any]] = []
    seen_predictions: dict[str, list[str]] = {}
    if "test_seen" in splits:
        _, seen_rows = evaluate_oracle(
            model, splits["test_seen"], reverse_index,
            vocabularies["input_vocab"], vocabularies["component_vocab"],
            int(config["data"]["image_size"]), device,
            compare_ids=compare_ids,
        )
        seen_stage1, seen_predictions = evaluate_stage1_checkpoint(
            stage1_path, splits["test_seen"], int(config["data"]["image_size"]), device,
            model.skeleton_position_embedding.shape[1],
        )
        seen_e2e_rows = evaluate_end_to_end(
            model, splits["test_seen"], seen_predictions, reverse_index,
            vocabularies["input_vocab"], vocabularies["component_vocab"],
            int(config["data"]["image_size"]), device,
            compare_ids=compare_ids,
        )
        seen_kanji_rows = [row for row in seen_rows if row["has_ids"]]
        seen_e2e_by_path = {row["image_path"]: row for row in seen_e2e_rows}
        seen_metrics: dict[str, dict[str, Any]] = {}
        for group, selected_rows in {
            "kanji": seen_kanji_rows,
            "kana": [row for row in seen_rows if not row["has_ids"]],
            **{
                depth_name: [row for row in seen_kanji_rows if predicate(row["depth"])]
                for depth_name, predicate in DEPTH_BUCKETS.items()
            },
        }.items():
            selected_paths = {row["image_path"] for row in selected_rows}
            selected_e2e = [row for row in seen_e2e_rows if row["image_path"] in selected_paths]
            correct_stage1 = sum(
                seen_predictions[row["image_path"]] == row["skeleton"] for row in selected_rows
            )
            seen_metrics[group] = {
                **_metric_pack(selected_rows),
                "stage1.skeleton_accuracy": 100.0 * correct_stage1 / max(1, len(selected_rows)),
                **_e2e_metric_pack(selected_e2e),
            }
        metrics["seen_character"] = seen_metrics

        gzsl_oracle_rows = seen_kanji_rows + [row for row in rows if row["has_ids"]]
        gzsl_e2e_rows = [row for row in seen_e2e_rows if row["has_ids"]] + [
            row for row in e2e_rows if row["has_ids"]
        ]
        gzsl_pack = _metric_pack(gzsl_oracle_rows)
        gzsl_pack.update(_e2e_metric_pack(gzsl_e2e_rows))
        gzsl_correct_stage1 = sum(
            seen_predictions[row["image_path"]] == row["skeleton"] for row in seen_kanji_rows
        ) + sum(stage1_predictions[row["image_path"]] == row["skeleton"] for row in rows if row["has_ids"])
        gzsl_pack["stage1.skeleton_accuracy"] = 100.0 * gzsl_correct_stage1 / max(1, len(gzsl_oracle_rows))
        metrics["gzsl"] = {"kanji": gzsl_pack}
    metrics["recognition_paths"] = {
        "unseen_character": _recognition_path_metrics(e2e_rows),
        **({"seen_character": _recognition_path_metrics(seen_e2e_rows)} if "test_seen" in splits else {}),
    }
    if compare_ids:
        from src.two_stage.new_split_evaluation import evaluate_frequency_documents, recognition_paths

        if "test_seen" not in splits:
            raise ValueError("Frequency-document evaluation requires the test_seen split.")
        metrics["recognition_paths"] = {
            "unseen_character": recognition_paths([row for row in e2e_rows if row["has_ids"]]),
            "seen_character": recognition_paths([row for row in seen_e2e_rows if row["has_ids"]]),
        }
        metrics["frequency_document"] = evaluate_frequency_documents(
            model, stage1_path, splits, reverse_index, vocabularies, config, device, data_summary,
            rows, e2e_rows, stage1_predictions, seen_rows, seen_e2e_rows, seen_predictions, output_dir,
        )
    experiment_id = args.experiment_id or config["tracking"].get("result_id") or f"two-stage-{date.today():%y%m%d}"
    yaml_path = args.output or config["tracking"].get("result_yaml")
    yaml_path = Path(yaml_path) if yaml_path else output_dir / f"result_{experiment_id}.yaml"
    if not yaml_path.is_absolute():
        yaml_path = Path(__file__).resolve().parents[2] / yaml_path
    payload = build_labnote_payload(
        config, metrics, experiment_id, checkpoint_path, data_summary, stage1_path
    )
    payload["conditions"]["stage2_input_bias_resize"] = model.input_bias_resize
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_json(
        output_dir / "evaluation.json",
        evaluation_payload(
            metrics,
            data_summary,
            rows,
            e2e_rows,
            seen_rows if "test_seen" in splits else None,
            seen_e2e_rows if "test_seen" in splits else None,
            bool(config.get("evaluation", {}).get("include_sample_records", False)),
        ),
    )
    write_json(output_dir / "summary.json", {"git": git_metadata(), "data": data_summary, "metrics": metrics})

    run = start_wandb(config, "two-stage-oracle-evaluation")
    try:
        split_name = str(config["experiment"]["split"])
        flattened = {
            f"{split_name}/oracle/{key}": value
            for key, value in metrics["overall"].items()
            if isinstance(value, (int, float))
        }
        for depth_name, packed in metrics["by_depth"].items():
            flattened.update(
                {
                    f"{split_name}/oracle/{depth_name}/{key}": value
                    for key, value in packed.items()
                    if isinstance(value, (int, float))
                }
            )
        for stratum, packed in metrics["strata"].items():
            flattened.update(
                {
                    f"{split_name}/strata/{stratum}/{key}": value
                    for key, value in packed.items()
                    if isinstance(value, (int, float))
                }
            )
        if "stage1" in metrics:
            flattened[f"{split_name}/stage1/skeleton_accuracy"] = metrics["stage1"]["stage1.skeleton_accuracy"]
            for depth_name, packed in metrics["stage1"]["by_depth"].items():
                flattened[f"{split_name}/stage1/{depth_name}/skeleton_accuracy"] = packed["stage1.skeleton_accuracy"]
        if "end_to_end" in metrics:
            flattened.update(
                {
                    f"{split_name}/end_to_end/{key}": value
                    for key, value in metrics["end_to_end"].items()
                    if isinstance(value, (int, float))
                }
            )
        if "seen_character" in metrics:
            for group, packed in metrics["seen_character"].items():
                flattened.update(
                    {
                        f"seen_character/{group}/{key}": value
                        for key, value in packed.items()
                        if isinstance(value, (int, float))
                    }
                )
        if "gzsl" in metrics:
            for group, packed in metrics["gzsl"].items():
                flattened.update(
                    {
                        f"gzsl/{group}/{key}": value
                        for key, value in packed.items()
                        if isinstance(value, (int, float))
                    }
                )
        for aggregate, categories in metrics["position"]["slots"].items():
            for category, packed in categories.items():
                flattened[f"{split_name}/position/{aggregate}/{category}/slot_accuracy"] = packed["stage2.slot_accuracy"]
                flattened[f"{split_name}/position/{aggregate}/{category}/slots"] = packed["slots"]
        for band, packed in metrics["component_frequency"]["bands"].items():
            flattened[f"{split_name}/{band}/stage2/slot_accuracy"] = packed["stage2.slot_accuracy"]
            flattened[f"{split_name}/{band}/slots"] = packed["slots"]
        run.log(flattened)
        import wandb

        table = wandb.Table(
            columns=["image", "char", "ids", "predicted_components", "target_components"],
            data=[
                [
                    wandb.Image(row["image_path"], caption=row["char"]),
                    row["char"],
                    row["ids"],
                    str(row["predicted_components"]),
                    str(row["target_components"]),
                ]
                for row in rows[:20]
            ],
        )
        run.log({"examples/oracle_predictions": table})
        artifact = wandb.Artifact(f"{experiment_id}-oracle-evaluation", type="evaluation")
        artifact.add_file(str(yaml_path))
        artifact.add_file(str(output_dir / "evaluation.json"))
        artifact.add_file(str(output_dir / "per_class_accuracy.csv"))
        artifact.add_file(str(output_dir / "class_components.csv"))
        artifact.add_file(str(output_dir / "component_frequencies.csv"))
        run.log_artifact(artifact)
    finally:
        run.finish()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"labnote result YAML: {yaml_path}")


if __name__ == "__main__":
    main()
