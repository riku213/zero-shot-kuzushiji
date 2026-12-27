from __future__ import annotations

import json
import csv
import hashlib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from src.two_stage.experiment import loader, save_checkpoint, stage1_collate, write_json
from src.two_stage.models.stage1_classifier import Stage1SkeletonClassifier
from src.two_stage.pipeline.reconstruct import SLOT


def variant_record(record: dict[str, Any], variant: str) -> dict[str, Any]:
    if variant not in {"old", "new"}:
        raise ValueError(f"Unknown IDS variant: {variant}")
    return {**record, **record[f"{variant}_form"], "teacher_variant": variant}


def choose_teacher(record: dict[str, Any], predicted: list[str], *, finetuning: bool = False) -> str:
    if not record["is_old_form_target"]:
        return "normal"
    old = record["old_form"]["skeleton"]
    new = record["new_form"]["skeleton"]
    if old == new or predicted == new:
        return "new"
    if predicted == old:
        return "old"
    return "new" if finetuning else "forced_old"


def fixed_teacher_records(
    records: list[dict[str, Any]], predictions: dict[str, list[str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    result = []
    counts: Counter[str] = Counter()
    paths: set[str] = set()
    for record in records:
        path = record["image_path"]
        if path in paths:
            raise ValueError(f"Duplicate image path in split: {path}")
        paths.add(path)
        if path not in predictions:
            raise KeyError(f"Missing Stage 1 prediction for {path}")
        choice = choose_teacher(record, predictions[path])
        counts[choice] += 1
        variant = "new" if choice == "new" else "old"
        record.update(record[f"{variant}_form"])
        record["teacher_variant"] = variant
        record["teacher_choice"] = choice
        result.append(record)
    return result, {name: counts[name] for name in ("normal", "old", "new", "forced_old")}


def checkpoint_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixed_train_records(
    path: Path, train_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    choices: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "train":
                continue
            image_path, choice = row["image_path"], row["teacher_choice"]
            if image_path in choices or choice not in {"normal", "old", "new", "forced_old"}:
                raise ValueError(f"Invalid or duplicate teacher assignment: {image_path}")
            choices[image_path] = choice
    expected = {record["image_path"] for record in train_records}
    if len(expected) != len(train_records) or set(choices) != expected:
        raise ValueError("Saved Stage 2 training assignments do not match the training split.")
    result = []
    for record in train_records:
        choice = choices[record["image_path"]]
        if (choice == "normal") == bool(record["is_old_form_target"]):
            raise ValueError(f"Teacher assignment disagrees with target class: {record['image_path']}")
        variant = "new" if choice == "new" else "old"
        record.update(record[f"{variant}_form"])
        record["teacher_variant"] = variant
        record["teacher_choice"] = choice
        result.append(record)
    return result


def adaptive_vocabulary(records: list[dict[str, Any]]) -> tuple[dict[str, int], dict[int, list[str]]]:
    skeletons = sorted({
        tuple(record[f"{variant}_form"]["skeleton"])
        for record in records for variant in ("old", "new")
    })
    if not skeletons:
        raise ValueError("No skeleton classes found in training records.")
    return (
        {json.dumps(skeleton, ensure_ascii=False): index for index, skeleton in enumerate(skeletons)},
        {index: list(skeleton) for index, skeleton in enumerate(skeletons)},
    )


def additional_single_components(records: Iterable[dict[str, Any]], eligible: set[str]) -> set[str]:
    additions: set[str] = set()
    for record in records:
        if not record["is_old_form_target"]:
            continue
        for variant in ("old", "new"):
            form = record[f"{variant}_form"]
            if form["skeleton"] == [SLOT]:
                if len(form["components"]) != 1:
                    raise ValueError(f"Single-slot IDS must contain one component: {record['char']!r}")
                component = form["components"][0]
                if component not in eligible:
                    additions.add(component)
    return additions


@torch.no_grad()
def predict_skeletons(
    model: nn.Module, id_to_skeleton: dict[int, list[str]], records: list[dict[str, Any]],
    image_size: int, batch_size: int, workers: int, device: torch.device,
) -> dict[str, list[str]]:
    if not records:
        return {}
    data_loader = loader(records, image_size, batch_size, workers, False)
    data_loader.collate_fn = stage1_collate
    model.eval()
    predictions: dict[str, list[str]] = {}
    for batch in tqdm(data_loader, desc="fixed Stage 1 predictions", leave=False):
        ids = model(batch["image"].to(device)).argmax(dim=1).tolist()
        for path, index in zip(batch["image_path"], ids):
            if path in predictions:
                raise ValueError(f"Duplicate image path in Stage 1 predictions: {path}")
            predictions[path] = id_to_skeleton[index]
    return predictions


def _key(skeleton: list[str]) -> str:
    return json.dumps(skeleton, ensure_ascii=False)


def adaptive_stage1_epoch(
    model: nn.Module, data_loader: Any, optimizer: torch.optim.Optimizer | None,
    device: torch.device, skeleton_to_id: dict[str, int], id_to_skeleton: dict[int, list[str]],
    class_records: dict[str, dict[str, Any]], phase: str,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    loss_samples = 0
    correct = 0
    total = 0
    for batch in tqdm(data_loader, desc=f"{phase} {'train' if training else 'validation'}", leave=False):
        records = [class_records[character] for character in batch["char"]]
        images = batch["image"].to(device)
        if training and phase == "finetune":
            model.eval()
            with torch.no_grad():
                predicted_ids = model(images).argmax(dim=1).tolist()
            model.train()
            choices = [
                choose_teacher(record, id_to_skeleton[index], finetuning=True)
                for record, index in zip(records, predicted_ids)
            ]
            targets = [
                record["new_form"]["skeleton"] if choice == "new" else record["old_form"]["skeleton"]
                for record, choice in zip(records, choices)
            ]
        else:
            targets = [record["old_form"]["skeleton"] for record in records]
        with torch.set_grad_enabled(training):
            logits = model(images)
            known = [i for i, target in enumerate(targets) if _key(target) in skeleton_to_id]
            if training and len(known) != len(targets):
                raise ValueError("A training skeleton is absent from the Stage 1 vocabulary.")
            if known:
                labels = torch.tensor([skeleton_to_id[_key(targets[i])] for i in known], device=device)
                loss = nn.functional.cross_entropy(logits[known], labels)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total_loss += float(loss.detach()) * len(known)
                loss_samples += len(known)
        predicted_ids = logits.argmax(dim=1).tolist()
        for record, target, index in zip(records, targets, predicted_ids):
            predicted = id_to_skeleton[index]
            matches = predicted == target
            if not training and phase == "finetune" and record["is_old_form_target"]:
                matches = matches or predicted == record["new_form"]["skeleton"]
            correct += int(matches)
        total += len(records)
    if not total:
        raise ValueError(f"No samples in Stage 1 {phase} epoch.")
    if not loss_samples:
        raise ValueError(f"No known skeleton labels in Stage 1 {phase} epoch.")
    return total_loss / loss_samples, correct / total


def train_adaptive_stage1(
    config: dict[str, Any], splits: dict[str, list[dict[str, Any]]], device: torch.device,
    output_dir: Path, run: Any,
) -> None:
    stage, data = config["stage1"], config["data"]
    if stage.get("model_type", "classifier") != "classifier":
        raise ValueError("Kyujitai adaptation requires a Stage 1 classifier.")
    pretrain = [record for record in splits["train"] if not record["is_old_form_target"]]
    if not pretrain or not splits["validation"]:
        raise ValueError("Stage 1 adaptation requires non-empty pretraining and validation splits.")
    skeleton_to_id, id_to_skeleton = adaptive_vocabulary(splits["train"])
    model = Stage1SkeletonClassifier(
        len(skeleton_to_id), encoder=str(stage.get("encoder", "resnet18")),
        pretrained=bool(stage.get("pretrained", True)),
        encoder_feature_layer=str(stage.get("encoder_feature_layer", "layer4")),
        dropout=float(stage["dropout"]), image_size=int(data["image_size"]),
        encoder_patch_size=int(stage.get("encoder_patch_size", 16)),
        encoder_hidden_dim=int(stage.get("encoder_hidden_dim", 768)),
        encoder_layers=int(stage.get("encoder_layers", 12)),
        encoder_attention_heads=int(stage.get("encoder_attention_heads", 12)),
        encoder_feedforward_dim=int(stage.get("encoder_feedforward_dim", 3072)),
    ).to(device)
    class_records = {record["char"]: record for group in (splits["train"], splits["validation"]) for record in group}
    validation_loader = loader(splits["validation"], int(data["image_size"]), int(stage["batch_size"]),
                               int(data["num_workers"]), False)
    validation_loader.collate_fn = stage1_collate
    vocabularies = {"skeleton_to_id": skeleton_to_id, "id_to_skeleton": id_to_skeleton}
    for phase, training_records in (("pretrain", pretrain), ("finetune", splits["train"])):
        if phase == "finetune":
            checkpoint = torch.load(output_dir / "pretrain_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(stage["learning_rate"]),
                                      weight_decay=float(stage["weight_decay"]))
        train_loader = loader(training_records, int(data["image_size"]), int(stage["batch_size"]),
                              int(data["num_workers"]), True)
        train_loader.collate_fn = stage1_collate
        best, best_epoch, stale = -1.0, 0, 0
        history = []
        checkpoint_path = output_dir / ("pretrain_best.pt" if phase == "pretrain" else "best.pt")
        for epoch in range(1, int(stage["epochs"]) + 1):
            train_loss, train_accuracy = adaptive_stage1_epoch(
                model, train_loader, optimizer, device, skeleton_to_id, id_to_skeleton, class_records, phase)
            val_loss, val_accuracy = adaptive_stage1_epoch(
                model, validation_loader, None, device, skeleton_to_id, id_to_skeleton, class_records, phase)
            entry = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                     "validation_loss": val_loss, "validation_accuracy": val_accuracy}
            history.append(entry)
            run.log({f"stage1/{phase}/{key}": value for key, value in entry.items()})
            print({phase: entry})
            if val_accuracy > best + float(stage.get("early_stopping_min_delta", 0.0)):
                best, best_epoch, stale = val_accuracy, epoch, 0
                save_checkpoint(checkpoint_path, model, optimizer, epoch, stage, vocabularies, config)
            else:
                stale += 1
            if stale >= int(stage.get("early_stopping_patience", stage["epochs"])):
                break
        write_json(output_dir / f"{phase}_history.json", {
            "best_epoch": best_epoch, "best_validation_accuracy": best, "epochs": history,
        })
