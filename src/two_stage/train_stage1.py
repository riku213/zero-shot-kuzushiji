from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from src.two_stage.experiment import (
    DEFAULT_CONFIG,
    git_metadata,
    load_config,
    loader,
    prepare_data,
    resolve_path,
    save_checkpoint,
    set_seed,
    skeleton_vocabulary,
    stage1_collate,
    start_wandb,
    write_split_manifest,
    write_json,
)
from src.two_stage.models.stage1_classifier import Stage1SkeletonClassifier
from src.two_stage.models.stage1_generator import (
    GENERATOR_TOKENS,
    PAD_ID,
    Stage1SkeletonGenerator,
    build_stage1_generator,
    teacher_forcing_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Stage 1 skeleton-classification baseline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _run_epoch(
    model: nn.Module,
    data_loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    skeleton_to_id: dict[str, int],
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0
    loss_samples = 0
    kanji_correct = 0
    kanji_total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(data_loader, desc="train" if training else "validation", leave=False):
            batch_size = len(batch["skeleton"])
            has_ids = batch.get("has_ids", [True] * batch_size)
            kanji_indices = [index for index, value in enumerate(has_ids) if bool(value)]
            known = [
                index
                for index, skeleton in enumerate(batch["skeleton"])
                if _skeleton_key(skeleton) in skeleton_to_id
            ]
            if not known:
                total += batch_size
                kanji_total += len(kanji_indices)
                continue
            images = batch["image"][known].to(device)
            labels = torch.tensor(
                [skeleton_to_id[_skeleton_key(batch["skeleton"][index])] for index in known],
                dtype=torch.long,
                device=device,
            )
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * labels.numel()
            predictions = logits.argmax(dim=1)
            correct_by_index = {index: bool(predictions[offset].eq(labels[offset])) for offset, index in enumerate(known)}
            total_correct += sum(correct_by_index.values())
            total += batch_size
            loss_samples += labels.numel()
            kanji_total += len(kanji_indices)
            kanji_correct += sum(correct_by_index.get(index, False) for index in kanji_indices)
    return (
        total_loss / max(1, loss_samples),
        total_correct / max(1, total),
        kanji_correct / max(1, kanji_total),
    )


def _skeleton_key(skeleton: list[str] | tuple[str, ...]) -> str:
    import json

    return json.dumps(list(skeleton), ensure_ascii=False)


def _run_generator_epoch(
    model: Stage1SkeletonGenerator,
    data_loader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    loss_tokens = 0
    total = 0
    correct = 0
    kanji_total = 0
    kanji_correct = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(data_loader, desc="train" if training else "validation", leave=False):
            skeletons = batch["skeleton"]
            images = batch["image"].to(device)
            valid = [index for index, skeleton in enumerate(skeletons)
                     if len(skeleton) <= model.max_skeleton_length]
            if training and len(valid) != len(skeletons):
                raise ValueError("A training skeleton exceeds Stage 1 max_skeleton_length.")
            if valid:
                inputs, targets = teacher_forcing_batch(
                    [skeletons[index] for index in valid], model.max_skeleton_length, device
                )
                logits = model(images[valid], inputs)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=PAD_ID
                )
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                token_count = int(targets.ne(PAD_ID).sum())
                total_loss += float(loss.detach()) * token_count
                loss_tokens += token_count
            if training:
                matches = ((logits.argmax(dim=-1) == targets) | targets.eq(PAD_ID)).all(dim=1).tolist()
            else:
                predictions = model.generate(images)
                matches = [prediction == target for prediction, target in zip(predictions, skeletons)]
            has_ids = batch.get("has_ids", [True] * len(skeletons))
            total += len(skeletons)
            correct += sum(matches)
            kanji_total += sum(bool(value) for value in has_ids)
            kanji_correct += sum(match and bool(value) for match, value in zip(matches, has_ids))
    if not loss_tokens:
        raise ValueError("No skeletons fit within Stage 1 max_skeleton_length for loss computation.")
    return total_loss / loss_tokens, correct / max(1, total), kanji_correct / max(1, kanji_total)


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    set_seed(int(config["experiment"]["seed"]))
    splits, _, summary = prepare_data(config)
    output_dir = resolve_path(config["experiment"]["output_dir"])
    write_split_manifest(
        output_dir / "split_manifest.json",
        splits,
        int(config["experiment"]["seed"]),
        str(config["experiment"].get("split", "random")),
    )
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Stage 1 requires non-empty train and validation splits.")
    if config["experiment"].get("kyujitai_adaptive", False):
        from src.two_stage.kyujitai_adaptive import train_adaptive_stage1

        adaptive_output = output_dir / "stage1"
        adaptive_output.mkdir(parents=True, exist_ok=True)
        run = start_wandb(config, "stage1-kyujitai-adaptive")
        try:
            train_adaptive_stage1(config, splits, torch.device(args.device), adaptive_output, run)
            write_json(adaptive_output / "summary.json", {"git": git_metadata(), "data": summary})
        finally:
            run.finish()
        return
    skeleton_to_id, id_to_skeleton = skeleton_vocabulary(splits["train"])
    stage_config = config["stage1"]
    data_config = config["data"]
    device = torch.device(args.device)
    generator = stage_config.get("model_type", "classifier") == "generator"
    if stage_config.get("model_type", "classifier") not in {"classifier", "generator"}:
        raise ValueError("stage1.model_type must be 'classifier' or 'generator'.")
    if generator and max(len(record["skeleton"]) for record in splits["train"]) > int(stage_config["max_skeleton_length"]):
        raise ValueError("Training data contains a skeleton longer than stage1.max_skeleton_length.")
    model = (build_stage1_generator(stage_config, int(data_config["image_size"])) if generator else Stage1SkeletonClassifier(
        len(skeleton_to_id),
        encoder=str(stage_config.get("encoder", "resnet18")),
        pretrained=bool(stage_config.get("pretrained", True)),
        encoder_feature_layer=str(stage_config.get("encoder_feature_layer", "layer4")),
        dropout=float(stage_config["dropout"]),
        image_size=int(data_config["image_size"]),
        encoder_patch_size=int(stage_config.get("encoder_patch_size", 16)),
        encoder_hidden_dim=int(stage_config.get("encoder_hidden_dim", 768)),
        encoder_layers=int(stage_config.get("encoder_layers", 12)),
        encoder_attention_heads=int(stage_config.get("encoder_attention_heads", 12)),
        encoder_feedforward_dim=int(stage_config.get("encoder_feedforward_dim", 3072)),
    )).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(stage_config["learning_rate"]),
        weight_decay=float(stage_config["weight_decay"]),
    )
    train_loader = loader(
        splits["train"], int(data_config["image_size"]), int(stage_config["batch_size"]),
        int(data_config["num_workers"]), True,
    )
    train_loader.collate_fn = stage1_collate
    validation_loader = loader(
        splits["validation"], int(data_config["image_size"]), int(stage_config["batch_size"]),
        int(data_config["num_workers"]), False,
    )
    validation_loader.collate_fn = stage1_collate
    output_dir = output_dir / "stage1"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = "stage1-skeleton-generator" if generator else "stage1-skeleton-classifier"
    run = start_wandb(config, run_name)
    best_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = int(stage_config.get("early_stopping_patience", stage_config["epochs"]))
    min_delta = float(stage_config.get("early_stopping_min_delta", 0.0))
    try:
        run.log(
            {
                f"data/{split_name}_{unit}": count
                for split_name, values in summary.items()
                if split_name.startswith("split_")
                for unit, count in values.items()
            }
        )
        for epoch in range(1, int(stage_config["epochs"]) + 1):
            if isinstance(model, Stage1SkeletonGenerator):
                train_loss, train_accuracy, train_kanji_accuracy = _run_generator_epoch(
                    model, train_loader, optimizer, device
                )
                validation_loss, validation_accuracy, validation_kanji_accuracy = _run_generator_epoch(
                    model, validation_loader, None, device
                )
            else:
                train_loss, train_accuracy, train_kanji_accuracy = _run_epoch(
                    model, train_loader, optimizer, device, skeleton_to_id
                )
                validation_loss, validation_accuracy, validation_kanji_accuracy = _run_epoch(
                    model, validation_loader, None, device, skeleton_to_id
                )
            metrics = {
                "epoch": epoch,
                "stage1/train_loss": train_loss,
                "stage1/train_skeleton_accuracy": train_accuracy,
                "stage1/train_kanji_skeleton_accuracy": train_kanji_accuracy,
                "stage1/validation_loss": validation_loss,
                "stage1/validation_skeleton_accuracy": validation_accuracy,
                "stage1/validation_kanji_skeleton_accuracy": validation_kanji_accuracy,
            }
            run.log(metrics, step=epoch)
            print(metrics)
            selection_accuracy = validation_accuracy if generator else validation_kanji_accuracy
            if selection_accuracy > best_accuracy + min_delta:
                best_accuracy = selection_accuracy
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    output_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    stage_config,
                    {
                        "skeleton_to_id": skeleton_to_id,
                        "id_to_skeleton": id_to_skeleton,
                        **({"generator_tokens": GENERATOR_TOKENS} if generator else {}),
                    },
                    config,
                )
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print({"stage1/early_stopping_epoch": epoch, "stage1/best_epoch": best_epoch})
                break
        checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        run.log(
            {
                ("stage1/best_validation_skeleton_accuracy" if generator
                 else "stage1/best_validation_kanji_skeleton_accuracy"): best_accuracy,
                "stage1/best_epoch": best_epoch,
                "stage1/stopped_epoch": epoch,
            }
        )
        import wandb

        artifact = wandb.Artifact(run_name, type="model")
        artifact.add_file(str(output_dir / "best.pt"))
        run.log_artifact(artifact)
        write_json(output_dir / "summary.json", {"git": git_metadata(), "data": summary})
    finally:
        run.finish()


if __name__ == "__main__":
    main()