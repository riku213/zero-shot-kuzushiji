from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from src.two_stage.data.pipeline import load_eligible_leaves
from src.two_stage.experiment import (
    DEFAULT_CONFIG,
    git_metadata,
    load_config,
    prepare_data,
    resolve_path,
    save_checkpoint,
    set_seed,
    slot_loader,
    stage2_vocabularies,
    start_wandb,
    write_split_manifest,
    write_json,
)
from src.two_stage.models.stage2_filler import Stage2SlotFiller, slot_only_cross_entropy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 2 using oracle skeletons and filled_marker inputs.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def _run_epoch(model, data_loader, optimizer, device: torch.device) -> tuple[float, float, float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    total_correct = 0
    focused_correct = 0
    focused_total = 0
    image_correct: dict[str, list[int]] = {}
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in tqdm(data_loader, desc="train" if training else "validation", leave=False):
            images = batch["image"].to(device)
            input_ids = batch["input_ids"].to(device)
            positions = batch["target_position"].to(device)
            targets = batch["target_id"].to(device)
            regions = batch.get("slot_region")
            logits = (
                model(images, input_ids, regions=regions.to(device))
                if regions is not None
                else model(images, input_ids)
            )
            loss = slot_only_cross_entropy(logits, positions, targets)
            predictions = logits[torch.arange(logits.shape[0], device=device), positions].argmax(dim=-1)
            correct = predictions.eq(targets)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * targets.numel()
            total += targets.numel()
            total_correct += int(correct.sum())
            has_ids = batch.get("has_ids", torch.ones_like(targets, dtype=torch.bool)).to(device).bool()
            depths = batch.get("depth", torch.ones_like(targets)).to(device)
            focused = has_ids & (depths >= 1)
            focused_total += int(focused.sum())
            focused_correct += int((correct & focused).sum())
            for image_path, is_correct in zip(batch["image_path"], correct.tolist()):
                counts = image_correct.setdefault(image_path, [0, 0])
                counts[0] += int(is_correct)
                counts[1] += 1
    exact_matches = sum(correct == count for correct, count in image_correct.values())
    return (
        total_loss / max(1, total),
        total_correct / max(1, total),
        exact_matches / max(1, len(image_correct)),
        focused_correct / max(1, focused_total),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())
    set_seed(int(config["experiment"]["seed"]))
    splits, _, summary = prepare_data(config)
    output_root = resolve_path(config["experiment"]["output_dir"])
    write_split_manifest(
        output_root / "split_manifest.json",
        splits,
        int(config["experiment"]["seed"]),
        str(config["experiment"].get("split", "random")),
    )
    if not splits["train"] or not splits["validation"]:
        raise ValueError("Stage 2 requires non-empty train and validation splits.")
    data_config = config["data"]
    stage_config = config["stage2"]
    adaptive = bool(config["experiment"].get("kyujitai_adaptive", False))
    device = torch.device(args.device)
    if adaptive:
        from src.two_stage.evaluate import load_stage1_checkpoint
        from src.two_stage.kyujitai_adaptive import checkpoint_digest, fixed_teacher_records, predict_skeletons

        stage1_path = output_root / "stage1" / "best.pt"
        if not stage1_path.is_file():
            raise FileNotFoundError(f"Stage 1 checkpoint not found: {stage1_path}")
        stage1_model, stage1_vocab = load_stage1_checkpoint(
            stage1_path, int(data_config["image_size"]), device
        )
        counts = {}
        for split_name in ("train", "validation"):
            predictions = predict_skeletons(
                stage1_model, stage1_vocab["id_to_skeleton"], splits[split_name],
                int(data_config["image_size"]), int(config["stage1"]["batch_size"]),
                int(data_config["num_workers"]), device,
            )
            splits[split_name], counts[split_name] = fixed_teacher_records(splits[split_name], predictions)
        del stage1_model
        import csv

        audit_path = output_root / "stage2" / "teacher_assignments.csv"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["split", "image_path", "teacher_choice"])
            writer.writeheader()
            for split_name in ("train", "validation"):
                writer.writerows({"split": split_name, "image_path": record["image_path"],
                                  "teacher_choice": record["teacher_choice"]} for record in splits[split_name])
        write_json(output_root / "stage2" / "teacher_counts.json", {
            "stage1_checkpoint_sha256": checkpoint_digest(stage1_path), "splits": counts,
        })
    leaf_set = load_eligible_leaves(
        resolve_path(data_config["radical_codes"]),
        resolve_path(data_config["render_metadata"]),
        resolve_path(data_config["image_root"]),
    )
    all_records = [record for split_name, split in splits.items() if split_name != "test_seen" for record in split]
    if adaptive:
        from src.two_stage.kyujitai_adaptive import additional_single_components

        additions = additional_single_components(all_records, leaf_set)
        leaf_set = leaf_set | additions
    input_vocab, component_vocab = stage2_vocabularies(leaf_set, all_records)
    pad_id = input_vocab["<PAD>"]
    max_skeleton_length = max(
        len(form["skeleton"])
        for record in all_records
        for form in ((record["old_form"], record["new_form"]) if adaptive else (record,))
    )
    if adaptive:
        missing = {
            part for record in all_records for form in (record["old_form"], record["new_form"])
            for part in form["components"] if part not in component_vocab
        }
        if missing:
            raise ValueError(f"Adaptive teacher components missing from Stage 2 vocabulary: {sorted(missing)}")
        write_json(output_root / "stage2" / "additional_single_components.json", {
            "components": sorted(additions),
        })
    model = Stage2SlotFiller(
        input_vocabulary_size=len(input_vocab),
        component_vocabulary_size=len(component_vocab),
        max_skeleton_length=max_skeleton_length,
        pad_id=pad_id,
        image_size=int(data_config["image_size"]),
        patch_size=int(stage_config["patch_size"]),
        d_model=int(stage_config["d_model"]),
        encoder_layers=int(stage_config["encoder_layers"]),
        decoder_layers=int(stage_config["decoder_layers"]),
        attention_heads=int(stage_config["attention_heads"]),
        feedforward_dim=int(stage_config["feedforward_dim"]),
        dropout=float(stage_config["dropout"]),
        pretrained=bool(stage_config["pretrained"]),
        encoder=str(stage_config.get("encoder", "vit")),
        encoder_feature_layer=str(stage_config.get("encoder_feature_layer", "layer3")),
        input_bias=str(stage_config.get("input_bias", "none")),
        input_bias_margin=float(stage_config.get("input_bias_margin", 0.1)),
        input_bias_resize=str(stage_config.get("input_bias_resize", "stretch")),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(stage_config["learning_rate"]),
        weight_decay=float(stage_config["weight_decay"]),
    )
    train_loader = slot_loader(
        splits["train"], input_vocab, component_vocab, int(data_config["image_size"]),
        int(stage_config["batch_size"]), int(data_config["num_workers"]), True, max_skeleton_length,
        str(stage_config.get("input_bias", "none")),
        lazy=bool(data_config.get("lazy_slot_instances", False)),
    )
    validation_loader = slot_loader(
        splits["validation"], input_vocab, component_vocab, int(data_config["image_size"]),
        int(stage_config["batch_size"]), int(data_config["num_workers"]), False, max_skeleton_length,
        str(stage_config.get("input_bias", "none")),
        lazy=bool(data_config.get("lazy_slot_instances", False)),
    )
    output_dir = resolve_path(config["experiment"]["output_dir"]) / "stage2"
    output_dir.mkdir(parents=True, exist_ok=True)
    run = start_wandb(config, "stage2-oracle-filled-marker")
    best_loss = float("inf")
    best_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = int(stage_config.get("early_stopping_patience", stage_config["epochs"]))
    min_delta = float(stage_config.get("early_stopping_min_delta", 0.0))
    model_config = dict(stage_config)
    model_config.update(
        {
            "image_size": int(data_config["image_size"]),
            "max_skeleton_length": max_skeleton_length,
            "pad_id": pad_id,
        }
    )
    vocabularies = {"input_vocab": input_vocab, "component_vocab": component_vocab}
    try:
        run.log(
            {
                **{
                    f"data/{split_name}_{unit}": count
                    for split_name, values in summary.items()
                    if split_name.startswith("split_")
                    for unit, count in values.items()
                },
                "vocab/input_tokens": len(input_vocab),
                "vocab/component_leaves": len(component_vocab),
            }
        )
        for epoch in range(1, int(stage_config["epochs"]) + 1):
            train_loss, train_accuracy, train_exact, train_focused_accuracy = _run_epoch(
                model, train_loader, optimizer, device
            )
            validation_loss, validation_accuracy, validation_exact, validation_focused_accuracy = _run_epoch(
                model, validation_loader, None, device
            )
            metrics = {
                "epoch": epoch,
                "stage2/train_loss": train_loss,
                "stage2/train_slot_accuracy": train_accuracy,
                "stage2/train_kanji_depth1plus_slot_accuracy": train_focused_accuracy,
                "stage2/train_slot_exact_match": train_exact,
                "stage2/validation_loss": validation_loss,
                "stage2/validation_slot_accuracy": validation_accuracy,
                "stage2/validation_kanji_depth1plus_slot_accuracy": validation_focused_accuracy,
                "stage2/validation_slot_exact_match": validation_exact,
            }
            run.log(metrics, step=epoch)
            print(metrics)
            selection_accuracy = validation_accuracy if adaptive else validation_focused_accuracy
            if selection_accuracy > best_accuracy + min_delta:
                best_accuracy = selection_accuracy
                best_loss = validation_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(
                    output_dir / "best.pt", model, optimizer, epoch, model_config, vocabularies, config
                )
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print({"stage2/early_stopping_epoch": epoch, "stage2/best_epoch": best_epoch})
                break
        checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        run.log(
            {
                "stage2/best_validation_loss": best_loss,
                ("stage2/best_validation_slot_accuracy" if adaptive
                 else "stage2/best_validation_kanji_depth1plus_slot_accuracy"): best_accuracy,
                "stage2/best_epoch": best_epoch,
                "stage2/stopped_epoch": epoch,
            }
        )
        import wandb

        artifact = wandb.Artifact("stage2-oracle-filled-marker", type="model")
        artifact.add_file(str(output_dir / "best.pt"))
        run.log_artifact(artifact)
        write_json(output_dir / "summary.json", {"git": git_metadata(), "data": summary})
    finally:
        run.finish()


if __name__ == "__main__":
    main()