from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.two_stage.data.pipeline import IMAGE_MEAN, IMAGE_STD, image_to_tensor
from src.two_stage.experiment import ROOT, load_config, prepare_data, resolve_path
from src.two_stage.region_bias import crop_resize_regions, skeleton_slot_regions


INDEX_FIELDS = (
    "number", "character", "codepoint", "slot", "parent_operator", "component",
    "image_path", "x0", "y0", "x1", "y1", "filename",
)


def select_samples(records: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    eligible = sorted(
        (record for record in records if record["has_ids"] and record["depth"] >= 1),
        key=lambda record: record["image_path"],
    )
    if len(eligible) < count:
        raise ValueError(f"Need {count} eligible unseen test records, found {len(eligible)}.")
    return random.Random(seed).sample(eligible, count)


def _safe_filename_part(value: str) -> str:
    if not value or value in {".", ".."} or any(
        ord(char) < 32 or char in '<>:"/\\|?*' for char in value
    ) or value[-1] in {" ", "."}:
        return "_".join(f"U+{ord(char):04X}" for char in value) or "EMPTY"
    return value


def make_index(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, record in enumerate(records, start=1):
        regions = skeleton_slot_regions(record["skeleton"])
        components = record["components"]
        positions = record["slot_positions"]
        if len(regions) != len(components) or len(regions) != len(positions):
            raise ValueError(f"Slot metadata does not match skeleton: {record['image_path']}")
        for slot, (region, component, position) in enumerate(zip(regions, components, positions)):
            parent = position.rsplit(":", 1)[0]
            filename = (
                f"{number:03d}_{_safe_filename_part(record['char'])}_{record['codepoint']}"
                f"_slot{slot}_{_safe_filename_part(parent)}_{_safe_filename_part(component)}.png"
            )
            rows.append(dict(zip(INDEX_FIELDS, (
                number, record["char"], record["codepoint"], slot, parent, component,
                record["image_path"], *region, filename,
            ))))
    names = [row["filename"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Generated filenames are not unique.")
    return rows


def save_samples(
    records: list[dict[str, Any]],
    output_dirs: dict[str, Path],
    image_size: int,
    margin: float,
) -> int:
    if set(output_dirs) != {"stretch", "pad"}:
        raise ValueError("Both stretch and pad output directories are required.")
    if output_dirs["stretch"].resolve() == output_dirs["pad"].resolve():
        raise ValueError("Stretch and pad output directories must differ.")
    rows = make_index(records)
    for directory in output_dirs.values():
        for name in ("index.csv", *(row["filename"] for row in rows)):
            path = directory / name
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(3, 1, 1)
    row_index = 0
    for record in records:
        image = image_to_tensor(record["image_path"], image_size)
        regions = skeleton_slot_regions(record["skeleton"])
        region_tensor = torch.tensor(regions, dtype=image.dtype)
        images = image.unsqueeze(0).expand(len(regions), -1, -1, -1)
        for resize, directory in output_dirs.items():
            crops = crop_resize_regions(images, region_tensor, image_size, margin, resize)
            for slot, crop in enumerate(crops):
                pixels = ((crop * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
                array = pixels.permute(1, 2, 0).contiguous().numpy()
                path = directory / rows[row_index + slot]["filename"]
                with path.open("xb") as handle:
                    Image.fromarray(array).save(handle, format="PNG")
        row_index += len(regions)

    for directory in output_dirs.values():
        with (directory / "index.csv").open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def verify_manifest(path: Path, splits: dict[str, list[dict[str, Any]]], seed: int) -> None:
    with path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest["seed"] != seed or manifest["split_mode"] != "unseen_character_gzsl":
        raise ValueError(f"Unexpected split metadata: {path}")
    for split_name, records in splits.items():
        actual = sorted({record["codepoint"] for record in records})
        if actual != manifest["classes"][split_name]:
            raise ValueError(f"Reconstructed {split_name} classes differ from {path}.")


def main() -> None:
    stretch_config = load_config(ROOT / "configs" / "two_stage_m4c_region_bias.yaml")
    pad_config = load_config(ROOT / "configs" / "two_stage_m4c_pad_ablation.yaml")
    experiment = stretch_config["experiment"]
    stage2 = stretch_config["stage2"]
    for key in ("seed", "split", "train_ratio", "validation_ratio", "seen_test_ratio",
                "max_classes", "max_samples_per_class"):
        if experiment[key] != pad_config["experiment"][key]:
            raise ValueError(f"Experiment configurations differ in {key}.")
    if stretch_config["data"] != pad_config["data"]:
        raise ValueError("Experiment data configurations differ.")
    if (
        experiment["seed"] != 42
        or experiment["split"] != "unseen_character_gzsl"
        or stretch_config["data"]["image_size"] != 128
        or stage2.get("input_bias") != "region"
        or pad_config["stage2"].get("input_bias") != "region"
        or stage2.get("input_bias_margin") != 0.1
        or pad_config["stage2"].get("input_bias_margin") != 0.1
        or stage2.get("input_bias_resize", "stretch") != "stretch"
        or pad_config["stage2"].get("input_bias_resize", "stretch") != "pad"
    ):
        raise ValueError("Experiment configurations do not match the requested visualization.")
    output_dirs = {
        "stretch": resolve_path(experiment["output_dir"]) / "input_image_samples",
        "pad": resolve_path(pad_config["experiment"]["output_dir"]) / "input_image_samples",
    }
    print("Reconstructing dataset and unseen test split...", flush=True)
    splits, _, _ = prepare_data(stretch_config)
    for config in (stretch_config, pad_config):
        manifest = resolve_path(config["experiment"]["output_dir"]) / "split_manifest.json"
        verify_manifest(manifest, splits, 42)
    records = select_samples(splits["test"], 100, 42)
    del splits
    print("Generating images for 100 unseen test records...", flush=True)
    count = save_samples(records, output_dirs, 128, 0.1)
    print(f"Saved {count} slot images per method for {len(records)} records.")
    for resize, directory in output_dirs.items():
        print(f"{resize}: {directory}")


if __name__ == "__main__":
    main()
