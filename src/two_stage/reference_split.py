from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def verify_checkpoint_config(path: Path, config: dict[str, Any]) -> None:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved = checkpoint["experiment_config"]
    for section in ("experiment", "data", "stage1", "stage2"):
        if saved[section] != config[section]:
            raise ValueError(f"{path}: saved {section} differs from the reference configuration.")


def verify_reference_split(
    splits: dict[str, list[dict[str, Any]]], summary: dict[str, Any], config: dict[str, Any],
    reference_dir: Path, fingerprint_file: Path,
) -> dict[str, Any]:
    manifest = json.loads((reference_dir / "split_manifest.json").read_text(encoding="utf-8"))
    baseline = json.loads((reference_dir / "summary.json").read_text(encoding="utf-8"))["data"]
    experiment = config["experiment"]
    if manifest["seed"] != int(experiment["seed"]) or manifest["split_mode"] != experiment["split"]:
        raise ValueError(f"Split seed or mode differs from {reference_dir}.")
    classes = {
        name: sorted({record.get("codepoint", f"U+{ord(record['char']):04X}") for record in records})
        for name, records in splits.items()
    }
    if classes != manifest["classes"] or summary["split_samples"] != baseline["split_samples"]:
        raise ValueError(f"Reconstructed split classes or sample counts differ from {reference_dir}.")
    if summary["split_classes"] != baseline["split_classes"]:
        raise ValueError(f"Reconstructed class counts differ from {reference_dir}.")
    root = Path(config["data"]["root"])
    from src.two_stage.experiment import resolve_path

    root = resolve_path(str(root))
    digest = hashlib.sha256()
    for name in sorted(splits):
        digest.update((name + "\0").encode("utf-8"))
        for path in sorted(str(Path(record["image_path"]).relative_to(root)) for record in splits[name]):
            digest.update((path.replace("\\", "/") + "\n").encode("utf-8"))
    value = digest.hexdigest()
    fingerprint_file.parent.mkdir(parents=True, exist_ok=True)
    if fingerprint_file.exists():
        existing = json.loads(fingerprint_file.read_text(encoding="utf-8"))
        if existing["sha256"] != value:
            raise ValueError("Reconstructed image assignments differ between run stages.")
    else:
        with fingerprint_file.open("x", encoding="utf-8") as handle:
            json.dump({"sha256": value}, handle)
    return {
        "reference_dir": str(reference_dir),
        "classes_and_counts_match": True,
        "reconstructed_paths_sha256": value,
        "original_sample_membership_verifiable": False,
        "note": "Original manifest does not contain individual image assignments.",
    }
