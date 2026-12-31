from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.two_stage.experiment import load_config, resolve_path, write_json
from src.two_stage.reference_split import verify_checkpoint_config


NOTES = (
    "Encoder substitution changes capacity as well as architecture: ViT-B ~86M, ResNet-18 ~11.7M. "
    "Both use ImageNet pretraining. Stage 1 ViT uses lr=0.0001 vs F2 ResNet lr=0.0003; "
    "Stage 2 uses lr=0.0001 in both. Each condition is a single fixed-seed run; "
    "small differences cannot be separated from run-to-run variance. "
    "Report divergent loss or unusually early stopping when observed."
)


def differences(base: Any, actual: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(base, dict) and isinstance(actual, dict):
        result = {}
        for key in sorted(base.keys() | actual.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in base:
                result[path] = {"before": None, "after": actual[key]}
            elif key not in actual:
                result[path] = {"before": base[key], "after": None}
            else:
                result.update(differences(base[key], actual[key], path))
        return result
    return {} if base == actual else {prefix: {"before": base, "after": actual}}


def compare_reuse(metrics: dict[str, Any], baseline: dict[str, Any], condition: str) -> dict[str, Any]:
    if condition == "A":
        paths = [("overall", "stage2.slot_accuracy"), ("overall", "char.accuracy_oracle")]
        paths += [("by_depth", name, key) for name in sorted(baseline["by_depth"])
                  for key in ("stage2.slot_accuracy", "char.accuracy_oracle")]
    elif condition == "B":
        paths = [("stage1", "stage1.skeleton_accuracy"),
                 ("stage1", "stage1.kanji.skeleton_accuracy")]
        paths += [("stage1", "by_depth", name, "stage1.skeleton_accuracy")
                  for name in sorted(baseline["stage1"]["by_depth"])]
    else:
        raise ValueError(f"No baseline reuse check for condition {condition!r}")
    names = {"stage2.slot_accuracy", "char.accuracy_oracle"} if condition == "A" else {"stage1.skeleton_accuracy"}

    def collect(value: Any, path: tuple[str, ...]) -> None:
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            if key in names and isinstance(child, (int, float)):
                paths.append((*path, key))
            elif isinstance(child, dict):
                collect(child, (*path, key))

    collect(baseline["frequency_document"], ("frequency_document",))
    result = {}
    for path in paths:
        left, right = metrics, baseline
        for key in path:
            left, right = left[key], right[key]
        result[".".join(path)] = {"actual": left, "reference": right, "exact_match": left == right}
    return {"metrics": result, "matches": all(entry["exact_match"] for entry in result.values())}


def annotate(output: Path, base: dict[str, Any], config: dict[str, Any],
             baseline: dict[str, Any], condition: str) -> bool:
    summary_path, result_path = output / "summary.json", output / "result.yaml"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    comparison = compare_reuse(summary["metrics"], baseline, condition) if condition in {"A", "B"} else None
    details = {
        "interpretation": NOTES, "config_diff_from_f2": differences(base, config),
        "reuse_verification": comparison,
        "e2e_comparable_to_f2": comparison["matches"] if comparison is not None else None,
        "reconstructed_split_note": (
            "Seed-based reconstruction verified against saved class lists and counts; "
            "the original image-level assignments were not saved."
        ),
    }
    summary["comparison_context"] = details
    write_json(summary_path, summary)
    result = yaml.safe_load(result_path.read_text(encoding="utf-8"))
    result["comparison_context"] = details
    result_path.write_text(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), encoding="utf-8")
    if comparison is not None and not comparison["matches"]:
        print(f"WARNING: condition {condition} reuse check failed; e2e is not comparable.", flush=True)
    return comparison is None or bool(comparison["matches"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1, Stage 2, and combined ViT conditions.")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-a", type=Path, required=True)
    parser.add_argument("--output-b", type=Path, required=True)
    parser.add_argument("--output-c", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    base = load_config(args.base_config.resolve())
    reference = resolve_path(base["experiment"]["output_dir"])
    baseline_path = reference / "summary.json"
    stage1_f2, stage2_f2 = reference / "stage1" / "best.pt", reference / "stage2" / "best.pt"
    for path in (stage1_f2, stage2_f2, baseline_path, reference / "split_manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Required F2 reference not found: {path}")
    verify_checkpoint_config(stage1_f2, base)
    verify_checkpoint_config(stage2_f2, base)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["metrics"]
    outputs = [args.output_a.resolve(), args.output_b.resolve(), args.output_c.resolve()]
    log_dir = args.log_dir.resolve()
    for index, path in enumerate([*outputs, log_dir]):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
        if any(path == other or path in other.parents or other in path.parents
               for other in [*outputs, log_dir][:index]):
            raise ValueError("Output and log directories must be distinct and non-nested.")
        if path == reference or path in reference.parents or reference in path.parents:
            raise ValueError("Output and log directories must not overlap F2.")
    log_dir.mkdir(parents=True, exist_ok=False)
    events_path = log_dir / "events.jsonl"

    def event(condition: str, state: str, **details: Any) -> None:
        item = {"condition": condition, "state": state,
                "timestamp": datetime.now().astimezone().isoformat(), **details}
        with events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(item, ensure_ascii=False), flush=True)

    statuses: dict[str, bool] = {}
    configs = {}
    for condition, output in zip(("A", "B", "C"), outputs):
        settings = copy.deepcopy(base)
        settings["experiment"].update({
            "id": f"261228-vit-condition-{condition.lower()}",
            "title": f"F2 ViT region-pad condition {condition}",
            "output_dir": str(output), "reference_split_dir": str(reference),
            "split_fingerprint_file": str(log_dir / "split_fingerprint.json"),
        })
        if condition in {"A", "C"}:
            settings["stage1"].update({"encoder": "vit", "learning_rate": 0.0001})
        if condition in {"B", "C"}:
            settings["stage2"]["encoder"] = "vit"
        settings["tracking"].update({
            "wandb_dir": str(output), "result_id": f"261228-vit-condition-{condition.lower()}",
            "result_yaml": str(output / "result.yaml"),
        })
        configs[condition] = settings
    for condition, output in zip(("A", "B", "C"), outputs):
        if condition == "C" and (not statuses["A"] or not statuses["B"]):
            event(condition, "skipped", reason="A or B failed, or its reuse verification did not match F2.")
            statuses[condition] = False
            continue
        event(condition, "started")
        try:
            output.mkdir(parents=True, exist_ok=False)
            config_path = output / "config.yaml"
            config_path.write_text(yaml.safe_dump(configs[condition], allow_unicode=True, sort_keys=False),
                                   encoding="utf-8")
            stage1 = outputs[0] / "stage1" / "best.pt" if condition in {"A", "C"} else stage1_f2
            stage2 = outputs[1] / "stage2" / "best.pt" if condition in {"B", "C"} else stage2_f2
            commands = []
            if condition == "A":
                commands.append([sys.executable, "-m", "src.two_stage.train_stage1",
                                 "--config", str(config_path), "--device", args.device])
            if condition == "B":
                commands.append([sys.executable, "-m", "src.two_stage.train_stage2",
                                 "--config", str(config_path), "--device", args.device])
            commands.append([sys.executable, "-m", "src.two_stage.evaluate", "--config", str(config_path),
                             "--stage1-checkpoint", str(stage1), "--stage2-checkpoint", str(stage2),
                             "--device", args.device])
            with (output / "run.log").open("w", encoding="utf-8") as log:
                for command in commands:
                    log.write(subprocess.list2cmdline(command) + "\n")
                    log.flush()
                    environment = dict(os.environ)
                    environment["PYTHONIOENCODING"] = "utf-8"
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment)
            statuses[condition] = annotate(output, base, configs[condition], baseline, condition)
            event(condition, "succeeded" if statuses[condition] else "verification_failed",
                  log=str(output / "run.log"))
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            statuses[condition] = False
            event(condition, "failed", error=str(exc), log=str(output / "run.log"))
    if not all(statuses.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
