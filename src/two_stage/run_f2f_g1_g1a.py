from __future__ import annotations

import argparse
import codecs
import copy
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import torch
import yaml

from src.two_stage.evaluate_known_classes import run_condition
from src.two_stage.experiment import load_config, resolve_path
from src.two_stage.reference_split import verify_checkpoint_config
from src.two_stage.run_vit_conditions import differences


def validate_f2(config_path: Path, output: Path, device: str) -> None:
    config = load_config(config_path)
    reference = resolve_path(config["experiment"]["output_dir"])
    for stage in ("stage1", "stage2"):
        verify_checkpoint_config(reference / stage / "best.pt", config)
    output.mkdir(parents=True, exist_ok=False)
    run_condition(config_path, output, torch.device(device), output / "split_fingerprint.json")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if not summary["comparison_matches"]:
        raise ValueError("F2 known-class metrics differ from the saved reference.")


def make_config(base: dict[str, Any], name: str, output: Path, g1_snapshot: Path,
                reference: Path, low_memory: bool = False) -> dict[str, Any]:
    config = copy.deepcopy(base)
    experiment = config["experiment"]
    experiment.update({
        "id": name, "title": name, "output_dir": str(output), "split_statistics": True,
        "kyujitai_adaptive": name != "G1",
    })
    if name == "F2f":
        experiment.update({
            "reference_split_dir": str(reference),
            "split_fingerprint_file": str(output / "f2_reference_validation" / "split_fingerprint.json"),
        })
    else:
        options = experiment["frequency_document_split"]
        options["mod3_snapshot"] = str(g1_snapshot)
        options["mod3_reuse_only"] = name == "G1a"
    config["evaluation"]["seen_include_all_classes"] = True
    if low_memory:
        config["data"].update({"num_workers": 0, "lazy_slot_instances": True})
    config["tracking"].update({
        "wandb_dir": str(output), "result_id": name, "result_yaml": str(output / f"{name}_result.yaml"),
    })
    return config


def run_logged(command: list[str], log: TextIO, environment: dict[str, str]) -> None:
    description = subprocess.list2cmdline(command)
    log.write(description + "\n")
    log.flush()
    print(f"Running {description}", flush=True)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=environment) as process:
        if process.stdout is None:
            raise RuntimeError("Subprocess output pipe was not created.")
        while chunk := process.stdout.read1(4096):
            text = decoder.decode(chunk)
            log.write(text)
            log.flush()
            encoding = sys.stdout.encoding or "utf-8"
            sys.stdout.write(text.encode(encoding, errors="backslashreplace").decode(encoding))
            sys.stdout.flush()
        remaining = decoder.decode(b"", final=True)
        if remaining:
            log.write(remaining)
            log.flush()
            encoding = sys.stdout.encoding or "utf-8"
            sys.stdout.write(remaining.encode(encoding, errors="backslashreplace").decode(encoding))
            sys.stdout.flush()
        returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def prefix_reports(output: Path, name: str) -> None:
    directories = [output, output / "seen", output / "stage1", output / "stage2",
                   output / "f2_reference_validation",
                   *sorted(output.glob("document_*"))]
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file() or path.suffix not in {".csv", ".json", ".yaml"} or path.name.startswith(name + "_"):
                continue
            destination = path.with_name(name + "_" + path.name)
            with path.open("rb") as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target)


def run(base_path: Path, outputs_root: Path, device: str, low_memory: bool = False) -> None:
    base = load_config(base_path)
    reference = resolve_path(base["experiment"]["output_dir"])
    if outputs_root == reference or reference in outputs_root.parents:
        raise ValueError("The output root must not be inside the F2 reference directory.")
    started = datetime.now().astimezone()
    date = started.strftime("%y%m%d")
    descriptions = {
        "F2f": "kyujitai_adaptive",
        "G1": "mod3_split",
        "G1a": "mod3_split_kyujitai_adaptive",
    }
    log_dir = outputs_root / f"{date}_F2f_G1_G1a_log_{started:%H%M%S_%f}"
    log_dir.mkdir(parents=True, exist_ok=False)
    snapshot: Path | None = None
    statuses: dict[str, bool] = {}

    def event(name: str, state: str, **details: Any) -> None:
        item = {"condition": name, "state": state, "timestamp": datetime.now().astimezone().isoformat(), **details}
        with (log_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(json.dumps(item, ensure_ascii=False), flush=True)

    for name, description in descriptions.items():
        condition_date = datetime.now().astimezone().strftime("%y%m%d")
        output = outputs_root / f"{condition_date}_{name}_{description}"
        event(name, "started", output=str(output))
        try:
            if name == "G1a" and snapshot is None:
                raise ValueError("G1 did not create an output directory for its split snapshot.")
            output.mkdir(parents=True, exist_ok=False)
            if name == "G1":
                snapshot = output / "G1_split_snapshot.json"
            config = make_config(base, name, output, snapshot or output / "unused.json", reference, low_memory)
            config_path = output / f"{name}_config.yaml"
            config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
            (output / f"{name}_config_diff_from_f2.json").write_text(
                json.dumps(differences(base, config), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            modules = ["train_stage1", "train_stage2",
                       "evaluate" if name == "G1" else "evaluate_kyujitai_adaptive"]
            environment = dict(os.environ)
            environment["PYTHONIOENCODING"] = "utf-8"
            environment.setdefault("TQDM_ASCII", " .:-=+*#%@")
            with (output / f"{name}_run.log").open("x", encoding="utf-8") as log:
                if name == "F2f":
                    command = [sys.executable, "-m", "src.two_stage.run_f2f_g1_g1a", "--validate-f2",
                               "--base-config", str(base_path), "--validation-output",
                               str(output / "f2_reference_validation"), "--device", device]
                    run_logged(command, log, environment)
                for module in modules:
                    command = [sys.executable, "-m", f"src.two_stage.{module}",
                               "--config", str(config_path), "--device", device]
                    run_logged(command, log, environment)
            prefix_reports(output, name)
            statuses[name] = True
            event(name, "succeeded")
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            statuses[name] = False
            event(name, "failed", error=str(exc))
    if not all(statuses.values()):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F2f, G1 and G1a sequentially.")
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--low-memory", action="store_true",
                        help="Use zero data workers and lazily construct Stage 2 slot instances.")
    parser.add_argument("--validate-f2", action="store_true")
    parser.add_argument("--validation-output", type=Path)
    args = parser.parse_args()
    base = args.base_config.resolve()
    if args.validate_f2:
        if args.validation_output is None:
            parser.error("--validation-output is required with --validate-f2")
        validate_f2(base, args.validation_output.resolve(), args.device)
    else:
        run(base, args.outputs_root.resolve(), args.device, args.low_memory)


if __name__ == "__main__":
    main()
