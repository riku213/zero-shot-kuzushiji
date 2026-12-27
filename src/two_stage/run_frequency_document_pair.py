from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.two_stage.experiment import load_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run conditions A and B sequentially.")
    parser.add_argument("--config-a", type=Path, required=True)
    parser.add_argument("--config-b", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    configs = [args.config_a.resolve(), args.config_b.resolve()]
    settings = [load_config(path) for path in configs]
    outputs = [resolve_path(setting["experiment"]["output_dir"]) for setting in settings]
    if outputs[0] == outputs[1] or outputs[0] in outputs[1].parents or outputs[1] in outputs[0].parents:
        raise ValueError("Conditions A and B must use separate output directories.")
    common_keys = ("seed", "seen_test_ratio", "max_classes", "max_samples_per_class",
                   "frequency_document_split", "kyujitai_adaptive")
    if (
        settings[0]["data"] != settings[1]["data"]
        or settings[0]["stage1"] != settings[1]["stage1"]
        or any(settings[0]["experiment"].get(k) != settings[1]["experiment"].get(k) for k in common_keys)
        or "frequency_document_split" not in settings[0]["experiment"]
    ):
        raise ValueError("Conditions A and B must share data, split, and Stage 1 settings.")
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing output directory: {path}")
    adaptive = bool(settings[0]["experiment"].get("kyujitai_adaptive", False))
    for config in configs:
        evaluator = "evaluate_kyujitai_adaptive" if adaptive else "evaluate"
        for module in ("train_stage1", "train_stage2", evaluator):
            command = [sys.executable, "-m", f"src.two_stage.{module}", "--config", str(config), "--device", args.device]
            print(f"Running {subprocess.list2cmdline(command)}", flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
