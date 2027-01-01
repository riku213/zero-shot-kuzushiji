from __future__ import annotations

import copy
import csv
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.two_stage.evaluate import build_per_class_accuracy_rows
from src.two_stage.evaluate_kyujitai_adaptive import _reports
from src.two_stage.mod3_split import load_snapshot, mod3_assignments, save_snapshot
from src.two_stage.new_split import split_frequency_records
from src.two_stage.new_split_evaluation import _write_class_reports
from src.two_stage.run_f2f_g1_g1a import make_config, run, run_logged


class F2fG1Tests(unittest.TestCase):
    def test_seen_report_includes_kana_and_post_holdout_train_count(self) -> None:
        training = [{"char": "あ", "components": ["あ"], "slot_positions": ["ROOT:0"]} for _ in range(3)]
        row = {"char": "あ", "image_path": "image", "has_ids": False, "depth": 0,
               "skeleton": ["□"], "components": ["あ"], "slot_positions": ["ROOT:0"],
               "slot_count": 1, "correct_slots": 1, "character_correct": True}
        e2e = [{"image_path": "image", "character_correct": True}]
        self.assertEqual(build_per_class_accuracy_rows([row], e2e, {"image": ["□"]}, training), [])
        result = build_per_class_accuracy_rows([row], e2e, {"image": ["□"]}, training, True)
        self.assertEqual(result[0]["train_samples_after_holdout"], 3)
        self.assertEqual(result[0]["component_novelty"], "all_known")

    def test_both_seen_report_writers_include_training_count(self) -> None:
        training = [{"char": "あ", "components": ["あ"], "slot_positions": ["ROOT:0"]} for _ in range(3)]
        row = {"char": "あ", "image_path": "image", "has_ids": False, "depth": 0,
               "skeleton": ["□"], "components": ["あ"], "slot_positions": ["ROOT:0"],
               "slot_count": 1, "correct_slots": 1, "character_correct": True,
               "old_character_correct": True, "teacher_variant": "new"}
        e2e = [{"image_path": "image", "character_correct": True, "old_character_correct": True}]
        with tempfile.TemporaryDirectory() as temporary, \
             patch("src.two_stage.new_split_evaluation.build_class_components_rows", return_value=[]), \
             patch("src.two_stage.evaluate_kyujitai_adaptive.build_class_components_rows", return_value=[]):
            root = Path(temporary)
            for name, writer in (("normal", _write_class_reports), ("adaptive", _reports)):
                directory = root / name
                directory.mkdir()
                writer(directory, [row], e2e, {"image": ["□"]}, training, True)
                with (directory / "per_class_accuracy.csv").open(encoding="utf-8-sig", newline="") as handle:
                    result = list(csv.DictReader(handle))
                self.assertEqual([(entry["character"], entry["train_samples_after_holdout"]) for entry in result],
                                 [("あ", "3")])

    def test_mod3_frequency_ties_and_stop(self) -> None:
        counts = Counter({"一": 1, "丁": 1, "七": 2, "万": 3, "丈": 4, "三": 5, "上": 6, "あ": 2})
        known, validation, unseen = mod3_assignments(counts, 4)
        self.assertEqual(unseen, ["一", "万"])
        self.assertEqual(validation, ["丁"])
        self.assertEqual(set(known), {"あ", "七", "丈", "三", "上"})
        with self.assertRaises(ValueError):
            mod3_assignments(counts, 100)

    def test_snapshot_reuses_exact_heldout_and_rejects_changed_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            by_char = {
                char: [{"char": char, "image_path": str(root / char / f"{n}.png")} for n in range(size)]
                for char, size in (("あ", 1), ("一", 2), ("二", 11), ("三", 2))
            }
            known, validation, unseen = ["あ", "一", "二"], [], ["三"]
            original = split_frequency_records(by_char, known, validation, unseen, 0.1, 42)
            path = root / "snapshot.json"
            save_snapshot(path, by_char, root, known, validation, unseen, original, 42, 0.1, 2)
            _, _, _, reused = load_snapshot(path, by_char, root, 42, 0.1, 2)
            for name in original:
                self.assertEqual({r["image_path"] for r in original[name]},
                                 {r["image_path"] for r in reused[name]})
            self.assertEqual(Counter(r["char"] for r in reused["test_seen"]), Counter({"一": 1, "二": 1}))
            changed = copy.deepcopy(by_char)
            changed["一"][0]["image_path"] += ".changed"
            with self.assertRaisesRegex(ValueError, "image paths differ"):
                load_snapshot(path, changed, root, 42, 0.1, 2)

    def test_config_uses_shared_snapshot_and_f2_parameters(self) -> None:
        base = {"experiment": {"frequency_document_split": {"target_unseen_samples": 5000}},
                "data": {}, "stage1": {"encoder": "resnet18"},
                "stage2": {"input_bias_resize": "pad"}, "evaluation": {}, "tracking": {}}
        root = Path("C:\\example")
        for name in ("F2f", "G1", "G1a"):
            config = make_config(base, name, root / name, root / "snapshot.json", root / "f2")
            self.assertEqual(config["stage1"], base["stage1"])
            self.assertEqual(config["stage2"], base["stage2"])
            self.assertEqual(config["experiment"]["kyujitai_adaptive"], name != "G1")
            if name != "F2f":
                options = config["experiment"]["frequency_document_split"]
                self.assertEqual(options["mod3_snapshot"], str(root / "snapshot.json"))
                self.assertEqual(options["mod3_reuse_only"], name == "G1a")
        low_memory = make_config(base, "G1", root / "G1", root / "snapshot.json", root / "f2", True)
        self.assertEqual(low_memory["data"], {"num_workers": 0, "lazy_slot_instances": True})
        self.assertEqual(base["data"], {})

    def test_subprocess_progress_is_streamed_before_exit_and_logged(self) -> None:
        captured = io.StringIO()
        log = io.StringIO()
        errors: list[BaseException] = []

        def execute() -> None:
            try:
                environment = dict(os.environ)
                environment["TQDM_ASCII"] = " .:-=+*#%@"
                run_logged([sys.executable, "-u", "-c",
                            "import time; from tqdm import tqdm; p=tqdm(total=2, mininterval=0); "
                            "p.update(1); time.sleep(2); p.update(1); p.close()"], log, environment)
            except BaseException as exc:
                errors.append(exc)

        with contextlib.redirect_stdout(captured):
            thread = threading.Thread(target=execute)
            thread.start()
            deadline = time.monotonic() + 10
            while "50%" not in captured.getvalue() and time.monotonic() < deadline and thread.is_alive():
                time.sleep(0.02)
            saw_early_progress = "50%" in captured.getvalue() and thread.is_alive()
            thread.join(timeout=15)
        self.assertFalse(thread.is_alive())
        self.assertFalse(errors)
        self.assertTrue(saw_early_progress)
        self.assertIn("50%", captured.getvalue())
        self.assertIn("50%", log.getvalue())
        self.assertIn("100%", log.getvalue())
        self.assertIn("\r", log.getvalue())
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(subprocess.CalledProcessError):
            run_logged([sys.executable, "-c", "raise SystemExit(3)"], io.StringIO(), dict(os.environ))

    def test_runner_continues_after_failure(self) -> None:
        base = {"experiment": {"output_dir": "f2", "frequency_document_split": {}},
                "data": {}, "stage1": {}, "stage2": {}, "evaluation": {}, "tracking": {}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch("src.two_stage.run_f2f_g1_g1a.load_config", return_value=base), \
                 patch("src.two_stage.run_f2f_g1_g1a.run_logged",
                       side_effect=[OSError("failure"), None, None, None, None, None, None]) as command:
                with self.assertRaises(SystemExit):
                    run(root / "base.yaml", root, "cpu")
            self.assertEqual(command.call_count, 7)
            event_path = next(root.glob("*_log_*")) / "events.jsonl"
            events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(e["condition"], e["state"]) for e in events], [
                ("F2f", "started"), ("F2f", "failed"), ("G1", "started"), ("G1", "succeeded"),
                ("G1a", "started"), ("G1a", "succeeded"),
            ])


if __name__ == "__main__":
    unittest.main()
