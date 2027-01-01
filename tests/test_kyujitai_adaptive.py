from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
import yaml
from PIL import Image
from torch import nn

from src.two_stage.evaluate import (
    build_class_components_rows, build_component_frequency_rows, evaluate_end_to_end, evaluate_oracle,
)
from src.two_stage.evaluate_kyujitai_adaptive import main as evaluate_main
from src.two_stage.data.pipeline import expand_filled_marker_instances
from src.two_stage.experiment import load_config
from src.two_stage.kyujitai_adaptive import (
    adaptive_stage1_epoch, adaptive_vocabulary, additional_single_components, checkpoint_digest,
    choose_teacher, fixed_teacher_records,
    train_adaptive_stage1,
)
from src.two_stage.pipeline.reconstruct import ReverseIDSIndex


def form(ids: str, skeleton: list[str], components: list[str], positions: list[str], depth: int) -> dict:
    return {"ids_full": ids, "skeleton": skeleton, "components": components,
            "slot_positions": positions, "depth": depth, "has_ids": True}


def record(path: str) -> dict:
    old = form("⿱木火", ["⿱", "□", "□"], ["木", "火"], ["⿱:0", "⿱:1"], 1)
    new = form("⿰木火", ["⿰", "□", "□"], ["木", "火"], ["⿰:0", "⿰:1"], 1)
    return {"image_path": path, "char": "明", "codepoint": "U+660E", **old,
            "old_form": old, "new_form": new, "is_old_form_target": True}


class FixedClassifier(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return torch.tensor([[0.0, 3.0]], device=images.device).repeat(len(images), 1)


class FixedFiller(nn.Module):
    input_bias = "none"

    def __init__(self) -> None:
        super().__init__()
        self.skeleton_position_embedding = torch.zeros(1, 3, 2)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(len(images), input_ids.shape[1], 2, device=images.device)
        logits[:, :, 0] = 2.0
        if input_ids.shape[1] > 2:
            logits[:, 2, 0] = 0.0
            logits[:, 2, 1] = 2.0
        return logits


class AdaptiveTests(unittest.TestCase):
    def test_teacher_selection_and_training_only_vocabulary(self) -> None:
        item = record("a")
        self.assertEqual(choose_teacher(item, item["old_form"]["skeleton"]), "old")
        self.assertEqual(choose_teacher(item, item["new_form"]["skeleton"]), "new")
        self.assertEqual(choose_teacher(item, ["□"]), "forced_old")
        self.assertEqual(choose_teacher(item, ["□"], finetuning=True), "new")
        same = record("b")
        same["new_form"] = {**same["new_form"], "skeleton": same["old_form"]["skeleton"]}
        self.assertEqual(choose_teacher(same, same["old_form"]["skeleton"]), "new")
        normal = record("c")
        normal["is_old_form_target"] = False
        self.assertEqual(choose_teacher(normal, ["□"]), "normal")
        fixed, counts = fixed_teacher_records([item, same, normal], {
            "a": ["□"], "b": same["old_form"]["skeleton"], "c": ["□"],
        })
        self.assertEqual(counts, {"normal": 1, "old": 0, "new": 1, "forced_old": 1})
        self.assertEqual([row["teacher_variant"] for row in fixed], ["old", "new", "old"])
        vocab, _ = adaptive_vocabulary([item])
        self.assertEqual(len(vocab), 2)
        self.assertNotIn(json.dumps(["□"], ensure_ascii=False), vocab)
        with self.assertRaises(KeyError):
            fixed_teacher_records([record("missing")], {})

    def test_additional_components_include_both_forms_only_for_target_classes(self) -> None:
        item = record("a")
        item["old_form"] = form("旧", ["□"], ["旧"], ["ROOT:0"], 0)
        item["new_form"] = form("新", ["□"], ["新"], ["ROOT:0"], 0)
        other = record("b")
        other["is_old_form_target"] = False
        other["new_form"] = form("他", ["□"], ["他"], ["ROOT:0"], 0)
        self.assertEqual(additional_single_components([item, other], {"旧"}), {"新"})
        item["new_form"]["components"] = ["新", "他"]
        with self.assertRaisesRegex(ValueError, "Single-slot IDS"):
            additional_single_components([item], set())

    def test_stage1_mode_switch_and_validation_rules(self) -> None:
        class Probe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.logits = nn.Parameter(torch.tensor([0.0, 2.0]))
                self.calls = []

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                self.calls.append((self.training, torch.is_grad_enabled()))
                return self.logits.unsqueeze(0).repeat(len(images), 1)

        item = record("a")
        vocab = {json.dumps(item["old_form"]["skeleton"], ensure_ascii=False): 0,
                 json.dumps(item["new_form"]["skeleton"], ensure_ascii=False): 1}
        reverse = {0: item["old_form"]["skeleton"], 1: item["new_form"]["skeleton"]}
        batch = {"image": torch.zeros(1, 3, 2, 2), "char": ["明"]}
        model = Probe()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        adaptive_stage1_epoch(model, [batch], optimizer, torch.device("cpu"), vocab, reverse, {"明": item}, "finetune")
        self.assertEqual(model.calls, [(False, False), (True, True)])
        _, pre_accuracy = adaptive_stage1_epoch(model, [batch], None, torch.device("cpu"), vocab, reverse,
                                               {"明": item}, "pretrain")
        _, fine_accuracy = adaptive_stage1_epoch(model, [batch], None, torch.device("cpu"), vocab, reverse,
                                                {"明": item}, "finetune")
        self.assertEqual((pre_accuracy, fine_accuracy), (0.0, 1.0))

    def test_pretraining_exclusion_checkpoint_and_optimizer_reset(self) -> None:
        class FakeModel(nn.Module):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.0))

        class FakeLoader:
            def __init__(self, records: list[dict]) -> None:
                self.records = records
                self.collate_fn = None

        target = record("target")
        normal = record("normal")
        normal["char"] = "野"
        normal["is_old_form_target"] = False
        validation = record("validation")
        validation["char"] = "空"
        seen = []

        def fake_epoch(model, data_loader, optimizer, device, vocab, inverse, classes, phase):
            if optimizer is not None:
                seen.append((phase, [r["image_path"] for r in data_loader.records],
                             float(model.weight.detach()), optimizer))
                with torch.no_grad():
                    model.weight.add_(1)
            return 0.1, 0.5

        config = {
            "stage1": {"epochs": 1, "batch_size": 2, "learning_rate": 0.001, "weight_decay": 0.0,
                       "dropout": 0.0, "pretrained": False},
            "data": {"image_size": 4, "num_workers": 0},
        }
        with tempfile.TemporaryDirectory() as temporary, \
             patch("src.two_stage.kyujitai_adaptive.Stage1SkeletonClassifier", FakeModel), \
             patch("src.two_stage.kyujitai_adaptive.loader", side_effect=lambda records, *args: FakeLoader(records)), \
             patch("src.two_stage.kyujitai_adaptive.adaptive_stage1_epoch", side_effect=fake_epoch):
            train_adaptive_stage1(config, {"train": [target, normal], "validation": [validation]},
                                  torch.device("cpu"), Path(temporary), MagicMock())
            self.assertEqual(json.loads((Path(temporary) / "pretrain_history.json").read_text())["best_epoch"], 1)
            self.assertEqual(json.loads((Path(temporary) / "finetune_history.json").read_text())["best_epoch"], 1)
        self.assertEqual(seen[0][:3], ("pretrain", ["normal"], 0.0))
        self.assertEqual(seen[1][:3], ("finetune", ["target", "normal"], 1.0))
        self.assertIsNot(seen[0][3], seen[1][3])

    def test_stage2_fixes_train_and_validation_and_selects_all_slot_accuracy(self) -> None:
        from src.two_stage.train_stage2 import main as train_main

        class FakeFiller(nn.Module):
            def __init__(self, **kwargs) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            (output / "stage1").mkdir(parents=True)
            (output / "stage1" / "best.pt").write_bytes(b"synthetic-checkpoint")
            paths = [root / f"{index}.png" for index in range(3)]
            for path in paths:
                Image.new("RGB", (4, 4), "white").save(path)
            items = [record(str(path)) for path in paths]
            for item in items:
                item["new_form"] = form("明", ["□"], ["明"], ["ROOT:0"], 0)
            unseen = record(str(root / "unseen.png"))
            unseen["char"] = "仮"
            unseen["new_form"] = form("仮", ["□"], ["仮"], ["ROOT:0"], 0)
            splits = {"train": [items[0]], "validation": [items[1]], "test": [items[2], unseen]}
            config = load_config(Path("configs") / "two_stage_kyujitai_adaptive_vit.yaml")
            config["experiment"]["output_dir"] = str(output)
            config["data"].update({"image_size": 4, "num_workers": 0, "lazy_slot_instances": True})
            config["stage2"]["epochs"] = 2
            vocab = {"id_to_skeleton": {0: items[0]["old_form"]["skeleton"],
                                        1: items[0]["new_form"]["skeleton"]}}
            epochs = [(0.1, 0.1, 0.1, 0.1), (0.1, 0.8, 0.1, 0.1),
                      (0.1, 0.1, 0.1, 0.1), (0.1, 0.7, 0.1, 0.9)]
            args = ["train", "--config", str(root / "config.yaml"), "--device", "cpu"]
            with patch.object(sys, "argv", args), \
                 patch.dict(sys.modules, {"wandb": MagicMock()}), \
                 patch("src.two_stage.train_stage2.load_config", return_value=config), \
                 patch("src.two_stage.train_stage2.prepare_data", return_value=(splits, None, {})), \
                 patch("src.two_stage.evaluate.load_stage1_checkpoint", return_value=(FixedClassifier(), vocab)), \
                 patch("src.two_stage.train_stage2.load_eligible_leaves", return_value={"木", "火"}), \
                 patch("src.two_stage.train_stage2.Stage2SlotFiller", FakeFiller), \
                 patch("src.two_stage.train_stage2.slot_loader", return_value=[]) as make_loader, \
                 patch("src.two_stage.train_stage2.start_wandb", return_value=MagicMock()), \
                 patch("src.two_stage.train_stage2._run_epoch", side_effect=epochs):
                train_main()
            self.assertEqual(len(make_loader.call_args_list), 2)
            self.assertTrue(all(call.kwargs["lazy"] for call in make_loader.call_args_list))
            checkpoint = torch.load(output / "stage2" / "best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["epoch"], 1)
            component_vocab = checkpoint["vocabularies"]["component_vocab"]
            self.assertTrue({"明", "仮", "木", "火"} <= set(component_vocab))
            instances = expand_filled_marker_instances(
                splits["train"][0], checkpoint["vocabularies"]["input_vocab"], component_vocab
            )
            self.assertEqual(len(instances), 1)
            self.assertEqual(instances[0]["target_id"], component_vocab["明"])
            additions = json.loads((output / "stage2" / "additional_single_components.json").read_text(encoding="utf-8"))
            self.assertEqual(set(additions["components"]), {"明", "仮"})
            counts = json.loads((output / "stage2" / "teacher_counts.json").read_text(encoding="utf-8"))
            self.assertEqual(counts["splits"]["train"]["new"], 1)
            self.assertEqual(counts["splits"]["validation"]["new"], 1)
            with (output / "stage2" / "teacher_assignments.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual([row["teacher_choice"] for row in csv.DictReader(handle)], ["new", "new"])

    def test_oracle_dual_and_old_only_and_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (4, 4), "white").save(path)
            item = record(str(path))
            fixed, _ = fixed_teacher_records([item], {str(path): item["new_form"]["skeleton"]})
            index = ReverseIDSIndex({"⿰木火": ["明"], "⿱木火": ["明"]})
            vocab = {"□": 0, "<FILLED>": 1, "⿰": 2, "⿱": 3}
            confidence: list[dict] = []
            metrics, rows = evaluate_oracle(
                FixedFiller(), fixed, index, vocab, {"木": 0, "火": 1}, 4, torch.device("cpu"),
                compare_ids=True, adaptive=True, confidence_rows=confidence,
            )
            e2e = evaluate_end_to_end(
                FixedFiller(), fixed, {str(path): item["new_form"]["skeleton"]}, index, vocab,
                {"木": 0, "火": 1}, 4, torch.device("cpu"), compare_ids=True, adaptive=True,
            )
            self.assertEqual(metrics["overall"]["char.accuracy_oracle"], 100.0)
            self.assertEqual(metrics["overall"]["char.accuracy_oracle_old_only"], 0.0)
            self.assertTrue(e2e[0]["character_correct"])
            self.assertFalse(e2e[0]["old_character_correct"])
            self.assertEqual(rows[0]["correct_slots"], 2)
            self.assertEqual([entry["target_rank"] for entry in confidence], [1, 1])
            self.assertAlmostEqual(confidence[0]["predicted_probability"], torch.softmax(torch.tensor([2., 0.]), 0)[0].item())
            self.assertEqual(confidence[1]["slot_position"], "⿰:1")

    def test_component_report_handles_variable_teacher_slot_counts(self) -> None:
        rows = [
            {"char": "明", "has_ids": True, "teacher_variant": "new", "components": ["木"],
             "slot_positions": ["ROOT:0"], "predicted_components": ["木"]},
            {"char": "明", "has_ids": True, "teacher_variant": "old", "components": ["木", "火"],
             "slot_positions": ["⿱:0", "⿱:1"], "predicted_components": ["木", "火"]},
        ]
        result = build_class_components_rows(rows, [{"components": ["木"], "slot_positions": ["ROOT:0"]}])
        self.assertEqual(len(result), 3)
        self.assertEqual({row["teacher_variant"] for row in result}, {"old", "new"})

    def test_component_frequency_accepts_multicharacter_ids_terminals(self) -> None:
        rows = [{"char": "明", "has_ids": True, "components": ["&CDP-1234;", "木"],
                 "predicted_components": ["&CDP-1234;", "木"]}]
        frequencies, bands = build_component_frequency_rows(rows, [])
        self.assertEqual({row["component"] for row in frequencies}, {"&CDP-1234;", "木"})
        self.assertEqual(bands["freq_unseen"]["stage2.slot_accuracy"], 100.0)

    def test_evaluator_writes_reports_and_eval_teacher_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            (output / "stage1").mkdir(parents=True)
            (output / "stage2").mkdir()
            stage1 = output / "stage1" / "best.pt"
            stage1.write_bytes(b"synthetic-checkpoint")
            (output / "stage2" / "best.pt").write_bytes(b"synthetic-checkpoint")
            paths = [root / f"{index}.png" for index in range(5)]
            for path in paths:
                Image.new("RGB", (4, 4), "white").save(path)
            items = [record(str(path)) for path in paths]
            splits = {"train": [items[0]], "validation": [items[1]], "test": [items[2]],
                      "test_seen": [items[3]], "document_1": [items[4]]}
            with (output / "stage2" / "teacher_assignments.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["split", "image_path", "teacher_choice"])
                writer.writeheader()
                writer.writerow({"split": "train", "image_path": str(paths[0]), "teacher_choice": "new"})
            (output / "stage2" / "teacher_counts.json").write_text(json.dumps({
                "stage1_checkpoint_sha256": checkpoint_digest(stage1),
                "splits": {"train": {"new": 1}, "validation": {"new": 1}},
            }), encoding="utf-8")
            config = load_config(Path("configs") / "two_stage_kyujitai_adaptive_vit.yaml")
            config["experiment"]["output_dir"] = str(output)
            config["data"].update({"image_size": 4, "num_workers": 0})
            config["tracking"]["result_yaml"] = str(output / "result.yaml")
            summary = {"new_split": {"excluded_documents": ["1"], "document_unique_characters": {"1": []}},
                       "split_classes": {}, "split_samples": {}}
            stage1_vocab = {
                "skeleton_to_id": {json.dumps(items[0]["old_form"]["skeleton"], ensure_ascii=False): 0,
                                   json.dumps(items[0]["new_form"]["skeleton"], ensure_ascii=False): 1},
                "id_to_skeleton": {0: items[0]["old_form"]["skeleton"], 1: items[0]["new_form"]["skeleton"]},
            }
            stage2_vocab = {"input_vocab": {"□": 0, "<FILLED>": 1, "⿰": 2, "⿱": 3},
                            "component_vocab": {"木": 0, "火": 1}}
            index = ReverseIDSIndex({"⿰木火": ["明"], "⿱木火": ["明"]})
            args = ["evaluate", "--config", str(root / "config.yaml"), "--device", "cpu"]
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.evaluate_kyujitai_adaptive.load_config", return_value=config), \
                 patch("src.two_stage.evaluate_kyujitai_adaptive.prepare_data", return_value=(splits, index, summary)), \
                 patch("src.two_stage.evaluate_kyujitai_adaptive.load_stage1_checkpoint",
                       return_value=(FixedClassifier(), stage1_vocab)), \
                 patch("src.two_stage.evaluate_kyujitai_adaptive.load_stage2_checkpoint",
                       return_value=(FixedFiller(), stage2_vocab)):
                evaluate_main()
            metrics = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["metrics"]["overall"]["char.accuracy_oracle"], 100.0)
            self.assertEqual(metrics["metrics"]["overall"]["char.accuracy_oracle_old_only"], 0.0)
            self.assertEqual(metrics["teacher_counts"]["document_1"]["new"], 1)
            self.assertTrue((output / "seen" / "slot_confidence.csv").is_file())
            self.assertTrue((output / "component_frequencies.csv").is_file())
            result = yaml.safe_load((output / "result.yaml").read_text(encoding="utf-8"))
            self.assertTrue(any("accuracy_oracle_old_only" in row["key"] for row in result["metrics"]))
            self.assertTrue(any(row["key"] == "gzsl.kanji.char.accuracy_e2e" for row in result["metrics"]))


if __name__ == "__main__":
    unittest.main()
