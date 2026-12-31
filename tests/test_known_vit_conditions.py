from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from src.two_stage.evaluate_known_classes import class_rows
from src.two_stage.experiment import load_config
from src.two_stage.models.stage2_filler import Stage2SlotFiller
from src.two_stage.reference_split import verify_checkpoint_config, verify_reference_split
from src.two_stage.region_bias import crop_resize_regions
from src.two_stage.run_vit_conditions import compare_reuse, differences, main


class KnownVitConditionsTests(unittest.TestCase):
    def test_vit_receives_padded_region_not_whole_image(self) -> None:
        model = Stage2SlotFiller(
            input_vocabulary_size=5, component_vocabulary_size=3, max_skeleton_length=3, pad_id=0,
            image_size=32, patch_size=16, d_model=16, encoder_layers=1, decoder_layers=1,
            attention_heads=4, feedforward_dim=32, dropout=0, pretrained=False, encoder="vit",
            input_bias="region", input_bias_margin=0.1, input_bias_resize="pad",
        ).eval()
        captured = []
        hook = model.image_encoder.register_forward_pre_hook(lambda module, args: captured.append(args[0].clone()))
        images = torch.randn(2, 3, 32, 32)
        regions = torch.tensor([[0., 0., 0.5, 1.], [0.5, 0., 1., 1.]])
        with torch.no_grad():
            logits = model(images, torch.tensor([[3, 1, 1], [3, 1, 1]]), regions=regions)
        hook.remove()
        self.assertEqual(tuple(logits.shape), (2, 3, 3))
        self.assertTrue(torch.equal(captured[0], crop_resize_regions(images, regions, 32, 0.1, "pad")))
        self.assertFalse(torch.equal(captured[0], images))
        with self.assertRaisesRegex(ValueError, "requires one region"):
            model(images, torch.tensor([[3, 1, 1], [3, 1, 1]]))

    def test_config_allows_vit_region(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text(yaml.safe_dump({"stage2": {
                "input_mode": "filled_marker", "glyph_code_mode": "none",
                "input_bias": "region", "input_bias_resize": "pad", "encoder": "vit",
            }}), encoding="utf-8")
            self.assertEqual(load_config(path)["stage2"]["encoder"], "vit")

    def test_pretrained_vit_region_uses_resized_patches(self) -> None:
        class FakeEncoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pos_embedding = torch.nn.Parameter(torch.zeros(1, 197, 768))
                self.dropout = torch.nn.Identity()
                self.layers = torch.nn.Identity()
                self.ln = torch.nn.Identity()

        class FakeBackbone(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_proj = torch.nn.Conv2d(3, 768, 16, 16)
                self.class_token = torch.nn.Parameter(torch.zeros(1, 1, 768))
                self.encoder = FakeEncoder()
                self.heads = torch.nn.Identity()

        import torchvision.models

        with patch.object(torchvision.models, "vit_b_16", return_value=FakeBackbone()):
            model = Stage2SlotFiller(
                input_vocabulary_size=5, component_vocabulary_size=3, max_skeleton_length=3, pad_id=0,
                image_size=32, patch_size=16, d_model=16, encoder_layers=1, decoder_layers=1,
                attention_heads=4, feedforward_dim=32, dropout=0, pretrained=True, encoder="vit",
                input_bias="region", input_bias_margin=0.1, input_bias_resize="pad",
            ).eval()
            captured = []
            hook = model.image_encoder.pretrained_backbone.conv_proj.register_forward_pre_hook(
                lambda module, args: captured.append(args[0].clone())
            )
            image = torch.randn(1, 3, 32, 32)
            region = torch.tensor([[0., 0., 0.5, 1.]])
            with torch.no_grad():
                logits = model(image, torch.tensor([[3, 1, 1]]), regions=region)
            hook.remove()
            self.assertEqual(tuple(logits.shape), (1, 3, 3))
            self.assertTrue(torch.equal(captured[0], crop_resize_regions(image, region, 32, 0.1, "pad")))

    def test_known_rows_include_kana_symbols_and_train_counts(self) -> None:
        def oracle(char, path, kanji):
            return {"char": char, "image_path": path, "has_ids": kanji, "skeleton": ["□"],
                    "slot_count": 1, "correct_slots": 1, "slot_exact": True,
                    "character_correct": True, "dictionary_hit": True}

        rows = [oracle("木", "a", True), oracle("あ", "b", False), oracle("。", "c", False)]
        e2e = [{"image_path": row["image_path"], "char": row["char"], "character_correct": True,
                "dictionary_hit": True, "predicted_skeleton": ["□"], "predicted_components": [row["char"]]}
               for row in rows]
        result = class_rows(rows, e2e, {row["image_path"]: ["□"] for row in rows},
                            [{"char": "木"}, {"char": "木"}, {"char": "あ"}, {"char": "。"}])
        by_char = {row["character"]: row for row in result}
        self.assertEqual(by_char["木"]["train_samples_after_holdout"], 2)
        self.assertEqual([by_char[c]["character_type"] for c in ("木", "あ", "。")],
                         ["kanji", "kana", "symbol"])
        self.assertEqual(by_char["あ"]["direct_correct_count"], 1)

    def test_reference_manifest_and_fingerprint_detect_changed_image_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference"
            reference.mkdir()
            (reference / "split_manifest.json").write_text(json.dumps({
                "seed": 42, "split_mode": "test", "classes": {"train": ["U+6728"]},
            }), encoding="utf-8")
            (reference / "summary.json").write_text(json.dumps({"data": {
                "split_samples": {"train": 1}, "split_classes": {"train": 1},
            }}), encoding="utf-8")
            config = {"data": {"root": str(root)}, "experiment": {"seed": 42, "split": "test"}}
            summary = {"split_samples": {"train": 1}, "split_classes": {"train": 1}}
            fingerprint = root / "fingerprint.json"
            first = {"train": [{"char": "木", "image_path": str(root / "a.png")}]}
            result = verify_reference_split(first, summary, config, reference, fingerprint)
            self.assertFalse(result["original_sample_membership_verifiable"])
            verify_reference_split(first, summary, config, reference, fingerprint)
            changed = {"train": [{"char": "木", "image_path": str(root / "b.png")}]}
            with self.assertRaisesRegex(ValueError, "assignments differ"):
                verify_reference_split(changed, summary, config, reference, fingerprint)

    def test_checkpoint_config_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            config = {"experiment": {"seed": 42}, "data": {}, "stage1": {}, "stage2": {}}
            torch.save({"experiment_config": config}, path)
            verify_checkpoint_config(path, config)
            changed = {**config, "experiment": {"seed": 43}}
            with self.assertRaisesRegex(ValueError, "saved experiment differs"):
                verify_checkpoint_config(path, changed)

    def test_comparison_and_config_diff(self) -> None:
        metrics = {
            "overall": {"stage2.slot_accuracy": 12., "char.accuracy_oracle": 5.},
            "by_depth": {"depth0": {"stage2.slot_accuracy": 3., "char.accuracy_oracle": 2.}},
            "stage1": {"stage1.skeleton_accuracy": 8., "stage1.kanji.skeleton_accuracy": 9.,
                       "by_depth": {"depth0": {"stage1.skeleton_accuracy": 10.}}},
            "frequency_document": {"main": {"test_seen": {"kanji": {
                "stage2.slot_accuracy": 4., "char.accuracy_oracle": 3., "stage1.skeleton_accuracy": 2.,
            }}}},
        }
        changed = json.loads(json.dumps(metrics))
        changed["frequency_document"]["main"]["test_seen"]["kanji"]["stage2.slot_accuracy"] = 5.
        self.assertFalse(compare_reuse(changed, metrics, "A")["matches"])
        self.assertTrue(compare_reuse(changed, metrics, "B")["matches"])
        self.assertEqual(differences({"stage1": {"encoder": "resnet18"}}, {"stage1": {"encoder": "vit"}}),
                         {"stage1.encoder": {"before": "resnet18", "after": "vit"}})

    def test_runner_continues_b_and_skips_c_after_a_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ref = root / "ref"
            for sub in ("stage1", "stage2"):
                (ref / sub).mkdir(parents=True)
                (ref / sub / "best.pt").write_bytes(b"test")
            (ref / "split_manifest.json").write_text("{}", encoding="utf-8")
            (ref / "summary.json").write_text(json.dumps({"metrics": {}}), encoding="utf-8")
            config = {"experiment": {"output_dir": str(ref)}, "stage1": {}, "stage2": {}, "tracking": {}}
            args = ["runner", "--base-config", str(root / "config.yaml"),
                    "--output-a", str(root / "a"), "--output-b", str(root / "b"),
                    "--output-c", str(root / "c"), "--log-dir", str(root / "log"), "--device", "cpu"]
            calls = []

            def execute(command, **kwargs):
                calls.append(command[2])
                if command[2].endswith("train_stage1"):
                    raise subprocess.CalledProcessError(1, command)

            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_vit_conditions.load_config", return_value=config), \
                 patch("src.two_stage.run_vit_conditions.verify_checkpoint_config"), \
                 patch("src.two_stage.run_vit_conditions.subprocess.run", side_effect=execute), \
                 patch("src.two_stage.run_vit_conditions.annotate", return_value=True):
                with self.assertRaises(SystemExit):
                    main()
            self.assertEqual(calls, ["src.two_stage.train_stage1", "src.two_stage.train_stage2",
                                     "src.two_stage.evaluate"])
            events = [json.loads(line) for line in (root / "log" / "events.jsonl").read_text().splitlines()]
            self.assertEqual([(e["condition"], e["state"]) for e in events],
                             [("A", "started"), ("A", "failed"), ("B", "started"),
                              ("B", "succeeded"), ("C", "skipped")])
            self.assertFalse((root / "c").exists())

    def test_runner_reuses_f2_and_combines_trained_stages(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ref = root / "ref"
            for sub in ("stage1", "stage2"):
                (ref / sub).mkdir(parents=True)
                (ref / sub / "best.pt").write_bytes(b"test")
            (ref / "split_manifest.json").write_text("{}", encoding="utf-8")
            (ref / "summary.json").write_text(json.dumps({"metrics": {}}), encoding="utf-8")
            config = {"experiment": {"output_dir": str(ref)},
                      "stage1": {"encoder": "resnet18", "learning_rate": 0.0003},
                      "stage2": {"encoder": "resnet18", "input_bias": "region", "input_bias_resize": "pad"},
                      "tracking": {}}
            args = ["runner", "--base-config", str(root / "config.yaml"),
                    "--output-a", str(root / "a"), "--output-b", str(root / "b"),
                    "--output-c", str(root / "c"), "--log-dir", str(root / "log"), "--device", "cpu"]
            calls = []
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_vit_conditions.load_config", return_value=config), \
                 patch("src.two_stage.run_vit_conditions.verify_checkpoint_config"), \
                 patch("src.two_stage.run_vit_conditions.subprocess.run",
                       side_effect=lambda command, **kwargs: calls.append(command)), \
                 patch("src.two_stage.run_vit_conditions.annotate", return_value=True):
                main()
            self.assertEqual([command[2] for command in calls], [
                "src.two_stage.train_stage1", "src.two_stage.evaluate",
                "src.two_stage.train_stage2", "src.two_stage.evaluate", "src.two_stage.evaluate",
            ])
            for command, stage1, stage2 in (
                (calls[1], root / "a" / "stage1" / "best.pt", ref / "stage2" / "best.pt"),
                (calls[3], ref / "stage1" / "best.pt", root / "b" / "stage2" / "best.pt"),
                (calls[4], root / "a" / "stage1" / "best.pt", root / "b" / "stage2" / "best.pt"),
            ):
                self.assertEqual(command[command.index("--stage1-checkpoint") + 1], str(stage1))
                self.assertEqual(command[command.index("--stage2-checkpoint") + 1], str(stage2))
            configs = [yaml.safe_load((root / name / "config.yaml").read_text(encoding="utf-8"))
                       for name in ("a", "b", "c")]
            self.assertEqual([cfg["stage1"]["encoder"] for cfg in configs], ["vit", "resnet18", "vit"])
            self.assertEqual([cfg["stage2"]["encoder"] for cfg in configs], ["resnet18", "vit", "vit"])
            self.assertTrue(all(cfg["stage2"]["input_bias_resize"] == "pad" for cfg in configs))


if __name__ == "__main__":
    unittest.main()
