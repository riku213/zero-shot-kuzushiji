from __future__ import annotations

import csv
import copy
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from src.structured_codebook import parse_ids_expression
from src.two_stage.data.pipeline import split_records
from src.two_stage.evaluate import _flatten_labnote_metrics, evaluate_end_to_end, evaluate_oracle
from src.two_stage.experiment import prepare_data
from src.two_stage.new_split import prepare_new_split, split_frequency_records, verify_assignments
from src.two_stage.new_split_evaluation import evaluate_frequency_documents, recognition_paths
from src.two_stage.pipeline.reconstruct import ReverseIDSIndex
from src.two_stage.split_redesign_survey import frequency_split
from src.two_stage.split_scenarios_3 import select_known_count


class NewSplitTests(unittest.TestCase):
    def test_existing_config_keeps_legacy_split_path(self) -> None:
        config = {
            "data": {"root": ".", "ids_files": [], "radical_codes": "codes", "render_metadata": "metadata",
                     "image_root": ".", "max_ids_depth": 6},
            "experiment": {"seed": 42, "train_ratio": 0.8, "validation_ratio": 0.1,
                           "split": "unseen_character_gzsl", "seen_test_ratio": 0.1},
        }
        records = [{"char": "一"}]
        with patch("src.two_stage.experiment.prepare_class_records", return_value=(records, "reverse", {})), \
             patch("src.two_stage.experiment.split_records", return_value={"train": records}) as old_split, \
             patch("src.two_stage.new_split.prepare_new_split") as new_split:
            splits, reverse, _ = prepare_data(config)
        old_split.assert_called_once_with(records, 0.8, 0.1, 42, "unseen_character_gzsl", 0.1)
        new_split.assert_not_called()
        self.assertEqual((splits["train"], reverse), (records, "reverse"))

    def test_assignment_verification_and_known_holdout(self) -> None:
        counts = Counter({"あ": 4, "一": 10, "二": 4, "三": 2})
        target = 3
        known, validation, unseen = frequency_split(counts, select_known_count(counts, target))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "assignments.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["target_unseen_samples", "character", "split", "samples"])
                writer.writeheader()
                for group, chars in (("known", known), ("validation", validation), ("unseen", unseen)):
                    for character in chars:
                        writer.writerow({"target_unseen_samples": target, "character": character,
                                         "split": group, "samples": counts[character]})
            self.assertEqual(verify_assignments(counts, target, path), (known, validation, unseen))
            changed = counts.copy()
            changed["一"] += 1
            with self.assertRaises(ValueError):
                verify_assignments(changed, target, path)

        records = [{"char": char, "image_path": f"{char}/{n}"}
                   for char in ("一", "二", "三", "四", "五") for n in range(10)]
        old = split_records(records, 0.6, 0.2, 42, "unseen_character_gzsl", 0.1)
        old_known = sorted({r["char"] for r in old["train"]})
        by_char = {c: [r for r in records if r["char"] == c] for c in {r["char"] for r in records}}
        new = split_frequency_records(by_char, old_known, [], [], 0.1, 42)
        self.assertEqual({r["image_path"] for r in old["test_seen"]}, {r["image_path"] for r in new["test_seen"]})
        self.assertEqual({r["image_path"] for r in old["train"]}, {r["image_path"] for r in new["train"]})

    def test_transform_overlay_and_reverse_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("a", "b"):
                (root / name).mkdir()
            characters = ("一", "二", "三", "四", "五", "あ")
            records = [{
                "char": char, "codepoint": f"U+{ord(char):04X}",
                "image_path": str(root / doc / "characters" / char / "0.jpg"),
                "ids_full": char, "components": [char], "slot_positions": ["ROOT:0"],
                "skeleton": ["□"], "depth": 0, "has_ids": True,
            } for doc, chars in (("a", characters), ("b", ("一", "四"))) for char in chars]
            counts = Counter(characters)
            known, validation, unseen = frequency_split(counts, select_known_count(counts, 2))
            assignment = root / "assignments.csv"
            with assignment.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["target_unseen_samples", "character", "split", "samples"])
                writer.writeheader()
                for split, chars in (("known", known), ("validation", validation), ("unseen", unseen)):
                    for c in chars:
                        writer.writerow({"target_unseen_samples": 2, "character": c, "split": split, "samples": 1})
            config = {
                "data": {"root": str(root), "ids_files": [], "radical_codes": str(root / "codes"),
                         "render_metadata": str(root / "metadata"), "image_root": str(root), "max_ids_depth": 6},
                "experiment": {"output_dir": str(root / "out"), "seen_test_ratio": 0.1, "seed": 42,
                               "frequency_document_split": {"exclude_documents": ["b"], "target_unseen_samples": 2,
                                   "reference_assignments": str(assignment), "joyo_json": str(root / "j"),
                                   "unihan_zip": str(root / "u")}},
            }
            expressions = {"一": "⿻木木", "二": "⿰木木", "三": "⿰⿻木木木",
                           "四": "⿱木木", "五": "⿰木木"}
            variants = [{"source": "四", "target": "五", "source_codepoint": "U+56DB",
                         "target_codepoint": "U+4E94", "sources": "joyo_kangxi", "simulation_status": "applied_ids"}]
            adaptive_records = copy.deepcopy(records)
            for record in adaptive_records:
                if record["char"] == "四":
                    record.update({"ids_full": "⿻木木", "skeleton": ["⿻", "□", "□"],
                                   "components": ["木", "木"], "slot_positions": ["⿻:0", "⿻:1"], "depth": 1})
            old_overlay_records = copy.deepcopy(adaptive_records)
            legacy_overlay_records = copy.deepcopy(adaptive_records)
            adaptive_config = copy.deepcopy(config)
            adaptive_config["experiment"]["kyujitai_adaptive"] = True
            adaptive_config["experiment"]["output_dir"] = str(root / "adaptive")
            with patch("src.two_stage.new_split.read_ids_entries", return_value=[]), \
                 patch("src.two_stage.new_split.merge_ids_entries", return_value=expressions), \
                 patch("src.two_stage.new_split.load_eligible_leaves", return_value={"木", "一", "あ"}), \
                 patch("src.two_stage.new_split.load_variants", return_value={}), \
                 patch("src.two_stage.new_split.validate_variant_inputs"), \
                 patch("src.two_stage.new_split.variant_reports", return_value=(variants, [])):
                splits, reverse, summary = prepare_new_split(config, records, {})
                _, adaptive_reverse, _ = prepare_new_split(adaptive_config, adaptive_records, {})
                old_overlay_config = copy.deepcopy(adaptive_config)
                old_overlay_config["experiment"]["output_dir"] = str(root / "old-overlay")
                old_variants = [{**variants[0], "target": "古", "target_codepoint": "U+53E4"}]
                with patch("src.two_stage.new_split.merge_ids_entries",
                           return_value={**expressions, "古": "⿻木木"}), \
                     patch("src.two_stage.new_split.variant_reports", return_value=(old_variants, [])):
                    prepare_new_split(old_overlay_config, old_overlay_records, {})
                    with self.assertRaisesRegex(ValueError, "Overlay character is not an eligible leaf"):
                        prepare_new_split(config, legacy_overlay_records, {})
            by_char = {r["char"]: r for r in records}
            self.assertEqual((by_char["一"]["skeleton"], by_char["一"]["components"], by_char["一"]["depth"]),
                             (["□"], ["一"], 0))
            self.assertEqual(by_char["三"]["depth"], 2)
            self.assertIn("⿻", by_char["三"]["skeleton"])
            self.assertEqual(by_char["四"]["ids_full"], by_char["五"]["ids_full"])
            self.assertIn("四", reverse.lookup(by_char["四"]["ids_full"]))
            self.assertIn("五", reverse.lookup(by_char["四"]["ids_full"]))
            self.assertFalse(by_char["あ"]["has_ids"])
            self.assertEqual(summary["new_split"]["overlay_classes"], 1)
            self.assertEqual(len(splits["document_b"]), 2)
            self.assertEqual({r["image_path"] for r in splits["train"]} & {r["image_path"] for r in splits["document_b"]}, set())
            adaptive_by_char = {r["char"]: r for r in adaptive_records}
            self.assertTrue(adaptive_by_char["四"]["is_old_form_target"])
            self.assertEqual(adaptive_by_char["四"]["old_form"]["ids_full"], "⿰木木")
            self.assertEqual(adaptive_by_char["四"]["new_form"]["ids_full"], "四")
            self.assertEqual(adaptive_by_char["四"]["new_form"]["components"], ["四"])
            self.assertEqual(adaptive_reverse.lookup("四"), "四")
            self.assertEqual(next(r for r in old_overlay_records if r["char"] == "四")["old_form"]["ids_full"], "四")

    def test_exact_ids_metric_and_disjoint_recognition_paths(self) -> None:
        record = {"image": torch.zeros(3, 2, 2), "char": "四", "depth": 1, "has_ids": True,
                  "skeleton": ["⿰", "□", "□"], "components": ["木", "火"],
                  "slot_positions": ["⿰:0", "⿰:1"], "ids_full": "⿰木火", "image_path": "sample"}
        index = ReverseIDSIndex.from_class_trees({"四": parse_ids_expression("⿰木木")})
        model = MagicMock()
        with patch("src.two_stage.evaluate.ImageRecordDataset", return_value=[record]), \
             patch("src.two_stage.evaluate._predict_components", return_value=["木", "木"]):
            _, legacy = evaluate_oracle(model, [record], index, {}, {"木": 0}, 2, torch.device("cpu"))
            _, exact = evaluate_oracle(model, [record], index, {}, {"木": 0}, 2, torch.device("cpu"), compare_ids=True)
            e2e = evaluate_end_to_end(model, [record], {"sample": record["skeleton"]}, index, {},
                                      {"木": 0}, 2, torch.device("cpu"), compare_ids=True)
        self.assertTrue(legacy[0]["character_correct"])
        self.assertFalse(exact[0]["character_correct"])
        self.assertFalse(e2e[0]["character_correct"])
        paths = recognition_paths([
            {"image_path": "a", "char": "一", "character_correct": True, "dictionary_hit": True,
             "predicted_skeleton": ["□"], "predicted_components": ["一"]},
            {"image_path": "b", "char": "二", "character_correct": True, "dictionary_hit": True,
             "predicted_skeleton": ["⿰", "□", "□"], "predicted_components": ["木", "木"]},
        ])
        self.assertEqual((paths["direct_correct"], paths["dictionary_hit_correct"]), (1, 1))
        flat = _flatten_labnote_metrics({
            "overall": {"stage2.slot_accuracy": 0, "stage2.slot_exact_match": 0,
                        "char.accuracy_oracle": 0, "dict.hit_rate": 0},
            "by_depth": {}, "recognition_paths": {"seen_character": recognition_paths([])},
        })
        self.assertFalse(any(item["key"].endswith("definition") for item in flat))
        self.assertFalse(any(item["key"].endswith("_share") for item in flat))

    def test_pair_runner_executes_six_commands_in_order_and_stops_on_failure(self) -> None:
        from src.two_stage.run_frequency_document_pair import main
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a, b = root / "a.yaml", root / "b.yaml"
            configs = {a: {"data": {}, "stage1": {}, "experiment": {
                           "output_dir": str(root / "out-a"), "frequency_document_split": {}}},
                       b: {"data": {}, "stage1": {}, "experiment": {
                           "output_dir": str(root / "out-b"), "frequency_document_split": {}}}}
            args = ["runner", "--config-a", str(a), "--config-b", str(b), "--device", "cpu"]
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_frequency_document_pair.load_config", side_effect=lambda path: configs[path]), \
                 patch("src.two_stage.run_frequency_document_pair.subprocess.run") as run:
                main()
            self.assertEqual(len(run.call_args_list), 6)
            self.assertEqual([call.args[0][2] for call in run.call_args_list], [
                "src.two_stage.train_stage1", "src.two_stage.train_stage2", "src.two_stage.evaluate",
                "src.two_stage.train_stage1", "src.two_stage.train_stage2", "src.two_stage.evaluate",
            ])
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_frequency_document_pair.load_config", side_effect=lambda path: configs[path]), \
                 patch("src.two_stage.run_frequency_document_pair.subprocess.run", side_effect=RuntimeError("failed")) as run:
                with self.assertRaises(RuntimeError):
                    main()
            self.assertEqual(run.call_count, 1)
            for setting in configs.values():
                setting["experiment"]["kyujitai_adaptive"] = True
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_frequency_document_pair.load_config", side_effect=lambda path: configs[path]), \
                 patch("src.two_stage.run_frequency_document_pair.subprocess.run") as run:
                main()
            self.assertEqual([call.args[0][2] for call in run.call_args_list][2::3],
                             ["src.two_stage.evaluate_kyujitai_adaptive"] * 2)
            (root / "out-b").mkdir()
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.run_frequency_document_pair.load_config", side_effect=lambda path: configs[path]), \
                 patch("src.two_stage.run_frequency_document_pair.subprocess.run") as run:
                with self.assertRaises(FileExistsError):
                    main()
                run.assert_not_called()

    def test_document_groups_are_disjoint_and_include_validation_classes_in_unseen(self) -> None:
        def oracle(char: str) -> dict:
            return {"image_path": char, "char": char, "has_ids": True, "depth": 0,
                    "skeleton": ["□"], "components": ["木"], "slot_positions": ["ROOT:0"],
                    "slot_count": 1, "correct_slots": 1, "slot_exact": True, "character_correct": True,
                    "dictionary_hit": True, "predicted_components": ["木"], "ids_exact_comparison": True}
        def end_to_end(char: str) -> dict:
            return {"image_path": char, "char": char, "has_ids": True, "depth": 0,
                    "character_correct": True, "dictionary_hit": True,
                    "predicted_skeleton": ["□"], "predicted_components": ["木"]}
        docs = [oracle(c) for c in ("一", "二", "三")]
        doc_e2e = [end_to_end(c) for c in ("一", "二", "三")]
        predictions = {c: ["□"] for c in ("一", "二", "三")}
        train = [{"char": "一", "components": ["木"], "slot_positions": ["ROOT:0"]}]
        splits = {"train": train, "document_book": [{}]}
        summary = {"new_split": {"excluded_documents": ["book"], "document_unique_characters": {"book": ["三"]}}}
        model = MagicMock()
        model.skeleton_position_embedding = torch.zeros(1, 2)
        with patch("src.two_stage.new_split_evaluation.evaluate_oracle", return_value=({}, docs)), \
             patch("src.two_stage.new_split_evaluation.evaluate_stage1_checkpoint", return_value=({}, predictions)), \
             patch("src.two_stage.new_split_evaluation.evaluate_end_to_end", return_value=doc_e2e), \
             patch("src.two_stage.new_split_evaluation._write_class_reports"):
            result = evaluate_frequency_documents(
                model, Path("stage1.pt"), splits, MagicMock(), {"input_vocab": {}, "component_vocab": {}},
                {"data": {"image_size": 2}}, torch.device("cpu"), summary,
                [], [], {}, [], [], {}, Path("output"),
            )
        groups = result["documents"]["book"]
        self.assertEqual([groups[name]["all"]["samples"] for name in ("known", "unseen", "document_only")], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
