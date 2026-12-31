from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.structured_codebook import parse_ids_expression
from src.two_stage.data.pipeline import split_records
from src.two_stage.split_redesign_survey import (
    aggregate_excluding,
    baseline_rows,
    collect_counts,
    document_id,
    document_statistics,
    frequency_split,
    held_out_count,
    is_kanji,
    load_variants,
    main,
    scenario_rows,
    validate_variant_inputs,
    variant_reports,
    write_csv,
)


class SplitRedesignSurveyTests(unittest.TestCase):
    def test_document_counts_and_unknown_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for doc in ("a", "b", "empty"):
                (root / doc).mkdir()
                (root / doc / f"{doc}_coordinate.csv").write_text(
                    "Unicode,Image,X,Y,Block ID,Char ID,Width,Height\n", encoding="utf-8"
                )
            (root / "b" / "unknown.json").write_text("{}", encoding="utf-8")
            def record(doc: str, char: str, index: int) -> dict:
                return {"image_path": str(root / doc / "characters" / char / f"{index}.jpg"),
                        "char": char, "components": [char], "slot_positions": ["ROOT:0"]}
            records = [record("a", "一", 1), record("a", "二", 1),
                       record("a", "二", 2), record("b", "一", 1), record("b", "あ", 1)]
            docs, _ = collect_counts(records, root)
            docs["empty"] = Counter()
            rows = {r["document_id"]: r for r in document_statistics(docs, root)}
            self.assertEqual(rows["a"]["overlap_class_rate"], 0.5)
            self.assertEqual(rows["a"]["overlap_sample_rate"], 1 / 3)
            self.assertEqual((rows["a"]["document_only_classes"], rows["a"]["document_only_samples"]), (1, 2))
            self.assertEqual((rows["a"]["remaining_classes"], rows["a"]["remaining_samples"]), (2, 2))
            self.assertIn("データセット内に無し", rows["a"]["author"])
            self.assertIn("未確認", rows["b"]["author"])
            self.assertEqual(rows["empty"]["overlap_class_rate"], "")
            self.assertEqual(rows["empty"]["remaining_samples"], 5)
            self.assertEqual(aggregate_excluding(docs, ["a"]), Counter({"一": 1, "あ": 1}))
            with self.assertRaises(ValueError):
                aggregate_excluding(docs, ["missing"])
            with self.assertRaises(ValueError):
                document_id(str(root / "a" / "images" / "file.jpg"), root)
            with self.assertRaises(ValueError):
                document_id(str(root.parent / "other" / "file.jpg"), root)

    def test_kanji_and_frequency_ties(self) -> None:
        self.assertTrue(is_kanji("一"))
        self.assertTrue(is_kanji("𠮷"))
        self.assertFalse(is_kanji("〇"))
        self.assertFalse(is_kanji("あ"))
        counts = Counter({"あ": 20, "一": 8, "丁": 8, "七": 3, "万": 1, "丈": 1})
        known, validation, unseen = frequency_split(counts, 1)
        self.assertEqual(known, ["あ", "一"])
        self.assertEqual(unseen, ["丁", "万"])
        self.assertEqual(validation, ["七", "丈"])

    def test_holdout_matches_existing_split_and_baseline_counts(self) -> None:
        records = [
            {"char": char, "image_path": f"{char}/{i}"}
            for char, count in (("一", 1), ("丁", 2), ("あ", 19), ("七", 20), ("万", 5))
            for i in range(count)
        ]
        splits = split_records(records, 0.8, 0.1, 42, "unseen_character_gzsl", 0.1)
        train_chars = {r["char"] for r in splits["train"]}
        self.assertEqual(len(splits["test_seen"]), sum(
            held_out_count(sum(r["char"] == c for r in records), 0.1) for c in train_chars
        ))
        train = next(r for r in baseline_rows(splits) if r["split"] == "train")
        self.assertEqual(train["samples_all"], len(splits["train"]))
        self.assertEqual(train["samples_kanji"], sum(is_kanji(r["char"]) for r in splits["train"]))
        self.assertEqual((held_out_count(1, 0.1), held_out_count(2, 0.1), held_out_count(20, 0.1)), (0, 1, 2))

    def test_scenario_component_and_position_slot_weighting(self) -> None:
        counts = Counter({"あ": 2, "一": 10, "丁": 4, "七": 3, "万": 2})
        classes = {
            "あ": {"components": ["A"], "slot_positions": ["root"]},
            "一": {"components": ["A"], "slot_positions": ["left"]},
            "丁": {"components": ["A", "B"], "slot_positions": ["right", "right"]},
            "七": {"components": ["C"], "slot_positions": ["root"]},
            "万": {"components": ["A"], "slot_positions": ["left"]},
        }
        with patch("src.two_stage.split_redesign_survey.BASELINE_CLASSES", 2), \
             patch("src.two_stage.split_redesign_survey.BASELINE_TRAIN_SAMPLES", 10):
            rows, assignments = scenario_rows(counts, classes, 0.1)
        row = next(r for r in rows if r["scenario"] == "classes_100pct")
        self.assertTrue(row["target_reached"])
        self.assertEqual((row["known_classes_kanji"], row["known_train_samples_all"]), (1, 10))
        self.assertEqual((row["validation_classes"], row["unseen_classes"]), (1, 2))
        self.assertEqual(row["component_type_coverage"], 0.5)
        self.assertEqual(row["unseen_slots_weighted"], 10)
        self.assertEqual(row["component_slot_coverage"], 0.6)
        self.assertEqual(row["position_novel_rate"], 0.4)
        self.assertEqual([x["character"] for x in assignments if x["scenario"] == "classes_100pct" and x["split"] == "unseen"], ["丁", "万"])

    def test_variants_sources_one_to_many_and_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            joyo = root / "joyo.json"
            joyo.write_text(json.dumps([
                {"漢字": {"通用字体": "浜", "康熙字典体": "濱"}},
                {"漢字": {"通用字体": "弁", "康熙字典体": "辨）（瓣）（辯"}},
            ], ensure_ascii=False), encoding="utf-8")
            unihan = root / "Unihan.zip"
            with zipfile.ZipFile(unihan, "w") as archive:
                archive.writestr("Unihan_Variants.txt",
                                 "U+6D5C\tkJapaneseOldVariant\tU+6FF1\n"
                                 "U+6FF1\tkJapaneseNewVariant\tU+6D5C\n"
                                 "U+6D5C\tkSemanticVariant\tU+7015<kMatthews,kMeyerWempe\n")
            variants = load_variants(joyo, unihan)
            with self.assertRaises(ValueError):
                validate_variant_inputs(joyo, unihan, variants)
            self.assertEqual(variants["浜", "濱"], {"joyo_kangxi", "kJapaneseOldVariant", "kJapaneseNewVariant"})
            self.assertEqual({target for source, target in variants if source == "弁"}, {"辨", "瓣", "辯"})
            self.assertEqual(variants["浜", "瀕"], {"kSemanticVariant"})
            counts = Counter({"浜": 3, "弁": 2, "濱": 1})
            classes = {
                "浜": {"components": ["水", "兵"]}, "弁": {"components": ["弁"]},
                "濱": {"components": ["水", "賓"]},
            }
            parsed = {"濱": parse_ids_expression("⿰水賓")}
            rows, components = variant_reports(variants, counts, classes, parsed, {"水", "兵", "賓", "弁"}, 6)
            selected = {(r["source"], r["target"]): r for r in rows}
            self.assertEqual(selected["浜", "濱"]["simulation_status"], "applied_ids")
            self.assertTrue(selected["浜", "濱"]["target_in_dataset"])
            self.assertEqual(selected["浜", "瀕"]["simulation_status"], "direction_unspecified")
            self.assertEqual(selected["弁", "辨"]["simulation_status"], "ambiguous_multiple_targets")
            self.assertEqual({r["component"]: r["delta_slots"] for r in components}, {"兵": -3, "賓": 3})
            unresolved, _ = variant_reports({("浜", "濱"): {"joyo_kangxi"}}, counts, classes, {}, set(), 6)
            self.assertEqual(unresolved[0]["simulation_status"], "unresolved")
            terminal, _ = variant_reports({("浜", "濱"): {"joyo_kangxi"}}, counts, classes, {}, {"濱"}, 6)
            self.assertEqual(terminal[0]["simulation_status"], "applied_terminal")

    def test_empty_output_has_csv_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.csv"
            write_csv(path, [], ["character", "samples"])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(list(csv.reader(handle)), [["character", "samples"]])
            with self.assertRaises(FileExistsError):
                write_csv(path, [], ["character", "samples"])

    def test_main_writes_results_for_synthetic_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            book = root / "data" / "doc"
            book.mkdir(parents=True)
            (book / "doc_coordinate.csv").write_text(
                "Unicode,Image,X,Y,Block ID,Char ID,Width,Height\n", encoding="utf-8"
            )
            config = root / "config.yaml"
            config.write_text("synthetic: true\n", encoding="utf-8")
            joyo = root / "joyo.json"
            joyo.write_text(json.dumps([{"漢字": {"通用字体": "浜", "康熙字典体": "濱"}}], ensure_ascii=False), encoding="utf-8")
            unihan = root / "Unihan.zip"
            with zipfile.ZipFile(unihan, "w") as archive:
                archive.writestr("Unihan_Variants.txt", "U+6D5C\tkJapaneseOldVariant\tU+6FF1\n")
            records = [
                {"char": c, "image_path": str(book / "characters" / c / f"{n}.jpg"),
                 "components": [c], "slot_positions": ["ROOT:0"]}
                for c in ("一", "二", "三", "あ") for n in range(2)
            ]
            settings = {
                "data": {"root": str(root / "data"), "ids_files": [],
                         "radical_codes": str(root / "codes.pkl"), "render_metadata": str(root / "metadata.json"),
                         "image_root": str(root), "max_ids_depth": 6},
                "experiment": {"split": "unseen_character_gzsl", "seen_test_ratio": 0.1,
                               "train_ratio": 0.5, "validation_ratio": 0.25, "seed": 42},
            }
            output = root / "result"
            arguments = ["survey", "--config", str(config), "--joyo-json", str(joyo),
                         "--unihan-zip", str(unihan), "--output-dir", str(output)]
            with patch.object(sys, "argv", arguments), \
                 patch("src.two_stage.split_redesign_survey.load_config", return_value=settings), \
                 patch("src.two_stage.split_redesign_survey.validate_variant_inputs"), \
                 patch("src.two_stage.split_redesign_survey.prepare_class_records", return_value=(records, None, {"samples": 8})), \
                 patch("src.two_stage.split_redesign_survey.load_eligible_leaves", return_value=set()):
                main()
            self.assertEqual(
                {p.name for p in output.iterdir()},
                {"documents.csv", "class_frequency.csv", "baseline.csv", "scenarios.csv",
                 "scenario_assignments.csv", "variants.csv", "variants_both_present.csv",
                 "component_changes.csv", "summary.md"},
            )
            with (output / "scenarios.csv").open(encoding="utf-8-sig", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 4)
            self.assertIn("浜→濱", (output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
