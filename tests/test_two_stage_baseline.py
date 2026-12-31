from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.two_stage.data.pipeline import (
    ImageRecordDataset,
    expand_filled_marker_instances,
    resolve_effective_tree,
    split_records,
)
from src.two_stage.evaluate import (
    CLASS_COMPONENT_FIELDS,
    PER_CLASS_ACCURACY_FIELDS,
    build_component_frequency_rows,
    build_class_components_rows,
    build_per_class_accuracy_rows,
    component_frequency_band,
    _metric_pack,
    _position_metrics,
    _stratified_metrics,
    build_labnote_payload,
    classify_slot_positions,
    evaluate_end_to_end,
    evaluate_oracle,
    evaluation_payload,
    evaluation_strata,
    _e2e_metric_pack,
    load_stage2_checkpoint,
    _predict_components,
    write_csv,
)
from src.two_stage.experiment import load_config, skeleton_vocabulary, stage2_vocabularies, write_split_manifest
from src.two_stage.experiment import slot_loader
from src.two_stage.train_stage1 import _run_epoch as run_stage1_epoch
from src.two_stage.train_stage2 import _run_epoch as run_stage2_epoch
from src.structured_codebook import STRUCTURE_SYMBOLS
from src.two_stage.models.stage1_classifier import Stage1SkeletonClassifier
from src.two_stage.models.image_encoder import ResNet18FeatureEncoder
from src.two_stage.models.stage2_filler import (
    Stage2SlotFiller,
    slot_only_cross_entropy,
)
from src.two_stage.pipeline.reconstruct import ReverseIDSIndex, tree_to_slot_positions
from src.two_stage.region_bias import (
    OPERATOR_CHILD_REGIONS,
    crop_resize_regions,
    skeleton_slot_regions,
)
from structured_codebook import IDSNode, parse_ids_expression


class TwoStageBaselineTests(unittest.TestCase):
    def test_csv_writer_preserves_unicode_and_requested_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "per_class_accuracy.csv"
            write_csv(path, ["character", "codepoint"], [{"character": "明", "codepoint": "U+660E"}])
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(__import__("csv").DictReader(handle))

        self.assertEqual(rows, [{"character": "明", "codepoint": "U+660E"}])

    def test_per_class_rows_partition_existing_depth_and_novelty_strata(self) -> None:
        training_records = [
            {"components": ["木", "日"], "slot_positions": ["⿰:0", "⿰:1"]}
        ]
        rows = [
            {"image_path": "known-1", "char": "明", "codepoint": "U+660E", "depth": 1,
             "has_ids": True, "components": ["木", "日"], "slot_positions": ["⿰:0", "⿰:1"],
             "skeleton": ["⿰", "□", "□"], "slot_count": 2, "correct_slots": 2,
             "slot_exact": True, "character_correct": True, "dictionary_hit": True,
             "predicted_components": ["木", "日"]},
            {"image_path": "known-2", "char": "明", "codepoint": "U+660E", "depth": 1,
             "has_ids": True, "components": ["木", "日"], "slot_positions": ["⿰:0", "⿰:1"],
             "skeleton": ["⿰", "□", "□"], "slot_count": 2, "correct_slots": 1,
             "slot_exact": False, "character_correct": False, "dictionary_hit": False,
             "predicted_components": ["木", "月"]},
            {"image_path": "known-position-novel", "char": "休", "codepoint": "U+4F11", "depth": 1,
             "has_ids": True, "components": ["木", "日"], "slot_positions": ["⿱:0", "⿰:1"],
             "skeleton": ["⿰", "□", "□"], "slot_count": 2, "correct_slots": 2,
             "slot_exact": True, "character_correct": True, "dictionary_hit": True,
             "predicted_components": ["木", "日"]},
            {"image_path": "partial", "char": "花", "codepoint": "U+82B1", "depth": 1,
             "has_ids": True, "components": ["木", "月"], "slot_positions": ["⿰:0", "⿰:1"],
             "skeleton": ["⿰", "□", "□"], "slot_count": 2, "correct_slots": 1,
             "slot_exact": False, "character_correct": False, "dictionary_hit": False,
             "predicted_components": ["木", "火"]},
            {"image_path": "unseen", "char": "森", "codepoint": "U+68EE", "depth": 2,
             "has_ids": True, "components": ["火", "水"], "slot_positions": ["⿰:0", "⿰:1"],
             "skeleton": ["⿰", "□", "□"], "slot_count": 2, "correct_slots": 0,
             "slot_exact": False, "character_correct": False, "dictionary_hit": False,
             "predicted_components": ["木", "日"]},
        ]
        e2e_rows = [
            {"image_path": row["image_path"], "character_correct": row["character_correct"],
             "dictionary_hit": row["dictionary_hit"]}
            for row in rows
        ]
        stage1_predictions = {row["image_path"]: row["skeleton"] for row in rows}
        class_rows = build_per_class_accuracy_rows(rows, e2e_rows, stage1_predictions, training_records)
        strata = _stratified_metrics(rows, e2e_rows, stage1_predictions, training_records)
        depth1_all_known = [
            row for row in class_rows if row["depth"] == 1 and row["component_novelty"] == "all_known"
        ]

        self.assertEqual(len(class_rows), 4)
        for stratum, packed in strata.items():
            if not stratum.startswith(("depth1_", "depth2plus_")):
                continue
            depth = 1 if stratum.startswith("depth1_") else 2
            novelty = stratum.split("_", 1)[1]
            matching_classes = [
                row for row in class_rows
                if (row["depth"] == 1 if depth == 1 else row["depth"] >= 2)
                and row["component_novelty"] == novelty
            ]
            self.assertEqual(len(matching_classes), packed["classes"], stratum)
        self.assertEqual(len(depth1_all_known), strata["depth1_all_known"]["classes"])
        self.assertEqual(
            sum(row["position_novelty"] == "pos_known" for row in depth1_all_known)
            + sum(row["position_novelty"] == "pos_novel" for row in depth1_all_known),
            len(depth1_all_known),
        )
        class_row = next(row for row in class_rows if row["character"] == "明")
        self.assertEqual(class_row["samples"], 2)
        self.assertEqual(class_row["stage2.slot_accuracy"], 75.0)
        self.assertEqual(class_row["char.accuracy_oracle"], 50.0)
        self.assertEqual(class_row["character"], "明")
        self.assertEqual(class_row["codepoint"], "U+660E")

    def test_per_class_component_summary_and_long_rows(self) -> None:
        training_records = [
            {
                "components": ["木", "木", "日"],
                "slot_positions": ["⿱:0", "⿰:0", "⿰:1"],
            }
        ]
        oracle_rows = [
            {
                "image_path": "mori-1",
                "char": "森",
                "codepoint": "U+68EE",
                "depth": 2,
                "has_ids": True,
                "components": ["木", "木", "日", "火"],
                "slot_positions": ["⿱:0", "⿰:0", "⿱:1", "⿰:1"],
                "skeleton": ["⿱", "□", "⿰", "□", "□"],
                "slot_count": 4,
                "correct_slots": 3,
                "slot_exact": False,
                "character_correct": False,
                "dictionary_hit": False,
                "predicted_components": ["木", "木", "日", "土"],
            },
            {
                "image_path": "mori-2",
                "char": "森",
                "codepoint": "U+68EE",
                "depth": 2,
                "has_ids": True,
                "components": ["木", "木", "日", "火"],
                "slot_positions": ["⿱:0", "⿰:0", "⿱:1", "⿰:1"],
                "skeleton": ["⿱", "□", "⿰", "□", "□"],
                "slot_count": 4,
                "correct_slots": 2,
                "slot_exact": False,
                "character_correct": False,
                "dictionary_hit": False,
                "predicted_components": ["木", "水", "月", "火"],
            },
            {
                "image_path": "kana",
                "char": "あ",
                "has_ids": False,
                "components": ["あ"],
                "slot_positions": ["ROOT:0"],
                "predicted_components": ["あ"],
            },
            {
                "image_path": "mizu",
                "char": "水",
                "codepoint": "U+6C34",
                "has_ids": True,
                "depth": 0,
                "components": ["水"],
                "slot_positions": ["ROOT:0"],
                "skeleton": ["□"],
                "slot_count": 1,
                "correct_slots": 1,
                "slot_exact": True,
                "character_correct": True,
                "predicted_components": ["水"],
            },
        ]
        e2e_rows = [
            {"image_path": row["image_path"], "character_correct": row.get("character_correct", False)}
            for row in oracle_rows
        ]
        class_rows = build_per_class_accuracy_rows(
            oracle_rows, e2e_rows, {}, training_records
        )
        detail_rows = build_class_components_rows(oracle_rows, training_records)
        summary = class_rows[0]

        self.assertEqual(summary["num_components"], 4)
        self.assertEqual(summary["min_component_freq"], 0)
        self.assertEqual(summary["mean_component_freq"], 0.75)
        self.assertEqual(summary["unseen_component_count"], 1)
        self.assertEqual(summary["position_novel_slot_count"], 1)
        self.assertEqual(
            summary["components_detail"],
            "木:1:known;木:1:known;日:1:novel;火:0:unknown",
        )
        self.assertEqual(len(detail_rows), 5)
        self.assertEqual([row["character"] for row in detail_rows], ["森", "森", "森", "森", "水"])
        self.assertEqual([row["slot_index"] for row in detail_rows], [0, 1, 2, 3, 0])
        self.assertEqual(
            [row["component"] for row in detail_rows], ["木", "木", "日", "火", "水"]
        )
        self.assertEqual(
            [row["slot_accuracy"] for row in detail_rows],
            [100.0, 50.0, 50.0, 50.0, 100.0],
        )
        self.assertEqual(
            [row["position_label"] for row in detail_rows],
            [
                "position_known", "position_known", "position_novel",
                "component_unknown", "component_unknown",
            ],
        )
        self.assertEqual(
            [row["frequency_band"] for row in detail_rows],
            [
                "freq_1_99", "freq_1_99", "freq_1_99",
                "freq_unseen", "freq_unseen",
            ],
        )
        self.assertEqual(summary["stage2.slot_accuracy"], 62.5)
        self.assertEqual(
            PER_CLASS_ACCURACY_FIELDS[-6:],
            [
                "num_components",
                "min_component_freq",
                "mean_component_freq",
                "unseen_component_count",
                "position_novel_slot_count",
                "components_detail",
            ],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "class_components.csv"
            write_csv(path, CLASS_COMPONENT_FIELDS, detail_rows)
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = __import__("csv").DictReader(handle)
                written_rows = list(reader)
                self.assertEqual(reader.fieldnames, CLASS_COMPONENT_FIELDS)
        self.assertEqual(len(written_rows), 5)
        self.assertEqual(written_rows[2]["position_key"], "⿱:1")
        self.assertEqual(written_rows[2]["slot_accuracy"], "50.0")

    def test_component_frequency_is_sample_based_and_frequency_band_boundaries(self) -> None:
        expected_bands = {
            0: "freq_unseen", 1: "freq_1_99", 99: "freq_1_99",
            100: "freq_100_999", 999: "freq_100_999", 1000: "freq_1000plus",
        }
        for count, expected in expected_bands.items():
            with self.subTest(count=count):
                self.assertEqual(component_frequency_band(count), expected)

        training_records = [
            {"components": ["木", "木"]},
            {"components": ["日"]},
            *({"components": ["月", "月"]} for _ in range(100)),
            *({"components": ["火"]} for _ in range(99)),
            *({"components": ["水"]} for _ in range(1000)),
        ]
        test_rows = [{
            "char": "森", "has_ids": True,
            "components": ["金", "木", "日", "月", "火", "水"],
            "predicted_components": ["土", "木", "日", "月", "火", "水"],
        }]
        component_rows, bands = build_component_frequency_rows(test_rows, training_records)
        by_component = {row["component"]: row for row in component_rows}

        self.assertEqual(by_component["木"]["train_sample_count"], 1)
        self.assertEqual(by_component["木"]["unseen_test_class_count"], 1)
        self.assertEqual(bands["freq_unseen"]["slots"], 1)
        self.assertEqual(bands["freq_1_99"]["slots"], 3)
        self.assertEqual(bands["freq_100_999"]["slots"], 1)
        self.assertEqual(bands["freq_1000plus"]["slots"], 1)

    def test_position_novelty_partitions_all_known_characters(self) -> None:
        training_records = [
            {"components": ["木", "日"], "slot_positions": ["⿰:0", "⿰:1"]}
        ]
        self.assertEqual(
            classify_slot_positions(
                ["木", "日", "月"], ["⿱:0", "⿰:1", "⿰:2"],
                {"木", "日"}, {("木", "⿰:0"), ("日", "⿰:1")},
            ),
            ["position_novel", "position_known", "component_unknown"],
        )
        rows = [
            {
                "image_path": "novel.png", "char": "明", "depth": 1, "has_ids": True,
                "components": ["木", "日"], "slot_positions": ["⿱:0", "⿰:1"],
                "predicted_components": ["木", "日"], "character_correct": True,
            },
            {
                "image_path": "known.png", "char": "休", "depth": 1, "has_ids": True,
                "components": ["木", "日"], "slot_positions": ["⿰:0", "⿰:1"],
                "predicted_components": ["木", "日"], "character_correct": True,
            },
        ]
        e2e_rows = [
            {"image_path": "novel.png", "character_correct": False},
            {"image_path": "known.png", "character_correct": True},
        ]
        metrics = _position_metrics(rows, e2e_rows, training_records)

        self.assertEqual(metrics["characters"]["depth1_pos_known"]["samples"], 1)
        self.assertEqual(metrics["characters"]["depth1_pos_novel"]["samples"], 1)
        self.assertEqual(metrics["slots"]["depth1plus"]["position_novel"]["slots"], 1)
        self.assertEqual(
            metrics["slots"]["depth1plus"]["position_novel"]["stage2.slot_accuracy"],
            100.0,
        )
        self.assertEqual(
            metrics["characters"]["depth1_pos_known"]["samples"]
            + metrics["characters"]["depth1_pos_novel"]["samples"],
            2,
        )
        self.assertEqual(
            metrics["characters"]["depth1_pos_known"]["classes"]
            + metrics["characters"]["depth1_pos_novel"]["classes"],
            2,
        )
        self.assertEqual(metrics["slots"]["kanji"]["position_novel"]["slots"], 1)

    def test_gzsl_pool_metrics_are_sample_weighted_and_rows_are_opt_in(self) -> None:
        seen_rows = [
            {"char": "日", "slot_count": 1, "correct_slots": 1, "slot_exact": True,
             "character_correct": True, "dictionary_hit": True}
        ]
        unseen_rows = [
            {"char": char, "slot_count": 1, "correct_slots": 0, "slot_exact": False,
             "character_correct": False, "dictionary_hit": False}
            for char in ("木", "水", "火")
        ]
        pooled = _metric_pack(seen_rows + unseen_rows)
        without_rows = evaluation_payload({}, {}, seen_rows, [], include_sample_records=False)
        with_rows = evaluation_payload({}, {}, seen_rows, [], include_sample_records=True)

        self.assertEqual(pooled["stage2.slot_accuracy"], 25.0)
        self.assertNotIn("sample_records", without_rows)
        self.assertIn("sample_records", with_rows)

    def test_evaluation_strata_distinguishes_kana_and_component_novelty(self) -> None:
        training_components = {"木", "日"}
        records = [
            ({"char": "あ", "has_ids": False, "depth": 0, "components": ["あ"]}, {"kana"}),
            ({"char": "木", "has_ids": True, "depth": 0, "components": ["木"]}, {"kanji", "depth0_kanji_seen"}),
            ({"char": "水", "has_ids": True, "depth": 0, "components": ["水"]}, {"kanji", "depth0_kanji_unseen"}),
            (
                {"char": "明", "has_ids": True, "depth": 1, "components": ["日", "月"]},
                {"kanji", "depth1_partial_unseen"},
            ),
            ({"char": "休", "has_ids": True, "depth": 1, "components": ["木", "日"]}, {"kanji", "depth1_all_known"}),
            (
                {"char": "𠮷", "has_ids": True, "depth": 2, "components": ["𠮷", "𠮷"]},
                {"kanji", "depth2plus_all_unseen"},
            ),
        ]

        for record, expected in records:
            with self.subTest(char=record["char"]):
                self.assertEqual(evaluation_strata(record, training_components), expected)

    def test_stratified_metrics_include_counts_skeleton_and_end_to_end(self) -> None:
        record = {
            "image_path": "sample.png", "char": "明", "depth": 1, "has_ids": True,
            "components": ["日", "月"], "skeleton": ["⿰", "□", "□"],
            "slot_count": 2, "correct_slots": 2, "slot_exact": True,
            "character_correct": True, "dictionary_hit": True,
        }
        e2e_row = {**record, "character_correct": True, "dictionary_hit": True}
        metrics = _stratified_metrics(
            [record], [e2e_row], {"sample.png": ["⿰", "□", "□"]},
            [{"char": "木", "components": ["木"]}, {"char": "日", "components": ["日"]}],
        )

        self.assertEqual(metrics["depth1_partial_unseen"]["classes"], 1)
        self.assertEqual(metrics["depth1_partial_unseen"]["samples"], 1)
        self.assertEqual(metrics["depth1_partial_unseen"]["stage1.skeleton_accuracy"], 100.0)
        self.assertEqual(metrics["depth1_partial_unseen"]["char.accuracy_e2e"], 100.0)

    def test_component_novelty_strata_are_exclusive_and_partition_each_depth(self) -> None:
        training_components = {"木", "日"}
        records = []
        for depth, prefix in ((1, "depth1"), (2, "depth2plus")):
            records.extend(
                [
                    {"image_path": f"{prefix}-known.png", "char": f"K{depth}", "depth": depth,
                     "has_ids": True, "components": ["木", "日"], "skeleton": [],
                     "slot_count": 2, "correct_slots": 2, "slot_exact": True,
                     "character_correct": True, "dictionary_hit": True},
                    {"image_path": f"{prefix}-partial.png", "char": f"P{depth}", "depth": depth,
                     "has_ids": True, "components": ["木", "月"], "skeleton": [],
                     "slot_count": 2, "correct_slots": 1, "slot_exact": False,
                     "character_correct": False, "dictionary_hit": False},
                    {"image_path": f"{prefix}-unseen.png", "char": f"U{depth}", "depth": depth,
                     "has_ids": True, "components": ["月", "火"], "skeleton": [],
                     "slot_count": 2, "correct_slots": 0, "slot_exact": False,
                     "character_correct": False, "dictionary_hit": False},
                ]
            )
        e2e_rows = [
            {"image_path": row["image_path"], "char": row["char"],
             "character_correct": row["character_correct"], "dictionary_hit": row["dictionary_hit"]}
            for row in records
        ]
        strata = _stratified_metrics(records, e2e_rows, {}, [{"components": ["木", "日"]}])

        for prefix in ("depth1", "depth2plus"):
            categories = ("all_known", "partial_unseen", "all_unseen")
            self.assertEqual(
                sum(strata[f"{prefix}_{category}"]["classes"] for category in categories), 3
            )
            self.assertEqual(
                sum(strata[f"{prefix}_{category}"]["samples"] for category in categories), 3
            )
        self.assertEqual(evaluation_strata(records[2], training_components), {"kanji", "depth1_all_unseen"})
        self.assertEqual(evaluation_strata(records[1], training_components), {"kanji", "depth1_partial_unseen"})

    def test_end_to_end_uses_predicted_skeleton_and_reports_character_accuracy(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            Image.new("RGB", (32, 32), color="white").save(image_path)
            record = {
                "image_path": str(image_path), "char": "明", "depth": 1, "has_ids": True,
                "skeleton": ["⿰", "□", "□"], "components": ["日", "月"],
            }
            input_vocab = {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3}
            component_vocab = {"日": 0, "月": 1}
            reverse_index = ReverseIDSIndex.from_trees({"明": parse_ids_expression("⿰日月")})
            rows = evaluate_end_to_end(
                _FixedSlotModel([0, 1]), [record], {str(image_path): ["⿰", "□", "□"]},
                reverse_index, input_vocab, component_vocab, 32, torch.device("cpu"),
            )

        packed = _e2e_metric_pack(rows)
        self.assertEqual(packed["char.accuracy_e2e"], 100.0)
        self.assertEqual(packed["dict.hit_rate_e2e"], 100.0)
        self.assertEqual(packed["samples"], 1)

    def test_split_manifest_lists_deterministic_codepoints(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split_manifest.json"
            write_split_manifest(
                manifest_path,
                {"train": [{"char": "日"}, {"char": "木"}], "validation": [], "test": []},
                seed=42,
                split_mode="unseen_character",
            )
            manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["classes"]["train"], ["U+65E5", "U+6728"])
        self.assertEqual(manifest["seed"], 42)

    def test_split_manifest_reports_seen_classes_as_train_subset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "split_manifest.json"
            write_split_manifest(
                manifest_path,
                {
                    "train": [{"char": "日"}, {"char": "木"}],
                    "validation": [],
                    "test": [{"char": "水"}],
                    "test_seen": [{"char": "日"}],
                },
                seed=42,
                split_mode="unseen_character_gzsl",
            )
            manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))

        self.assertTrue(manifest["test_seen"]["classes_match_train"])
        self.assertEqual(manifest["test_seen"]["samples"], 1)

    def test_filled_marker_instances_expand_by_slot_without_component_inputs(self) -> None:
        record = {
            "image_path": "unused.png",
            "char": "森",
            "depth": 2,
            "skeleton": ["⿱", "□", "⿰", "□", "□"],
            "components": ["木", "木", "木"],
        }
        input_vocab = {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿱": 3, "⿰": 4}
        component_vocab = {"木": 0}
        instances = expand_filled_marker_instances(record, input_vocab, component_vocab, 6)

        self.assertEqual(len(instances), 3)
        self.assertEqual(instances[0]["input_ids"], [3, 1, 4, 1, 1, 0])
        self.assertEqual(instances[1]["input_ids"], [3, 2, 4, 1, 1, 0])
        self.assertEqual(instances[2]["input_ids"], [3, 2, 4, 2, 1, 0])
        self.assertEqual([item["target_position"] for item in instances], [1, 3, 4])
        self.assertEqual([item["target_id"] for item in instances], [0, 0, 0])
        region_instances = expand_filled_marker_instances(
            record, input_vocab, component_vocab, 6, input_bias="region"
        )
        self.assertEqual(
            [item["slot_region"] for item in region_instances],
            [
                (0.0, 0.0, 1.0, 0.5),
                (0.0, 0.5, 0.5, 1.0),
                (0.5, 0.5, 1.0, 1.0),
            ],
        )

    def test_skeleton_region_geometry_for_operators_and_depth_zero(self) -> None:
        nested = skeleton_slot_regions(["⿱", "□", "⿰", "□", "□"])
        self.assertEqual(
            nested,
            [
                (0.0, 0.0, 1.0, 0.5),
                (0.0, 0.5, 0.5, 1.0),
                (0.5, 0.5, 1.0, 1.0),
            ],
        )
        self.assertEqual(skeleton_slot_regions(["□"]), [(0.0, 0.0, 1.0, 1.0)])
        self.assertEqual(
            skeleton_slot_regions(["⿴", "□", "□"]),
            [(0.0, 0.0, 1.0, 1.0), (0.25, 0.25, 0.75, 0.75)],
        )
        self.assertEqual(
            skeleton_slot_regions(["⿲", "□", "□", "□"]),
            [
                (0.0, 0.0, 1 / 3, 1.0),
                (1 / 3, 0.0, 2 / 3, 1.0),
                (2 / 3, 0.0, 1.0, 1.0),
            ],
        )
        full_region = (0.0, 0.0, 1.0, 1.0)
        enclosure_child_regions = {
            "⿵": (full_region, (0.2, 0.35, 0.8, 1.0)),
            "⿶": (full_region, (0.2, 0.0, 0.8, 0.65)),
            "⿷": (full_region, (0.35, 0.2, 1.0, 0.8)),
            "⿸": (full_region, (0.3, 0.3, 1.0, 1.0)),
            "⿹": (full_region, (0.0, 0.3, 0.7, 1.0)),
            "⿺": (full_region, (0.3, 0.0, 1.0, 0.7)),
            "⿻": (full_region, full_region),
        }
        for operator, expected_regions in enclosure_child_regions.items():
            with self.subTest(operator=operator):
                self.assertEqual(
                    skeleton_slot_regions([operator, "□", "□"]),
                    list(expected_regions),
                )
        self.assertEqual(set(OPERATOR_CHILD_REGIONS), set(STRUCTURE_SYMBOLS))

    def test_region_crop_resize_is_batched_and_returns_model_input_shape(self) -> None:
        images = torch.stack(
            [torch.zeros(3, 8, 8), torch.ones(3, 8, 8)], dim=0
        )
        regions = torch.tensor(
            [[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]],
            dtype=torch.float32,
        )

        crops = crop_resize_regions(images, regions, output_size=16, margin=0.1)

        self.assertEqual(tuple(crops.shape), (2, 3, 16, 16))
        self.assertTrue(torch.equal(crops[0], torch.zeros_like(crops[0])))
        self.assertTrue(torch.equal(crops[1], torch.ones_like(crops[1])))

    def test_region_pad_centers_crop_and_fills_from_crop_corners(self) -> None:
        image = torch.full((1, 3, 128, 128), 10.0)
        image[:, :, 0, 0] = 1.0
        image[:, :, 0, 63] = 3.0
        image[:, :, 127, 0] = 5.0
        image[:, :, 127, 63] = 7.0
        image[:, :, :, 64:] = 99.0
        regions = torch.tensor([[0.0, 0.0, 0.5, 1.0]])

        padded = crop_resize_regions(image, regions, 128, margin=0.0, resize="pad")

        self.assertEqual(tuple(padded.shape), (1, 3, 128, 128))
        self.assertTrue(torch.all(padded[:, :, :, :32] == 4.0))
        self.assertTrue(torch.all(padded[:, :, :, 96:] == 4.0))
        self.assertEqual(padded[0, 0, 64, 64].item(), 10.0)

    def test_region_pad_matches_stretch_for_square_and_stretch_regression(self) -> None:
        torch.manual_seed(42)
        images = torch.randn(2, 3, 16, 16)
        regions = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.25, 0.25, 0.75, 0.75]])
        default = crop_resize_regions(images, regions, 16, margin=0.0)
        stretch = crop_resize_regions(images, regions, 16, margin=0.0, resize="stretch")
        padded = crop_resize_regions(images, regions, 16, margin=0.0, resize="pad")

        self.assertTrue(torch.equal(default, stretch))
        self.assertTrue(torch.equal(stretch, padded))

        margin_regions = torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.0, 0.5, 1.0, 1.0]])
        old_centers = (torch.arange(16, dtype=images.dtype) + 0.5) / 16
        x0 = torch.tensor([0.0, 0.0])
        x1 = torch.tensor([0.55, 1.0])
        y0 = torch.tensor([0.0, 0.45])
        y1 = torch.tensor([1.0, 1.0])
        xs = x0[:, None] + (x1 - x0)[:, None] * old_centers
        ys = y0[:, None] + (y1 - y0)[:, None] * old_centers
        old_grid = torch.stack(
            (
                (2 * xs - 1)[:, None, :].expand(-1, 16, -1),
                (2 * ys - 1)[:, :, None].expand(-1, -1, 16),
            ),
            dim=-1,
        )
        old_output = torch.nn.functional.grid_sample(
            images, old_grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        actual = crop_resize_regions(images, margin_regions, 16, margin=0.1, resize="stretch")
        self.assertTrue(torch.equal(actual, old_output))

    def test_region_pad_handles_vertical_padding_in_mixed_batch(self) -> None:
        images = torch.ones(2, 1, 8, 8)
        images[0, :, 3:5, :4] = 0.0
        images[1, :, :4, 3:5] = 0.0
        regions = torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 1.0, 0.5]])
        padded = crop_resize_regions(images, regions, 8, margin=0.0, resize="pad")
        self.assertEqual(tuple(padded.shape), (2, 1, 8, 8))
        self.assertTrue(torch.all(padded[0, :, :, :2] == 1.0))
        self.assertTrue(torch.all(padded[0, :, :, 6:] == 1.0))
        self.assertTrue(torch.all(padded[1, :, :2, :] == 1.0))
        self.assertTrue(torch.all(padded[1, :, 6:, :] == 1.0))
        self.assertEqual(padded[0, 0, 4, 4].item(), 0.0)
        self.assertEqual(padded[1, 0, 4, 4].item(), 0.0)

    def test_region_pad_uses_pixel_aspect_ratio_and_handles_odd_padding(self) -> None:
        image = torch.ones(1, 1, 8, 16)
        image[:, :, 3:6, 6:10] = 0.0
        square_pixels = torch.tensor([[0.0, 0.0, 0.5, 1.0]])
        self.assertTrue(torch.equal(
            crop_resize_regions(image, square_pixels, 9, margin=0, resize="pad"),
            crop_resize_regions(image, square_pixels, 9, margin=0, resize="stretch"),
        ))
        padded = crop_resize_regions(
            image, torch.tensor([[0.0, 0.0, 1.0, 1.0]]), 9, margin=0, resize="pad"
        )
        self.assertTrue(torch.all(padded[:, :, :2, :] == 1.0))
        self.assertTrue(torch.all(padded[:, :, 6:, :] == 1.0))
        self.assertEqual(padded[0, 0, 4, 4].item(), 0.0)

    def test_region_pad_applies_margin_and_clips_at_image_edge(self) -> None:
        image = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
        actual = crop_resize_regions(
            image, torch.tensor([[0.0, 0.0, 0.5, 1.0]]), 8, margin=0.1, resize="pad"
        )
        expected = crop_resize_regions(
            image, torch.tensor([[0.0, 0.0, 0.55, 1.0]]), 8, margin=0.0, resize="pad"
        )
        self.assertTrue(torch.allclose(actual, expected))

    def test_invalid_region_resize_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "resize"):
            crop_resize_regions(torch.zeros(1, 1, 8, 8), torch.tensor([[0., 0., 1., 1.]]), 8, resize="invalid")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.yaml"
            path.write_text(
                "stage2:\n  input_mode: filled_marker\n  glyph_code_mode: none\n  input_bias_resize: invalid\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "input_bias_resize"):
                load_config(path)

    def test_region_bias_evaluation_uses_expected_region_for_each_slot(self) -> None:
        class RegionRecordingModel:
            input_bias = "region"

            def __init__(self) -> None:
                self.regions: list[torch.Tensor] = []

            def __call__(self, images, input_ids, regions=None):
                self.regions.append(regions.cpu())
                return torch.zeros((1, input_ids.shape[1], 2))

        model = RegionRecordingModel()
        predictions = _predict_components(
            model,
            torch.zeros(3, 8, 8),
            ["⿱", "□", "⿰", "□", "□"],
            {"□": 0, "<FILLED>": 1, "⿱": 2, "⿰": 3},
            ["木", "日"],
            torch.device("cpu"),
        )

        self.assertEqual(predictions, ["木", "木", "木"])
        self.assertEqual(len(model.regions), 3)
        self.assertEqual(
            [tuple(region[0].tolist()) for region in model.regions],
            [
                (0.0, 0.0, 1.0, 0.5),
                (0.0, 0.5, 0.5, 1.0),
                (0.5, 0.5, 1.0, 1.0),
            ],
        )

    def test_model_output_vocabularies_are_separate_and_slot_loss_is_masked(self) -> None:
        stage1 = Stage1SkeletonClassifier(num_skeletons=3, pretrained=False, dropout=0)
        stage1_logits = stage1(torch.randn(2, 3, 32, 32))
        self.assertEqual(stage1_logits.shape, (2, 3))

        stage2 = Stage2SlotFiller(
            input_vocabulary_size=5,
            component_vocabulary_size=7,
            max_skeleton_length=3,
            pad_id=0,
            image_size=32,
            patch_size=16,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            attention_heads=4,
            feedforward_dim=32,
            dropout=0,
        )
        logits = stage2(torch.randn(2, 3, 32, 32), torch.tensor([[3, 1, 1], [3, 1, 1]]))
        self.assertEqual(logits.shape, (2, 3, 7))
        loss = slot_only_cross_entropy(logits, torch.tensor([1, 2]), torch.tensor([2, 3]))
        expected = torch.nn.functional.cross_entropy(logits[torch.arange(2), torch.tensor([1, 2])], torch.tensor([2, 3]))
        self.assertTrue(torch.allclose(loss, expected))

    def test_stage2_resnet_layer3_produces_projected_spatial_memory(self) -> None:
        model = Stage2SlotFiller(
            input_vocabulary_size=5,
            component_vocabulary_size=7,
            max_skeleton_length=3,
            pad_id=0,
            image_size=128,
            d_model=32,
            encoder_layers=1,
            decoder_layers=1,
            attention_heads=4,
            feedforward_dim=64,
            dropout=0,
            pretrained=False,
            encoder="resnet18",
            encoder_feature_layer="layer3",
        ).eval()
        images = torch.randn(1, 3, 128, 128)

        with torch.no_grad():
            feature_map = model.image_encoder(images)
            memory = model._encode_memory(images)
            logits = model(images, torch.tensor([[3, 1, 1]]))

        self.assertEqual(tuple(feature_map.shape), (1, 256, 8, 8))
        self.assertEqual(tuple(memory.shape), (1, 64, 32))
        self.assertEqual(model.memory_projection.in_features, 256)
        self.assertEqual(model.memory_projection.out_features, 32)
        self.assertEqual(tuple(logits.shape), (1, 3, 7))

        model_config = {
            "image_size": 128,
            "patch_size": 16,
            "d_model": 32,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 64,
            "dropout": 0.0,
            "pretrained": False,
            "encoder": "resnet18",
            "encoder_feature_layer": "layer3",
            "max_skeleton_length": 3,
            "pad_id": 0,
        }
        vocabularies = {
            "input_vocab": {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3, "⿱": 4},
            "component_vocab": {
                "日": 0, "月": 1, "木": 2, "水": 3, "火": 4, "金": 5, "土": 6,
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "stage2.pt"
            torch.save(
                {
                    "model_config": model_config,
                    "vocabularies": vocabularies,
                    "state_dict": model.state_dict(),
                    "experiment_config": {"data": {"image_size": 128}},
                },
                checkpoint_path,
            )
            loaded, loaded_vocabularies = load_stage2_checkpoint(
                checkpoint_path, torch.device("cpu")
            )

        self.assertEqual(loaded.encoder_type, "resnet18")
        self.assertEqual(loaded.image_encoder.feature_layer, "layer3")
        self.assertEqual(loaded.input_bias_resize, "stretch")
        self.assertEqual(loaded_vocabularies, vocabularies)

    def test_stage2_vit_encoder_keeps_patch_memory_and_identity_projection(self) -> None:
        model = Stage2SlotFiller(
            input_vocabulary_size=5,
            component_vocabulary_size=7,
            max_skeleton_length=3,
            pad_id=0,
            image_size=32,
            patch_size=16,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            attention_heads=4,
            feedforward_dim=32,
            dropout=0,
            pretrained=False,
            encoder="vit",
        ).eval()
        images = torch.randn(1, 3, 32, 32)
        input_ids = torch.tensor([[3, 1, 1]])

        with torch.no_grad():
            memory = model._encode_memory(images)
            actual = model(images, input_ids)
            target = model.skeleton_embedding(input_ids)
            target = target + model.skeleton_position_embedding[:, : input_ids.shape[1]]
            expected = model.output_projection(
                model.decoder(
                    target,
                    memory,
                    tgt_key_padding_mask=input_ids.eq(model.pad_id),
                    memory_key_padding_mask=None,
                )
            )

        self.assertEqual(tuple(memory.shape), (1, 4, 16))
        self.assertIsInstance(model.memory_projection, torch.nn.Identity)
        self.assertEqual(model.input_bias, "none")
        self.assertTrue(torch.equal(actual, expected))

    def test_region_bias_uses_one_encoder_call_for_the_whole_batch(self) -> None:
        model = Stage2SlotFiller(
            input_vocabulary_size=5,
            component_vocabulary_size=7,
            max_skeleton_length=3,
            pad_id=0,
            image_size=32,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            attention_heads=4,
            feedforward_dim=32,
            dropout=0,
            pretrained=False,
            encoder="resnet18",
            encoder_feature_layer="layer3",
            input_bias="region",
            input_bias_margin=0.1,
            input_bias_resize="pad",
        ).eval()
        encoder_inputs: list[torch.Tensor] = []
        hook = model.image_encoder.register_forward_hook(
            lambda _module, args, _output: encoder_inputs.append(args[0].detach().clone())
        )
        images = torch.randn(2, 3, 32, 32)
        input_ids = torch.tensor([[3, 1, 1], [3, 1, 1]])
        regions = torch.tensor(
            [[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]]
        )

        with torch.no_grad():
            logits = model(images, input_ids, regions=regions)
        hook.remove()

        self.assertEqual(tuple(logits.shape), (2, 3, 7))
        self.assertEqual(len(encoder_inputs), 1)
        self.assertEqual(tuple(encoder_inputs[0].shape), (2, 3, 32, 32))
        self.assertTrue(torch.equal(
            encoder_inputs[0], crop_resize_regions(images, regions, 32, margin=0.1, resize="pad")
        ))
        model_config = {
            "image_size": 32,
            "patch_size": 16,
            "d_model": 16,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "attention_heads": 4,
            "feedforward_dim": 32,
            "dropout": 0.0,
            "pretrained": False,
            "encoder": "resnet18",
            "encoder_feature_layer": "layer3",
            "input_bias": "region",
            "input_bias_margin": 0.1,
            "input_bias_resize": "pad",
            "max_skeleton_length": 3,
            "pad_id": 0,
        }
        vocabularies = {
            "input_vocab": {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3, "⿱": 4},
            "component_vocab": {
                "日": 0, "月": 1, "木": 2, "水": 3, "火": 4, "金": 5, "土": 6,
            },
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "region-stage2.pt"
            torch.save(
                {
                    "model_config": model_config,
                    "vocabularies": vocabularies,
                    "state_dict": model.state_dict(),
                    "experiment_config": {"data": {"image_size": 32}},
                },
                checkpoint_path,
            )
            loaded, _ = load_stage2_checkpoint(checkpoint_path, torch.device("cpu"))

        self.assertEqual(loaded.input_bias, "region")
        self.assertEqual(loaded.input_bias_margin, 0.1)
        self.assertEqual(loaded.input_bias_resize, "pad")

    def test_resnet18_feature_layers_return_spatial_feature_maps(self) -> None:
        images = torch.randn(1, 3, 128, 128)
        for layer, expected_shape in (("layer4", (1, 512, 4, 4)), ("layer3", (1, 256, 8, 8))):
            with self.subTest(layer=layer):
                encoder = ResNet18FeatureEncoder(pretrained=False, feature_layer=layer).eval()
                with torch.no_grad():
                    features = encoder(images)
                self.assertEqual(tuple(features.shape), expected_shape)

    def test_pretrained_vit_resizes_positions_for_configured_image_size(self) -> None:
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
                self.conv_proj = torch.nn.Conv2d(3, 768, kernel_size=16, stride=16)
                self.class_token = torch.nn.Parameter(torch.zeros(1, 1, 768))
                self.encoder = FakeEncoder()
                self.heads = torch.nn.Identity()

        with patch("torchvision.models.vit_b_16", return_value=FakeBackbone()):
            model = Stage1SkeletonClassifier(
                num_skeletons=3,
                encoder="vit",
                image_size=128,
                encoder_patch_size=16,
                encoder_hidden_dim=768,
                encoder_layers=12,
                pretrained=True,
            )

        images = torch.randn(2, 3, 128, 128)
        features = model.encoder(images)
        logits = model(images)

        self.assertEqual(features.shape, (2, 64, 768))
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(model.classifier[2].in_features, 768)

    def test_stage1_vit_hidden_dimension_and_layer_count_are_configurable(self) -> None:
        model = Stage1SkeletonClassifier(
            num_skeletons=4,
            encoder="vit",
            pretrained=False,
            image_size=32,
            encoder_patch_size=16,
            encoder_hidden_dim=32,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_feedforward_dim=64,
            dropout=0,
        )
        logits = model(torch.randn(2, 3, 32, 32))

        self.assertEqual(logits.shape, (2, 4))
        self.assertEqual(len(model.encoder.encoder.layers), 2)
        self.assertEqual(model.classifier[2].in_features, 32)

    def test_stage2_input_operator_vocabulary_is_fixed_across_splits(self) -> None:
        first_input, first_components = stage2_vocabularies(
            {"木", "日"}, [{"components": ["木"], "skeleton": ["⿰", "□", "□"]}]
        )
        second_input, second_components = stage2_vocabularies(
            {"木", "日"}, [{"components": ["日"], "skeleton": ["⿱", "□", "□"]}]
        )

        self.assertEqual(first_input, second_input)
        self.assertEqual(first_input["<PAD>"], 0)
        self.assertTrue(set(STRUCTURE_SYMBOLS).issubset(first_input))
        self.assertEqual(first_components, second_components)

    def test_stage2_loader_batches_input_ids_as_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            Image.new("RGB", (32, 32), color="white").save(image_path)
            record = {
                "image_path": str(image_path),
                "char": "明",
                "depth": 1,
                "skeleton": ["⿰", "□", "□"],
                "components": ["日", "月"],
            }
            loader = slot_loader(
                [record],
                {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3},
                {"日": 0, "月": 1},
                image_size=32,
                batch_size=2,
                workers=0,
                shuffle=False,
                max_skeleton_length=3,
            )

            batch = next(iter(loader))

            self.assertIsInstance(batch["input_ids"], torch.Tensor)
            self.assertEqual(batch["input_ids"].shape, (2, 3))

            region_loader = slot_loader(
                [record],
                {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3},
                {"日": 0, "月": 1},
                image_size=32,
                batch_size=2,
                workers=0,
                shuffle=False,
                max_skeleton_length=3,
                input_bias="region",
            )
            region_batch = next(iter(region_loader))
            self.assertEqual(tuple(region_batch["slot_region"].shape), (2, 4))
            self.assertTrue(
                torch.equal(
                    region_batch["slot_region"],
                    torch.tensor([[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]]),
                )
            )
    def test_depth_limited_unresolved_leaf_is_returned_without_indexing_missing_fallback(self) -> None:
        node = IDSNode("木")

        effective, resolved = resolve_effective_tree(
            node,
            depth=1,
            max_depth=1,
            eligible=set(),
            parsed_ids={},
            reverse_subtrees={},
        )

        self.assertEqual(effective.symbol, node.symbol)
        self.assertEqual(effective.children, node.children)
        self.assertFalse(resolved)
    def test_slot_position_keys_detect_left_right_reversal(self) -> None:
        left_right = parse_ids_expression("⿰木日")
        reversed_tree = parse_ids_expression("⿰日木")
        train_positions = set(zip(["木", "日"], tree_to_slot_positions(left_right)))
        test_pairs = list(zip(["日", "木"], tree_to_slot_positions(reversed_tree)))
        labels = ["position_known" if pair in train_positions else "position_novel" for pair in test_pairs]

        self.assertEqual(tree_to_slot_positions(left_right), ["⿰:0", "⿰:1"])
        self.assertEqual(labels, ["position_novel", "position_novel"])

    def test_split_is_deterministic_and_keeps_each_class_in_training(self) -> None:
        records = [
            {"char": char, "sample": index}
            for char in ("木", "日")
            for index in range(10)
        ]
        first = split_records(records, 0.6, 0.2, 7)
        second = split_records(records, 0.6, 0.2, 7)
        self.assertEqual(first, second)
        self.assertEqual({item["char"] for item in first["train"]}, {"木", "日"})
        self.assertEqual((len(first["train"]), len(first["validation"]), len(first["test"])), (12, 4, 4))

    def test_unseen_character_split_keeps_all_images_and_disjoins_classes(self) -> None:
        records = [
            {"char": chr(0x4E00 + class_index), "sample": sample_index}
            for class_index in range(10)
            for sample_index in range(class_index + 1)
        ]
        splits = split_records(records, 0.8, 0.1, 21, "unseen_character")
        class_sets = {name: {record["char"] for record in rows} for name, rows in splits.items()}

        self.assertFalse(class_sets["train"] & class_sets["validation"])
        self.assertFalse(class_sets["train"] & class_sets["test"])
        self.assertFalse(class_sets["validation"] & class_sets["test"])
        self.assertEqual(sum(map(len, splits.values())), len(records))
        self.assertEqual({record["sample"] for rows in splits.values() for record in rows},
                         {record["sample"] for record in records})
        self.assertEqual({name: len(chars) for name, chars in class_sets.items()},
                         {"train": 8, "validation": 1, "test": 1})

    def test_gzsl_split_preserves_class_assignment_and_holds_out_seen_samples(self) -> None:
        records = [
            {"char": chr(0x4E00 + class_index), "image_path": f"{class_index}/{sample_index}.png"}
            for class_index in range(10)
            for sample_index in range(20)
        ]
        unseen = split_records(records, 0.8, 0.1, 21, "unseen_character")
        first = split_records(records, 0.8, 0.1, 21, "unseen_character_gzsl", 0.1)
        second = split_records(records, 0.8, 0.1, 21, "unseen_character_gzsl", 0.1)

        for split_name in ("train", "validation", "test"):
            self.assertEqual(
                {row["char"] for row in first[split_name]},
                {row["char"] for row in unseen[split_name]},
            )
            self.assertEqual(first[split_name], second[split_name])
        train_paths = {row["image_path"] for row in first["train"]}
        seen_paths = {row["image_path"] for row in first["test_seen"]}
        original_seen_paths = {row["image_path"] for row in unseen["train"]}
        self.assertFalse(train_paths & seen_paths)
        self.assertEqual(train_paths | seen_paths, original_seen_paths)
        self.assertEqual(len(seen_paths), len(original_seen_paths) // 10)

    def test_stage1_validation_counts_unseen_skeletons_as_incorrect(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            records = []
            for index, skeleton in enumerate((["□"], ["⿰", "□", "□"])):
                image_path = Path(temp_dir) / f"{index}.png"
                Image.new("RGB", (32, 32), color="white").save(image_path)
                records.append(
                    {
                        "image_path": str(image_path),
                        "char": chr(0x4E00 + index),
                        "skeleton": skeleton,
                    }
                )
            loader = DataLoader(
                ImageRecordDataset(records, 32), batch_size=2, collate_fn=lambda rows: {
                    "image": torch.stack([row["image"] for row in rows]),
                    "skeleton": [row["skeleton"] for row in rows],
                    "char": [row["char"] for row in rows],
                }
            )
            model = Stage1SkeletonClassifier(1, pretrained=False, dropout=0)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()

            _, accuracy, kanji_accuracy = run_stage1_epoch(
                model,
                loader,
                None,
                torch.device("cpu"),
                {'["□"]': 0},
            )

            self.assertEqual(accuracy, 0.5)
            self.assertEqual(kanji_accuracy, 0.5)

    def test_stage2_epoch_returns_slot_accuracy_and_image_exact_match(self) -> None:
        class FixedModel:
            def train(self, mode: bool) -> None:
                self.training = mode

            def __call__(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
                logits = torch.zeros((2, 2, 2))
                logits[0, 0, 0] = 1
                logits[1, 1, 1] = 1
                return logits

        batch = {
            "image": torch.zeros((2, 3, 32, 32)),
            "input_ids": torch.zeros((2, 2), dtype=torch.long),
            "target_position": torch.tensor([0, 1]),
            "target_id": torch.tensor([0, 1]),
            "image_path": ["same-image.png", "same-image.png"],
        }

        loss, slot_accuracy, exact_match, focused_accuracy = run_stage2_epoch(
            FixedModel(), [batch], None, torch.device("cpu")
        )

        self.assertGreater(loss, 0.0)
        self.assertEqual(slot_accuracy, 1.0)
        self.assertEqual(exact_match, 1.0)
        self.assertEqual(focused_accuracy, 1.0)

    def test_oracle_evaluation_metrics_and_labnote_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "sample.png"
            Image.new("RGB", (32, 32), color="white").save(image_path)
            record = {
                "image_path": str(image_path),
                "char": "明",
                "depth": 1,
                "skeleton": ["⿰", "□", "□"],
                "components": ["日", "月"],
            }
            input_vocab = {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3}
            component_vocab = {"日": 0, "月": 1}
            model = _FixedSlotModel([0, 1])
            reverse_index = ReverseIDSIndex.from_trees({"明": parse_ids_expression("⿰日月")})
            metrics, rows = evaluate_oracle(
                model,
                [record],
                reverse_index,
                input_vocab,
                component_vocab,
                image_size=32,
                device=torch.device("cpu"),
            )
            self.assertEqual(metrics["overall"]["stage2.slot_accuracy"], 100.0)
            self.assertEqual(metrics["overall"]["stage2.slot_exact_match"], 100.0)
            self.assertEqual(metrics["overall"]["char.accuracy_oracle"], 100.0)
            self.assertEqual(metrics["overall"]["dict.hit_rate"], 100.0)
            self.assertEqual(metrics["by_depth"]["depth1plus"]["samples"], 1)
            self.assertEqual(metrics["by_depth"]["depth1plus"]["stage2.slot_accuracy"], 100.0)
            self.assertEqual(len(rows), 1)

            config = {
                "experiment": {"split": "unseen_character_gzsl", "title": "test", "train_ratio": 0.6, "validation_ratio": 0.2},
                "stage1": {"epochs": 1, "learning_rate": 0.001},
                "stage2": {
                    "input_mode": "filled_marker",
                    "encoder": "vit",
                    "pretrained": False,
                    "glyph_code_mode": "none",
                    "guidance_loss_weight": 0.0,
                    "triplet_loss_weight": 0.0,
                    "epochs": 1,
                    "learning_rate": 0.001,
                    "d_model": 16,
                    "encoder_layers": 1,
                    "decoder_layers": 1,
                    "patch_size": 16,
                },
            }
            metrics["stage1"] = {
                "stage1.skeleton_accuracy": 100.0,
                "stage1.kanji.skeleton_accuracy": 100.0,
                "by_depth": {"depth1": {"stage1.skeleton_accuracy": 100.0}},
                "kanji_by_depth": {"depth1": {"stage1.skeleton_accuracy": 100.0}},
                "kanji_by_root_operator": {"⿰": {"stage1.skeleton_accuracy": 100.0}},
            }
            metrics["strata"] = _stratified_metrics(
                rows, [], {str(image_path): ["⿰", "□", "□"]},
                [{"components": ["日", "月"]}],
            )
            metrics["position"] = _position_metrics(
                rows,
                [],
                [{"components": ["日", "月"], "slot_positions": ["⿰:0", "⿰:1"]}],
            )
            metrics["seen_character"] = {
                "kanji": {"classes": 1, "samples": 1, "char.accuracy_e2e": 100.0}
            }
            metrics["gzsl"] = {
                "kanji": {"classes": 2, "samples": 2, "char.accuracy_oracle": 50.0}
            }
            metrics["recognition_paths"] = {
                group: {
                    "correct": 1, "dictionary_hit_correct": 1, "direct_correct": 0,
                    "dictionary_hit_share": 100.0, "direct_share": 0.0,
                }
                for group in ("unseen_character", "seen_character")
            }
            metrics["component_frequency"] = {
                "bands": {
                    band: {"slots": 1, "stage2.slot_accuracy": 50.0}
                    for band in ("freq_unseen", "freq_1_99", "freq_100_999", "freq_1000plus")
                }
            }
            data_summary = {"split_classes": {"train": 2, "test": 1}, "split_samples": {"train": 8, "test": 2}}
            payload = build_labnote_payload(config, metrics, "baseline-test", Path("best.pt"), data_summary)
            self.assertEqual(payload["experiment"]["code"], "baseline-test")
            self.assertIsInstance(payload["experiment"]["date"], date)
            self.assertEqual(payload["conditions"]["train_classes"], 2)
            self.assertEqual(payload["conditions"]["test_classes"], 1)
            self.assertTrue(
                all(
                    "key" in item and isinstance(item["value"], (int, float))
                    for item in payload["metrics"]
                )
            )
            metric_keys = {item["key"] for item in payload["metrics"]}
            self.assertEqual(
                sum(item["key"] == "unseen_character.kanji.stage1.skeleton_accuracy"
                    for item in payload["metrics"]),
                1,
            )
            self.assertIn("unseen_character.depth1plus.stage2.slot_accuracy", metric_keys)
            self.assertIn(
                "unseen_character.depth1plus.position_novel.stage2.slot_accuracy",
                metric_keys,
            )
            self.assertIn("unseen_character.position_novel.stage2.slot_accuracy", metric_keys)
            self.assertIn("seen_character.kanji.char.accuracy_e2e", metric_keys)
            self.assertIn("gzsl.kanji.char.accuracy_oracle", metric_keys)
            self.assertIn("unseen_character.freq_1_99.stage2.slot_accuracy", metric_keys)
            self.assertIn("unseen_character.freq_1000plus.slots", metric_keys)


class _FixedSlotModel:
    def __init__(self, predictions: list[int]) -> None:
        self.predictions = predictions

    def eval(self):
        return self

    def __call__(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        logits = torch.full((1, input_ids.shape[1], 2), -10.0)
        for index, prediction in enumerate(self.predictions):
            logits[0, index + 1, prediction] = 10.0
        return logits


if __name__ == "__main__":
    unittest.main()