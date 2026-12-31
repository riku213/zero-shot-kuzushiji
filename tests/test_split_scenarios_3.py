from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.two_stage.split_redesign_survey import frequency_split, is_kanji
from src.two_stage.split_scenarios_3 import calculate_scenarios, main, select_known_count


class ThreeSplitScenariosTests(unittest.TestCase):
    def test_select_known_count_matches_exhaustive_search_and_ties(self) -> None:
        counts = Counter({"あ": 20, "一": 10, "丁": 8, "七": 6, "万": 4, "丈": 2})
        n = sum(is_kanji(c) for c in counts)
        for target in range(22):
            expected = min(range(n + 1), key=lambda k: (
                abs(sum(counts[c] for c in frequency_split(counts, k)[2]) - target), -k
            ))
            self.assertEqual(select_known_count(counts, target), expected)
        self.assertEqual(select_known_count(counts, 6), 3)
        with self.assertRaises(ValueError):
            select_known_count(counts, -1)

    def test_metrics_and_unseen_class_distributions(self) -> None:
        counts = Counter({"あ": 20, "一": 10, "丁": 8, "七": 6, "万": 4, "丈": 2})
        classes = {
            "あ": {"depth": 0, "components": ["A"], "slot_positions": ["root"]},
            "一": {"depth": 0, "components": ["B"], "slot_positions": ["left"]},
            "丁": {"depth": 2, "components": ["A", "B"], "slot_positions": ["root", "right"]},
            "七": {"depth": 1, "components": ["A"], "slot_positions": ["root"]},
            "万": {"depth": 1, "components": ["A", "C"], "slot_positions": ["other", "root"]},
            "丈": {"depth": 0, "components": ["D"], "slot_positions": ["root"]},
        }
        rows, assignments = calculate_scenarios(counts, classes, 0.1, (12, 18))
        row = rows[0]
        self.assertEqual((row["known_classes_all"], row["known_classes_kanji"]), (2, 1))
        self.assertEqual((row["known_train_samples_all"], row["known_train_samples_kanji"]), (27, 9))
        self.assertEqual((row["validation_classes"], row["validation_samples"]), (2, 8))
        self.assertEqual((row["unseen_classes"], row["unseen_samples"]), (2, 12))
        self.assertEqual(row["component_type_coverage"], 2 / 3)
        self.assertEqual(row["component_slot_coverage"], 20 / 24)
        self.assertEqual(row["position_novel_rate"], 12 / 24)
        self.assertEqual((row["depth1_classes"], row["depth1_samples"]), (1, 4))
        self.assertEqual((row["depth2plus_classes"], row["depth2plus_samples"]), (1, 8))
        self.assertEqual((row["all_known_classes"], row["all_known_samples"]), (1, 8))
        self.assertEqual((row["partial_unseen_classes"], row["partial_unseen_samples"]), (1, 4))
        self.assertEqual((rows[1]["all_unseen_classes"], rows[1]["all_unseen_samples"]), (2, 12))
        self.assertEqual(
            [a["character"] for a in assignments if a["target_unseen_samples"] == 12 and a["split"] == "unseen"],
            ["丁", "万"],
        )

    def test_main_outputs_and_document_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            for name in ("a", "b"):
                (data / name).mkdir(parents=True)
            config = root / "config.yaml"
            config.write_text("test: true\n", encoding="utf-8")
            records = [
                {"char": char, "image_path": str(data / doc / "characters" / char / f"{i}.jpg"),
                 "components": [char], "slot_positions": ["root"], "depth": 0}
                for doc, char, number in (("a", "一", 2), ("b", "一", 1), ("b", "あ", 2))
                for i in range(number)
            ]
            settings = {
                "data": {"root": str(data), "ids_files": [], "radical_codes": str(root / "codes.pkl"),
                         "render_metadata": str(root / "metadata.json"), "image_root": str(root), "max_ids_depth": 6},
                "experiment": {"split": "unseen_character_gzsl", "seen_test_ratio": 0.1, "seed": 42},
            }
            output = root / "results"
            args = ["survey", "--config", str(config), "--output-dir", str(output), "--exclude-document", "a"]
            with patch.object(sys, "argv", args), \
                 patch("src.two_stage.split_scenarios_3.load_config", return_value=settings), \
                 patch("src.two_stage.split_scenarios_3.prepare_class_records", return_value=(records, None, {"samples": 5})):
                main()
            self.assertEqual({p.name for p in output.iterdir()}, {"scenarios.csv", "assignments.csv", "summary.md"})
            with (output / "scenarios.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["unseen_samples"], "1")
            self.assertIn("除外文書: a", (output / "summary.md").read_text(encoding="utf-8"))
            with patch.object(sys, "argv", args), self.assertRaises(FileExistsError):
                main()


if __name__ == "__main__":
    unittest.main()
