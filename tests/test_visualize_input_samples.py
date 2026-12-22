from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.two_stage.data.pipeline import IMAGE_MEAN, IMAGE_STD, image_to_tensor
from src.two_stage.region_bias import crop_resize_regions
from src.two_stage.visualize_input_samples import make_index, save_samples, select_samples


class VisualizeInputSamplesTests(unittest.TestCase):
    def test_selects_only_eligible_records_reproducibly(self) -> None:
        records = [
            {"image_path": str(i), "has_ids": i != 0, "depth": 0 if i == 1 else 1}
            for i in range(12)
        ]
        selected = select_samples(records, 5, 42)
        self.assertEqual(selected, select_samples(list(reversed(records)), 5, 42))
        self.assertTrue(all(item["has_ids"] and item["depth"] >= 1 for item in selected))
        self.assertEqual(len({item["image_path"] for item in selected}), 5)
        with self.assertRaisesRegex(ValueError, "Need 11"):
            select_samples(records, 11, 42)

    def test_saves_model_crops_and_refuses_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.png"
            image = np.full((16, 16, 3), 210, dtype=np.uint8)
            image[3:13, 2:6] = 20
            Image.fromarray(image).save(source)
            records = [{
                "image_path": str(source), "char": "相", "codepoint": "U+76F8",
                "skeleton": ["⿰", "□", "⿱", "□", "□"],
                "components": ["木", "日", "月"],
                "slot_positions": ["⿰:0", "⿱:0", "⿱:1"],
            }]
            output_dirs = {"stretch": root / "stretch", "pad": root / "pad"}
            self.assertEqual(save_samples(records, output_dirs, 128, 0.1), 3)
            rows = make_index(records)
            self.assertEqual([row["parent_operator"] for row in rows], ["⿰", "⿱", "⿱"])
            self.assertEqual(rows[1]["y1"], 0.5)
            names = {row["filename"] for row in rows}
            for resize, directory in output_dirs.items():
                self.assertEqual({path.name for path in directory.glob("*.png")}, names)
                with (directory / "index.csv").open(encoding="utf-8-sig", newline="") as handle:
                    index = list(csv.DictReader(handle))
                self.assertEqual(len(index), 3)
                tensor = image_to_tensor(source, 128).unsqueeze(0)
                region = torch.tensor([[rows[0][key] for key in ("x0", "y0", "x1", "y1")]])
                crop = crop_resize_regions(tensor, region, 128, 0.1, resize)[0]
                mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
                std = torch.tensor(IMAGE_STD).view(3, 1, 1)
                expected = ((crop * std + mean).clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
                with Image.open(directory / rows[0]["filename"]) as saved:
                    self.assertEqual(saved.size, (128, 128))
                    self.assertTrue(np.array_equal(np.asarray(saved), expected.numpy()))
            with self.assertRaises(FileExistsError):
                save_samples(records, output_dirs, 128, 0.1)

    def test_rejects_mismatched_slot_metadata(self) -> None:
        record = {
            "image_path": "test.png", "char": "相", "codepoint": "U+76F8",
            "skeleton": ["⿰", "□", "□"], "components": ["木"], "slot_positions": ["⿰:0"],
        }
        with self.assertRaisesRegex(ValueError, "Slot metadata"):
            make_index([record])


if __name__ == "__main__":
    unittest.main()
