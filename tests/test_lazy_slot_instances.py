from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from src.two_stage.data.pipeline import LazySlotInstanceDataset
from src.two_stage.experiment import slot_loader


class LazySlotTests(unittest.TestCase):
    def test_lazy_matches_eager_slots_and_skipped_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            image = Path(temporary) / "image.png"
            Image.new("RGB", (4, 4), "white").save(image)
            records = [
                {"char": "a", "image_path": str(image), "skeleton": ["□"], "components": ["missing"],
                 "depth": 0, "slot_positions": ["ROOT:0"]},
                {"char": "b", "image_path": str(image), "skeleton": ["⿰", "□", "□"],
                 "components": ["木", "missing"], "depth": 1, "slot_positions": ["⿰:0", "⿰:1"]},
                {"char": "c", "image_path": str(image), "skeleton": ["⿰", "□", "□"],
                 "components": ["木", "日"], "depth": 1, "slot_positions": ["⿰:0", "⿰:1"]},
            ]
            inputs = {"<PAD>": 0, "□": 1, "<FILLED>": 2, "⿰": 3}
            components = {"木": 0, "日": 1}
            for bias in ("none", "region"):
                eager = slot_loader(records, inputs, components, 4, 1, 0, False, 3, bias)
                lazy = slot_loader(records, inputs, components, 4, 1, 0, False, 3, bias, lazy=True)
                self.assertIsInstance(lazy.dataset, LazySlotInstanceDataset)
                self.assertEqual(len(eager.dataset), 3)
                self.assertEqual(len(lazy.dataset), len(eager.dataset))
                for index in range(len(eager.dataset)):
                    left, right = eager.dataset[index], lazy.dataset[index]
                    self.assertEqual(left.keys(), right.keys())
                    for key in left:
                        if isinstance(left[key], torch.Tensor):
                            self.assertTrue(torch.equal(left[key], right[key]), key)
                        else:
                            self.assertEqual(left[key], right[key], key)
                self.assertEqual(lazy.dataset[-1]["char"], "c")
                with self.assertRaises(IndexError):
                    _ = lazy.dataset[3]
                with self.assertRaises(IndexError):
                    _ = lazy.dataset[-4]

    def test_empty_lazy_slot_loader_fails(self) -> None:
        records = [{"char": "a", "image_path": "unused", "skeleton": ["□"],
                    "components": ["missing"], "depth": 0}]
        with self.assertRaisesRegex(ValueError, "No Stage 2 slot instances"):
            slot_loader(records, {"□": 0}, {"known": 0}, 4, 1, 0, False, 1, lazy=True)


if __name__ == "__main__":
    unittest.main()
