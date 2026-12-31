from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from src.two_stage.evaluate import (
    _flatten_labnote_metrics,
    _recognition_path_metrics,
    evaluate_stage1_checkpoint,
)
from src.two_stage.models.stage1_generator import (
    BOS_ID,
    EOS_ID,
    GENERATOR_TOKENS,
    PAD_ID,
    TOKEN_TO_ID,
    Stage1SkeletonGenerator,
    build_stage1_generator,
    teacher_forcing_batch,
)
from src.two_stage.pipeline.reconstruct import restore_ids
from src.two_stage.train_stage1 import _run_generator_epoch


def small_config() -> dict:
    return {
        "model_type": "generator", "encoder": "vit", "pretrained": False,
        "encoder_patch_size": 8, "encoder_layers": 1, "encoder_attention_heads": 4,
        "encoder_feedforward_dim": 32, "d_model": 16, "decoder_layers": 1,
        "attention_heads": 4, "feedforward_dim": 32, "dropout": 0.0,
        "max_skeleton_length": 7, "beam_width": 5,
    }


class Stage1GeneratorTests(unittest.TestCase):
    def test_teacher_forcing_and_real_training_step(self) -> None:
        skeletons = [["□"], ["⿰", "□", "□"]]
        inputs, targets = teacher_forcing_batch(skeletons, 7, torch.device("cpu"))
        self.assertEqual(inputs.tolist(), [
            [BOS_ID, TOKEN_TO_ID["□"], PAD_ID, PAD_ID],
            [BOS_ID, TOKEN_TO_ID["⿰"], TOKEN_TO_ID["□"], TOKEN_TO_ID["□"]],
        ])
        self.assertEqual(targets.tolist(), [
            [TOKEN_TO_ID["□"], EOS_ID, PAD_ID, PAD_ID],
            [TOKEN_TO_ID["⿰"], TOKEN_TO_ID["□"], TOKEN_TO_ID["□"], EOS_ID],
        ])
        model = build_stage1_generator(small_config(), 16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = model.output_projection.weight.detach().clone()
        batch = {"image": torch.randn(2, 3, 16, 16), "skeleton": skeletons, "has_ids": [True, False]}
        loss, _, _ = _run_generator_epoch(model, [batch], optimizer, torch.device("cpu"))
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(before, model.output_projection.weight))

    def test_validation_counts_overlength_skeletons_as_incorrect(self) -> None:
        model = build_stage1_generator(small_config(), 16).eval()
        long_tree = ["⿰", "⿰", "⿰", "⿰", "□", "□", "□", "□", "□"]
        batch = {
            "image": torch.randn(2, 3, 16, 16),
            "skeleton": [["□"], long_tree],
            "has_ids": [True, True],
        }
        with patch.object(model, "generate", return_value=[["□"], ["□"]]):
            loss, accuracy, kanji_accuracy = _run_generator_epoch(
                model, [batch], None, torch.device("cpu")
            )
        self.assertGreater(loss, 0)
        self.assertEqual((accuracy, kanji_accuracy), (0.5, 0.5))

    def test_constrained_beam_and_greedy_generate_complete_skeletons(self) -> None:
        sequences = [
            ["□"],
            ["⿰", "□", "□"],
            ["⿰", "⿱", "□", "□", "□"],
        ]
        model = build_stage1_generator(small_config(), 16).eval()

        def fake_encode(images):
            return images[:, :1, :1, :1].reshape(-1, 1, 1)

        def fake_decode(tokens, memory):
            logits = torch.full((len(tokens), tokens.shape[1], len(GENERATOR_TOKENS)), -100.0)
            for index in range(len(tokens)):
                expected = sequences[int(memory[index, 0, 0])]
                step = tokens.shape[1] - 1
                logits[index, -1, EOS_ID] = 100.0
                if step < len(expected):
                    logits[index, -1, TOKEN_TO_ID[expected[step]]] = 90.0
            return logits

        images = torch.zeros(3, 3, 16, 16)
        images[:, 0, 0, 0] = torch.arange(3)
        with patch.object(model, "encode", side_effect=fake_encode), patch.object(model, "decode", side_effect=fake_decode):
            for width in (1, 5):
                with self.subTest(width=width):
                    predicted = model.generate(images, beam_width=width)
                    self.assertEqual(predicted, sequences)
                    for skeleton in predicted:
                        self.assertTrue(restore_ids(skeleton, ["木"] * skeleton.count("□")))

    def test_length_limit_forces_a_complete_tree(self) -> None:
        model = build_stage1_generator(small_config(), 16).eval()
        def prefer_operator(tokens, memory):
            logits = torch.full((len(tokens), tokens.shape[1], len(GENERATOR_TOKENS)), -50.0)
            logits[:, -1, TOKEN_TO_ID["⿲"]] = 20.0
            logits[:, -1, TOKEN_TO_ID["□"]] = 10.0
            logits[:, -1, EOS_ID] = 0.0
            return logits
        with patch.object(model, "decode", side_effect=prefer_operator):
            prediction = model.generate(torch.zeros(1, 3, 16, 16), beam_width=5)[0]
        self.assertLessEqual(len(prediction), 7)
        self.assertTrue(restore_ids(prediction, ["木"] * prediction.count("□")))

    def test_beam_search_can_outperform_greedy(self) -> None:
        model = build_stage1_generator(small_config(), 16).eval()
        def branch_scores(tokens, _memory):
            logits = torch.full((len(tokens), tokens.shape[1], len(GENERATOR_TOKENS)), -30.0)
            for index, sequence in enumerate(tokens.tolist()):
                prefix = sequence[1:]
                if not prefix:
                    logits[index, -1, TOKEN_TO_ID["□"]] = 2.0
                    logits[index, -1, TOKEN_TO_ID["⿰"]] = 1.5
                elif prefix == [TOKEN_TO_ID["□"]]:
                    logits[index, -1, TOKEN_TO_ID["□"]] = 9.0
                    logits[index, -1, EOS_ID] = -9.0
                elif prefix in ([TOKEN_TO_ID["⿰"]], [TOKEN_TO_ID["⿰"], TOKEN_TO_ID["□"]]):
                    logits[index, -1, TOKEN_TO_ID["□"]] = 9.0
                else:
                    logits[index, -1, EOS_ID] = 9.0
            return logits
        image = torch.zeros(1, 3, 16, 16)
        with patch.object(model, "decode", side_effect=branch_scores):
            self.assertEqual(model.generate(image, beam_width=1), [["□"]])
            self.assertEqual(model.generate(image, beam_width=5), [["⿰", "□", "□"]])

    def test_pretrained_vit_exposes_projected_patch_tokens(self) -> None:
        class FakeEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pos_embedding = torch.nn.Parameter(torch.zeros(1, 197, 768))
                self.dropout = self.layers = self.ln = torch.nn.Identity()

        class FakeBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_proj = torch.nn.Conv2d(3, 768, 16, 16)
                self.class_token = torch.nn.Parameter(torch.zeros(1, 1, 768))
                self.encoder = FakeEncoder()
                self.heads = torch.nn.Identity()

        with patch("torchvision.models.vit_b_16", return_value=FakeBackbone()) as backbone:
            model = Stage1SkeletonGenerator(pretrained=True).eval()
        self.assertEqual(backbone.call_args.kwargs["weights"].name, "IMAGENET1K_V1")
        with torch.no_grad():
            memory = model.encode(torch.zeros(1, 3, 128, 128))
        self.assertEqual(tuple(memory.shape), (1, 64, 256))
        self.assertEqual(model.encoder.output_projection.in_features, 768)

    def test_checkpoint_roundtrip_and_stage2_length_limit(self) -> None:
        config = small_config()
        model = build_stage1_generator(config, 16)
        skeleton = ["⿰", "□", "□"]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = root / "sample.png"
            Image.new("RGB", (16, 16), "white").save(image)
            checkpoint = root / "stage1.pt"
            torch.save({
                "model_config": config,
                "state_dict": model.state_dict(),
                "vocabularies": {
                    "skeleton_to_id": {json.dumps(skeleton, ensure_ascii=False): 0},
                    "id_to_skeleton": {0: skeleton},
                    "generator_tokens": GENERATOR_TOKENS,
                },
            }, checkpoint)
            record = {"image_path": str(image), "char": "明", "skeleton": skeleton, "depth": 1, "has_ids": True}
            with patch.object(Stage1SkeletonGenerator, "generate", return_value=[skeleton]):
                metrics, predictions = evaluate_stage1_checkpoint(
                    checkpoint, [record], 16, torch.device("cpu"), 7
                )
            self.assertEqual(predictions[str(image)], skeleton)
            self.assertEqual(metrics["kanji_by_root_operator"]["⿰"]["stage1.skeleton_accuracy"], 100)
            with self.assertRaisesRegex(ValueError, "Stage 2 checkpoint limit"):
                evaluate_stage1_checkpoint(checkpoint, [record], 16, torch.device("cpu"), 6)

    def test_direct_and_dictionary_shares_may_overlap(self) -> None:
        rows = [
            {"has_ids": True, "character_correct": True, "dictionary_hit": True,
             "predicted_skeleton": ["□"], "predicted_components": ["木"], "char": "木"},
            {"has_ids": True, "character_correct": True, "dictionary_hit": False,
             "predicted_skeleton": ["□"], "predicted_components": ["日"], "char": "日"},
            {"has_ids": True, "character_correct": False, "dictionary_hit": True,
             "predicted_skeleton": ["□"], "predicted_components": ["月"], "char": "日"},
            {"has_ids": False, "character_correct": True, "dictionary_hit": True,
             "predicted_skeleton": ["□"], "predicted_components": ["あ"], "char": "あ"},
        ]
        result = _recognition_path_metrics(rows)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["dictionary_hit_share"], 50)
        self.assertEqual(result["direct_share"], 100)
        metrics = {
            "overall": {
                "stage2.slot_accuracy": 0, "stage2.slot_exact_match": 0,
                "char.accuracy_oracle": 0, "dict.hit_rate": 0,
            },
            "by_depth": {},
            "stage1": {
                "stage1.skeleton_accuracy": 50,
                "stage1.kanji.skeleton_accuracy": 50,
                "by_depth": {},
                "kanji_by_root_operator": {"⿰": {"stage1.skeleton_accuracy": 25}},
            },
            "strata": {"kanji": {"stage1.skeleton_accuracy": 50}},
            "recognition_paths": {"unseen_character": result, "seen_character": result},
        }
        items = _flatten_labnote_metrics(metrics, "unseen_character")
        flattened = {item["key"]: item["value"] for item in items}
        self.assertEqual(len(items), len(flattened))
        self.assertEqual(flattened["unseen_character.kanji.stage1.skeleton_accuracy"], 50)
        self.assertEqual(flattened["unseen_character.kanji.e2e_paths.direct_share"], 100)
        self.assertEqual(flattened["seen_character.kanji.e2e_paths.dictionary_hit_share"], 50)
        self.assertEqual(flattened["unseen_character.kanji.root_U2FF0.stage1.skeleton_accuracy"], 25)
        del metrics["strata"]
        standalone = _flatten_labnote_metrics(metrics, "unseen_character")
        self.assertEqual(
            next(item["value"] for item in standalone
                 if item["key"] == "unseen_character.kanji.stage1.skeleton_accuracy"),
            50,
        )
        del metrics["stage1"]
        metrics["strata"] = {"kanji": {"stage1.skeleton_accuracy": 75}}
        strata_only = _flatten_labnote_metrics(metrics, "unseen_character")
        self.assertEqual(
            next(item["value"] for item in strata_only
                 if item["key"] == "unseen_character.kanji.stage1.skeleton_accuracy"),
            75,
        )


if __name__ == "__main__":
    unittest.main()
