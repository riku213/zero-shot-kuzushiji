from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.structured_codebook import STRUCTURE_ARITY, STRUCTURE_SYMBOLS
from src.two_stage.models.image_encoder import ResNet18FeatureEncoder
from src.two_stage.models.stage2_filler import VisionTransformerEncoder
from src.two_stage.pipeline.reconstruct import SLOT


GENERATOR_TOKENS = ["<PAD>", "<BOS>", "<EOS>", SLOT, *STRUCTURE_SYMBOLS]
TOKEN_TO_ID = {token: index for index, token in enumerate(GENERATOR_TOKENS)}
PAD_ID = TOKEN_TO_ID["<PAD>"]
BOS_ID = TOKEN_TO_ID["<BOS>"]
EOS_ID = TOKEN_TO_ID["<EOS>"]


class Stage1SkeletonGenerator(nn.Module):
    def __init__(
        self,
        image_size: int = 128,
        encoder: str = "vit",
        pretrained: bool = True,
        encoder_feature_layer: str = "layer3",
        patch_size: int = 16,
        encoder_layers: int = 12,
        encoder_attention_heads: int = 12,
        encoder_feedforward_dim: int = 3072,
        d_model: int = 256,
        decoder_layers: int = 3,
        attention_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.1,
        max_skeleton_length: int = 9,
        beam_width: int = 5,
    ) -> None:
        super().__init__()
        if max_skeleton_length < 1 or beam_width < 1:
            raise ValueError("max_skeleton_length and beam_width must be positive.")
        if encoder == "vit":
            self.encoder = VisionTransformerEncoder(
                image_size, patch_size, d_model, encoder_layers,
                encoder_attention_heads, encoder_feedforward_dim, dropout, pretrained,
            )
            self.memory_projection = nn.Identity()
        elif encoder == "resnet18":
            self.encoder = ResNet18FeatureEncoder(pretrained, encoder_feature_layer)
            self.memory_projection = nn.Linear(self.encoder.output_channels, d_model)
        else:
            raise ValueError("Stage 1 generator encoder must be 'vit' or 'resnet18'.")
        self.encoder_type = encoder
        self.max_skeleton_length = max_skeleton_length
        self.beam_width = beam_width
        self.embedding = nn.Embedding(len(GENERATOR_TOKENS), d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Parameter(torch.empty(1, max_skeleton_length + 1, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model, attention_heads, feedforward_dim, dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(layer, decoder_layers, norm=nn.LayerNorm(d_model))
        self.output_projection = nn.Linear(d_model, len(GENERATOR_TOKENS))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        if self.encoder_type == "resnet18":
            features = features.flatten(2).transpose(1, 2)
        return self.memory_projection(features)

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] > self.position_embedding.shape[1]:
            raise ValueError("Decoder input exceeds max_skeleton_length.")
        target = self.embedding(tokens) + self.position_embedding[:, :tokens.shape[1]]
        causal_mask = torch.ones(
            tokens.shape[1], tokens.shape[1], dtype=torch.bool, device=tokens.device
        ).triu(1)
        decoded = self.decoder(
            target, memory, tgt_mask=causal_mask, tgt_key_padding_mask=tokens.eq(PAD_ID)
        )
        return self.output_projection(decoded)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return self.decode(input_ids, self.encode(images))

    @torch.no_grad()
    def generate(self, images: torch.Tensor, beam_width: int | None = None) -> list[list[str]]:
        width = self.beam_width if beam_width is None else beam_width
        if width < 1:
            raise ValueError("beam_width must be positive.")
        memory = self.encode(images)
        batch, memory_length, hidden = memory.shape
        memory = memory[:, None].expand(-1, width, -1, -1).reshape(batch * width, memory_length, hidden)
        sequences = torch.full((batch, width, 1), BOS_ID, dtype=torch.long, device=images.device)
        scores = torch.full((batch, width), -torch.inf, device=images.device)
        scores[:, 0] = 0
        remaining = torch.ones((batch, width), dtype=torch.long, device=images.device)
        finished = torch.zeros((batch, width), dtype=torch.bool, device=images.device)
        changes = torch.tensor(
            [0, 0, 0, -1, *(STRUCTURE_ARITY[token] - 1 for token in STRUCTURE_SYMBOLS)],
            device=images.device,
        )
        vocab_size = len(GENERATOR_TOKENS)
        for step in range(self.max_skeleton_length + 1):
            flat_tokens = sequences.reshape(batch * width, -1)
            log_probs = F.log_softmax(self.decode(flat_tokens, memory)[:, -1], dim=-1)
            log_probs = log_probs.reshape(batch, width, vocab_size)
            new_remaining = remaining[:, :, None] + changes
            structural = torch.arange(vocab_size, device=images.device) >= TOKEN_TO_ID[SLOT]
            possible = (
                (~finished[:, :, None])
                & (remaining[:, :, None] > 0)
                & structural
                & (new_remaining <= self.max_skeleton_length - step - 1)
            )
            possible[:, :, EOS_ID] = (~finished) & remaining.eq(0)
            log_probs = log_probs.masked_fill(~possible, -torch.inf)
            log_probs[:, :, PAD_ID] = torch.where(
                finished, torch.zeros_like(scores), torch.full_like(scores, -torch.inf)
            )
            candidates = scores[:, :, None] + log_probs
            scores, selected = candidates.reshape(batch, -1).topk(width, dim=-1)
            parents = torch.div(selected, vocab_size, rounding_mode="floor")
            tokens = selected.remainder(vocab_size)
            sequences = torch.gather(
                sequences, 1, parents[:, :, None].expand(-1, -1, sequences.shape[-1])
            )
            sequences = torch.cat((sequences, tokens[:, :, None]), dim=-1)
            remaining = torch.gather(remaining, 1, parents) + changes[tokens]
            finished = torch.gather(finished, 1, parents) | tokens.eq(EOS_ID)
            if bool(finished.all()):
                break
        if not bool((finished[:, 0] & torch.isfinite(scores[:, 0])).all()):
            raise RuntimeError("Beam search could not produce a complete skeleton.")
        result: list[list[str]] = []
        for sequence in sequences[:, 0, 1:].tolist():
            end = sequence.index(EOS_ID)
            result.append([GENERATOR_TOKENS[token] for token in sequence[:end]])
        return result


def build_stage1_generator(config: dict[str, Any], image_size: int) -> Stage1SkeletonGenerator:
    return Stage1SkeletonGenerator(
        image_size=image_size,
        encoder=str(config.get("encoder", "vit")),
        pretrained=bool(config.get("pretrained", True)),
        encoder_feature_layer=str(config.get("encoder_feature_layer", "layer3")),
        patch_size=int(config.get("encoder_patch_size", 16)),
        encoder_layers=int(config.get("encoder_layers", 12)),
        encoder_attention_heads=int(config.get("encoder_attention_heads", 12)),
        encoder_feedforward_dim=int(config.get("encoder_feedforward_dim", 3072)),
        d_model=int(config["d_model"]),
        decoder_layers=int(config["decoder_layers"]),
        attention_heads=int(config["attention_heads"]),
        feedforward_dim=int(config["feedforward_dim"]),
        dropout=float(config["dropout"]),
        max_skeleton_length=int(config["max_skeleton_length"]),
        beam_width=int(config["beam_width"]),
    )


def teacher_forcing_batch(
    skeletons: list[list[str]], max_skeleton_length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if not skeletons or any(not skeleton or len(skeleton) > max_skeleton_length for skeleton in skeletons):
        raise ValueError("Every training skeleton must fit within max_skeleton_length.")
    length = max(len(skeleton) for skeleton in skeletons) + 1
    inputs = torch.full((len(skeletons), length), PAD_ID, dtype=torch.long, device=device)
    targets = torch.full_like(inputs, PAD_ID)
    for index, skeleton in enumerate(skeletons):
        token_ids = [TOKEN_TO_ID[token] for token in skeleton]
        inputs[index, :len(token_ids) + 1] = torch.tensor([BOS_ID, *token_ids], device=device)
        targets[index, :len(token_ids) + 1] = torch.tensor([*token_ids, EOS_ID], device=device)
    return inputs, targets
