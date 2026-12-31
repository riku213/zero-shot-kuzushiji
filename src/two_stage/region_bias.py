from __future__ import annotations

import math
from typing import TypeAlias

import torch
from torch import Tensor
from torch.nn import functional as F

from src.structured_codebook import STRUCTURE_ARITY
from src.two_stage.pipeline.reconstruct import SLOT


Region: TypeAlias = tuple[float, float, float, float]
FULL_REGION: Region = (0.0, 0.0, 1.0, 1.0)
OPERATOR_CHILD_REGIONS: dict[str, tuple[Region, ...]] = {
    "⿰": ((0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 1.0, 1.0)),
    "⿱": ((0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 1.0)),
    "⿲": (
        (0.0, 0.0, 1 / 3, 1.0),
        (1 / 3, 0.0, 2 / 3, 1.0),
        (2 / 3, 0.0, 1.0, 1.0),
    ),
    "⿳": (
        (0.0, 0.0, 1.0, 1 / 3),
        (0.0, 1 / 3, 1.0, 2 / 3),
        (0.0, 2 / 3, 1.0, 1.0),
    ),
    "⿴": (FULL_REGION, (0.25, 0.25, 0.75, 0.75)),
    "⿵": (FULL_REGION, (0.2, 0.35, 0.8, 1.0)),
    "⿶": (FULL_REGION, (0.2, 0.0, 0.8, 0.65)),
    "⿷": (FULL_REGION, (0.35, 0.2, 1.0, 0.8)),
    "⿸": (FULL_REGION, (0.3, 0.3, 1.0, 1.0)),
    "⿹": (FULL_REGION, (0.0, 0.3, 0.7, 1.0)),
    "⿺": (FULL_REGION, (0.3, 0.0, 1.0, 0.7)),
    "⿻": (FULL_REGION, FULL_REGION),
}


def _relative_region(parent: Region, child: Region) -> Region:
    parent_x0, parent_y0, parent_x1, parent_y1 = parent
    child_x0, child_y0, child_x1, child_y1 = child
    parent_width = parent_x1 - parent_x0
    parent_height = parent_y1 - parent_y0
    return (
        parent_x0 + parent_width * child_x0,
        parent_y0 + parent_height * child_y0,
        parent_x0 + parent_width * child_x1,
        parent_y0 + parent_height * child_y1,
    )


def skeleton_slot_regions(skeleton: list[str] | tuple[str, ...]) -> list[Region]:
    tokens = list(skeleton)
    slot_regions: list[Region] = []
    cursor = 0

    def visit(parent_region: Region) -> None:
        nonlocal cursor
        if cursor >= len(tokens):
            raise ValueError("Skeleton ended before all operator children were read.")
        token = tokens[cursor]
        cursor += 1
        if token == SLOT:
            slot_regions.append(parent_region)
            return
        child_regions = OPERATOR_CHILD_REGIONS.get(token)
        if child_regions is None or len(child_regions) != STRUCTURE_ARITY.get(token):
            raise ValueError(f"No supported spatial regions for skeleton token {token!r}.")
        for child_region in child_regions:
            visit(_relative_region(parent_region, child_region))

    visit(FULL_REGION)
    if cursor != len(tokens):
        raise ValueError("Skeleton contains tokens after its root tree.")
    return slot_regions


def crop_resize_regions(
    images: Tensor,
    regions: Tensor,
    output_size: int,
    margin: float = 0.1,
    resize: str = "stretch",
) -> Tensor:
    if images.ndim != 4:
        raise ValueError("images must have shape (batch, channels, height, width).")
    if regions.shape != (images.shape[0], 4):
        raise ValueError("regions must have shape (batch, 4), one box per image.")
    if output_size < 1:
        raise ValueError("output_size must be positive.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be a finite non-negative value.")
    if resize not in {"stretch", "pad"}:
        raise ValueError("resize must be 'stretch' or 'pad'.")

    boxes = regions.to(device=images.device, dtype=images.dtype)
    x0, y0, x1, y1 = boxes.unbind(dim=1)
    width = x1 - x0
    height = y1 - y0
    x0 = (x0 - margin * width).clamp(0.0, 1.0)
    y0 = (y0 - margin * height).clamp(0.0, 1.0)
    x1 = (x1 + margin * width).clamp(0.0, 1.0)
    y1 = (y1 + margin * height).clamp(0.0, 1.0)

    centers = torch.arange(output_size, device=images.device, dtype=images.dtype) + 0.5
    if resize == "pad":
        image_height, image_width = images.shape[-2:]
        crop_width = (x1 - x0) * image_width
        crop_height = (y1 - y0) * image_height
        long_side = torch.maximum(crop_width, crop_height)
        scaled_width = (output_size * crop_width / long_side).round().clamp(1, output_size)
        scaled_height = (output_size * crop_height / long_side).round().clamp(1, output_size)
        left = torch.floor((output_size - scaled_width) / 2)
        top = torch.floor((output_size - scaled_height) / 2)
        x_fraction = (centers[None, :] - left[:, None]) / scaled_width[:, None]
        y_fraction = (centers[None, :] - top[:, None]) / scaled_height[:, None]
    else:
        x_fraction = centers[None, :] / output_size
        y_fraction = centers[None, :] / output_size
    x_positions = x0[:, None] + (x1 - x0)[:, None] * x_fraction
    y_positions = y0[:, None] + (y1 - y0)[:, None] * y_fraction
    grid_x = (2 * x_positions - 1)[:, None, :].expand(-1, output_size, -1)
    grid_y = (2 * y_positions - 1)[:, :, None].expand(-1, -1, output_size)
    grid = torch.stack((grid_x, grid_y), dim=-1)
    resized = F.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    if resize == "stretch":
        return resized

    x_offset = torch.minimum((x1 - x0) / 2, torch.full_like(x0, 0.5 / image_width))
    y_offset = torch.minimum((y1 - y0) / 2, torch.full_like(y0, 0.5 / image_height))
    corner_x = torch.stack((x0 + x_offset, x1 - x_offset), dim=1)
    corner_y = torch.stack((y0 + y_offset, y1 - y_offset), dim=1)
    corner_grid = torch.stack(
        (
            (2 * corner_x - 1)[:, None, :].expand(-1, 2, -1),
            (2 * corner_y - 1)[:, :, None].expand(-1, -1, 2),
        ),
        dim=-1,
    )
    corners = F.grid_sample(
        images, corner_grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    background = corners.mean(dim=(2, 3), keepdim=True)
    inside_x = (centers[None, :] >= left[:, None]) & (
        centers[None, :] < (left + scaled_width)[:, None]
    )
    inside_y = (centers[None, :] >= top[:, None]) & (
        centers[None, :] < (top + scaled_height)[:, None]
    )
    return torch.where(inside_y[:, None, :, None] & inside_x[:, None, None, :], resized, background)
