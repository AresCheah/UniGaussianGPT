"""Semantic categories for generated and encoded scenes.

The GPT's category head reads the final hidden state after each latent's feature token
(Sec. 4.2 of the paper). This module turns those per-latent predictions into per-Gaussian
categories: every decoded Gaussian takes the prediction of the latent cell that contains
its final center.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import torch

DEFAULT_CLASSES_JSON = Path(__file__).resolve().parent.parent / "conf" / "semantic_classes.json"
SH_C0 = 0.28209479177387814


def load_semantic_classes(path: Optional[str | Path] = None) -> dict:
    """The class list: `labels`, `colors` (RGB 0-255) and `ignore_class_ids`."""
    with open(path or DEFAULT_CLASSES_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


@torch.no_grad()
def latent_categories(
    gpt_model,
    tokens: torch.Tensor,
    *,
    tokens_per_latent: int,
    bos_token_id: int,
    ignore_class_ids: Iterable[int] = (),
) -> Optional[torch.Tensor]:
    """Category of every latent in one sparse token sequence.

    `tokens` holds whole latents (position + feature tokens), without BOS or EOS. A
    teacher-forced pass reads the category head at each latent's last token; excluded
    classes are masked before the argmax. Returns (num_latents,) long, or None when the
    model has no category head.
    """
    transformer = gpt_model.transformer
    if getattr(transformer, "semantic_head", None) is None:
        return None
    tokens = tokens.reshape(-1).to(dtype=torch.long)
    num_latents = tokens.numel() // tokens_per_latent
    if num_latents == 0:
        return torch.zeros(0, dtype=torch.long, device=tokens.device)
    tokens = tokens[: num_latents * tokens_per_latent]
    bos = torch.full((1,), bos_token_id, dtype=torch.long, device=tokens.device)
    inp = torch.cat([bos, tokens]).unsqueeze(0)
    # any tensor of the input's shape switches the head on in the inference branch
    _, sem_logits = gpt_model(input_ids=inp, semantic_targets=torch.zeros_like(inp))
    last_token = tokens_per_latent * (
        1 + torch.arange(num_latents, device=tokens.device)
    )
    logits = sem_logits[0, last_token].float()
    ignore = [int(c) for c in ignore_class_ids]
    if ignore:
        logits[:, ignore] = float("-inf")
    return logits.argmax(dim=-1)


def gaussian_categories(
    means: torch.Tensor,
    latent_coords: torch.Tensor,
    latent_classes: torch.Tensor,
    *,
    grid_size: float,
    stride: int,
) -> torch.Tensor:
    """Per-Gaussian category from the latent cell containing each Gaussian's center.

    `means` are decoded centers in meters, `latent_coords` the (M, 3) latent coordinates
    passed to the decoder and `latent_classes` their (M,) categories. A Gaussian whose
    offset moved its center into a cell without a latent takes the nearest latent cell.
    """
    device = means.device
    latent_coords = latent_coords.to(device=device, dtype=torch.long)
    latent_classes = latent_classes.to(device=device, dtype=torch.long)
    if means.numel() == 0 or latent_coords.numel() == 0:
        return torch.zeros(means.shape[0], dtype=torch.long, device=device)

    cell = torch.div(
        torch.round(means.float() / grid_size).long(), stride, rounding_mode="floor"
    )
    lo = torch.minimum(cell.min(0).values, latent_coords.min(0).values)
    span = torch.maximum(cell.max(0).values, latent_coords.max(0).values) - lo + 1

    def pack(c):
        c = c - lo
        return (c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]

    key = pack(latent_coords)
    order = torch.argsort(key)
    key_sorted, class_sorted = key[order], latent_classes[order]
    query = pack(cell)
    pos = torch.searchsorted(key_sorted, query).clamp(max=key_sorted.numel() - 1)
    found = key_sorted[pos] == query
    out = torch.where(found, class_sorted[pos], torch.zeros_like(pos))

    missing = (~found).nonzero(as_tuple=True)[0]
    if missing.numel():
        centers = latent_coords.float()
        for chunk in missing.split(65536):
            d = torch.cdist(cell[chunk].float(), centers)
            out[chunk] = latent_classes[d.argmin(dim=1)]
    return out


def semantic_sh0(categories: torch.Tensor, colors) -> torch.Tensor:
    """Degree-0 SH coefficients that render each Gaussian in its class color."""
    palette = torch.tensor(colors, dtype=torch.float32, device=categories.device) / 255.0
    rgb = palette[categories.long().clamp(0, palette.shape[0] - 1)]
    return (rgb - 0.5) / SH_C0


def color_by_semantics(scene, classes_json: Optional[str | Path] = None):
    """A copy of a GaussianScene rendered in class colors (needs `scene.semantic`)."""
    from utils.render import GaussianScene

    if scene.semantic is None:
        raise ValueError(
            "Scene has no per-Gaussian categories; decode it with a GPT that has a "
            "category head."
        )
    colors = load_semantic_classes(classes_json)["colors"]
    return GaussianScene(
        means=scene.means,
        sh0=semantic_sh0(scene.semantic, colors).to(scene.sh0.dtype),
        opacities=scene.opacities,
        scales=scene.scales,
        quats=scene.quats,
        sh=None,
        semantic=scene.semantic,
    )
