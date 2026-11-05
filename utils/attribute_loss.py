"""Attribute loss: supervise decoded Gaussian attributes directly in 3D.

The rendering terms of the VQ-VAE objective constrain a Gaussian only through the pixels
it contributes to, so surfaces that no sampled camera sees (the floor under a sofa, the
back of a wardrobe) receive little or no gradient. This term compares each decoded
Gaussian's opacity, scale and color with the mean input attributes of the base voxel it
falls in, without rendering.

Input and reconstruction have no index correspondence (the tokenizer can change the number
and location of primitives), so they are matched through the shared base-voxel grid.
Decoded Gaussians in voxels without input support get no attribute gradient; their
existence is handled by the occupancy loss.
"""
from typing import Dict, Optional

import torch

from conf.dataclasses import PCKeys


def _cell_key(idx: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    """One int64 per (batch, cell), so points of different scenes never match."""
    idx = idx - idx.min(dim=0, keepdim=True).values
    span = idx.max(dim=0).values + 2
    flat = (idx[:, 0] * span[1] + idx[:, 1]) * span[2] + idx[:, 2]
    return batch.to(torch.int64) * (int(span[0] * span[1] * span[2]) + 1) + flat


# Log-scales are divided by r to balance their magnitude against opacity and color.
_SCALE_DIV = {PCKeys.SCALES: 3.0}


def attribute_loss(
    decoded: Dict,
    target: Dict,
    cell: float = 0.025,
    keys=(PCKeys.OPACITIES, PCKeys.SCALES, PCKeys.SH0),
    count_weighted: bool = True,
) -> Optional[torch.Tensor]:
    """Mean L1 between each decoded point's attributes and its voxel's input mean.

    Opacity is compared after the sigmoid; scales are log-scales divided by r=3; color is
    the degree-0 SH. Each attribute group is averaged over its channels, and the groups
    are averaged with equal weight. With `count_weighted`, each decoded point is weighted
    by the number of input Gaussians in its voxel.

    Returns None when no decoded point lands in an input voxel, so the caller can skip the
    term instead of adding a zero.
    """
    d_xyz = decoded[PCKeys.COORDS]
    t_xyz = target[PCKeys.COORDS]
    if d_xyz.numel() == 0 or t_xyz.numel() == 0:
        return None
    d_b = decoded.get(PCKeys.BATCH)
    t_b = target.get(PCKeys.BATCH)
    if d_b is None or t_b is None:
        d_b = torch.zeros(len(d_xyz), dtype=torch.int64, device=d_xyz.device)
        t_b = torch.zeros(len(t_xyz), dtype=torch.int64, device=t_xyz.device)

    origin = torch.minimum(d_xyz.min(0).values, t_xyz.min(0).values).detach()
    d_idx = torch.floor((d_xyz.detach() - origin) / cell).to(torch.int64)
    t_idx = torch.floor((t_xyz.detach() - origin) / cell).to(torch.int64)
    both = torch.cat([d_idx, t_idx], 0)
    bothb = torch.cat([d_b, t_b], 0)
    keys_all = _cell_key(both, bothb)
    d_key, t_key = keys_all[: len(d_idx)], keys_all[len(d_idx):]

    uniq, inv = torch.unique(t_key, return_inverse=True)
    pos = torch.searchsorted(uniq, d_key)
    pos = pos.clamp(max=len(uniq) - 1)
    hit = uniq[pos] == d_key
    if not bool(hit.any()):
        if not getattr(attribute_loss, "_warned", False):
            attribute_loss._warned = True
            print(
                "attribute_loss: no decoded point falls in an input voxel "
                f"(cell={cell}). The target must be taken before the encoder "
                "converts the input coordinates to voxel indices.",
                flush=True,
            )
        return None

    loss = d_xyz.new_zeros(())
    n_terms = 0
    for k in keys:
        if k not in decoded or k not in target:
            continue
        dv = decoded[k]
        tv = target[k]
        if dv.dim() == 1:
            dv = dv.unsqueeze(1)
        if tv.dim() == 1:
            tv = tv.unsqueeze(1)
        dv = dv.reshape(len(d_xyz), -1).to(torch.float32)
        tv = tv.reshape(len(t_xyz), -1).to(torch.float32)
        if dv.shape[1] != tv.shape[1]:
            continue
        if k == PCKeys.OPACITIES:
            dv = torch.sigmoid(dv)
            tv = torch.sigmoid(tv)
        div = _SCALE_DIV.get(k)
        if div:
            dv = dv / div
            tv = tv / div
        # per-voxel mean of the input attribute
        summed = torch.zeros(len(uniq), tv.shape[1], device=tv.device, dtype=tv.dtype)
        summed.index_add_(0, inv, tv)
        count = torch.zeros(len(uniq), 1, device=tv.device, dtype=tv.dtype)
        count.index_add_(0, inv, torch.ones(len(tv), 1, device=tv.device, dtype=tv.dtype))
        mean = summed / count.clamp_min(1.0)
        err = (dv[hit] - mean[pos[hit]]).abs().mean(dim=1)
        if count_weighted:
            w = count[pos[hit], 0]
            loss = loss + (err * w).sum() / w.sum().clamp_min(1.0)
        else:
            loss = loss + err.mean()
        n_terms += 1
    if n_terms == 0:
        return None
    return loss / n_terms
