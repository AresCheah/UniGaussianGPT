"""Per-slot (latent-cell) semantic label tables for every token-file variant.

For each house, reads the composed scene (ckpt.pth) and its per-Gaussian semantic.npz
(compose_scene.py), folds the raw 3D-FRONT categories into the 23 classes, and replicates
the tokenizer's coordinate path exactly -- augmentation transform on world coordinates
(rot90/180/270 about z, then optional x-flip), 0.025 m rounding, //8 to latent cells -- to
take the majority class per cell. Every variant is checked against the real token file: a
table whose cell set disagrees with the tokens by more than 5% is not written.

Output: {out}/{house}/{variant}.npz with int32 coords (M,3) and uint8 label (M,), read by
the GPT datamodule through `data.slot_labels_path`.

Run from the repository root:
  python -m scripts.build_slot_labels --houses-file <list.txt> --tokens-root <tokens> \
      --gauss-root <compose root> --out <slot_labels>
"""
import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from data_construction.semantic_classes import fold_array


def _latest_iter_dir(root, house, inner_prefix="v0.025_sigmoid_uniform_tanh/point_cloud"):
    """Newest iteration_* directory of a scene."""
    cands = glob.glob(os.path.join(root, house, inner_prefix, "iteration_*"))
    if not cands:
        raise FileNotFoundError(f"no iteration_* under {root}/{house}/{inner_prefix}")
    return max(cands, key=lambda p: int(p.rsplit("iteration_", 1)[1]))

VOXEL = 0.025
STRIDE = 8

VARIANTS = ["ckpt"] + [
    f"ckpt_rot{d}{f}" for d in (0, 90, 180, 270) for f in ("", "_flipx")
]


def transform(coords: np.ndarray, variant: str) -> np.ndarray:
    c = coords.copy()
    if "rot90" in variant:
        c[:, 0], c[:, 1] = -coords[:, 1], coords[:, 0].copy()
    elif "rot180" in variant:
        c[:, 0], c[:, 1] = -coords[:, 0], -coords[:, 1]
    elif "rot270" in variant:
        c[:, 0], c[:, 1] = coords[:, 1], -coords[:, 0].copy()
    if "flipx" in variant:
        c[:, 0] = -c[:, 0]
    return c


def pack(lat: np.ndarray) -> np.ndarray:
    l = lat.astype(np.int64) + 4096
    assert l.min() >= 0 and l.max() < 8192
    return (l[:, 0] << 26) | (l[:, 1] << 13) | l[:, 2]


def majority_per_cell(lat: np.ndarray, cls: np.ndarray):
    key = pack(lat)
    order = np.argsort(key, kind="stable")
    key_s, cls_s = key[order], cls[order]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    ends = np.r_[starts[1:], len(key_s)]
    ukey = key_s[starts]
    maj = np.empty(len(starts), dtype=np.uint8)
    for i, (s, e) in enumerate(zip(starts, ends)):
        maj[i] = np.bincount(cls_s[s:e], minlength=23).argmax()
    coords = np.stack(
        [(ukey >> 26) - 4096, (ukey >> 13) & 0x1FFF, ukey & 0x1FFF], axis=1
    )
    coords[:, 1] -= 4096
    coords[:, 2] -= 4096
    return ukey, coords.astype(np.int32), maj


def one_house(args):
    house, tokens_root, out_root, gauss_root = args
    try:
        fit_dir = _latest_iter_dir(gauss_root, house)
        inner = os.path.relpath(fit_dir, os.path.join(gauss_root, house))
        d = torch.load(f"{fit_dir}/ckpt.pth",
                       map_location="cpu", weights_only=False)
        anchor = np.asarray(d["anchor"], dtype=np.float64)
        offset = 1.5 * VOXEL * np.tanh(np.asarray(d["offset"], dtype=np.float64))
        coords = anchor + offset
        # compose_scene.py writes one category per Gaussian, in ckpt order
        with np.load(f"{fit_dir}/semantic.npz") as z:
            cls = fold_array(z["category"]).astype(np.uint8)
        if len(cls) != len(coords):
            return house, "label_mismatch", ""
        os.makedirs(f"{out_root}/{house}", exist_ok=True)
        bad = []
        for var in VARIANTS:
            tok_path = f"{tokens_root}/{house}/{inner}/{var}.pt"
            if not os.path.exists(tok_path):
                continue
            c = transform(coords, var)
            lat = np.floor_divide(np.round(c / VOXEL).astype(np.int64), STRIDE)
            ukey, ucoords, maj = majority_per_cell(lat, cls)
            tok = torch.load(tok_path, map_location="cpu", weights_only=False)
            tkey = np.sort(pack(np.asarray(tok["coords"], dtype=np.int64)))
            # The consumer joins by coordinate and ignores unlabelled cells, so a few
            # boundary cells that round differently after the negating transforms are
            # harmless; a genuine misalignment (a translation) disagrees on ~100%.
            sym = np.setdiff1d(tkey, ukey, assume_unique=True).size + \
                  np.setdiff1d(ukey, tkey, assume_unique=True).size
            if sym > 0.05 * max(len(tkey), 1):
                bad.append(var)
                continue
            np.savez_compressed(f"{out_root}/{house}/{var}.npz",
                                coords=ucoords, label=maj)
        if bad:
            return house, "coord_mismatch", ",".join(bad)
        return house, "ok", ""
    except Exception as e:  # noqa: BLE001
        return house, "error", str(e)[:200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses-file", required=True)
    ap.add_argument("--tokens-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gauss-root", required=True,
                    help="composed scenes: <root>/<house>/v0.025_.../iteration_*/{ckpt.pth,semantic.npz}")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--report", default=None, help="append excluded (house, reason) lines here")
    args = ap.parse_args()

    with open(args.houses_file) as f:
        houses = [l.strip() for l in f if l.strip()]
    if args.limit:
        houses = houses[: args.limit]

    jobs = [(h, args.tokens_root, args.out, args.gauss_root) for h in houses]
    n_ok = 0
    lines = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (house, status, detail) in enumerate(
            ex.map(one_house, jobs, chunksize=4)
        ):
            if status == "ok":
                n_ok += 1
            else:
                lines.append(f"{house} {status} {detail}")
                print(f"BAD {house} {status} {detail}", flush=True)
            if (i + 1) % 200 == 0:
                print(f"[{i+1}/{len(houses)}] ok={n_ok}", flush=True)
    if args.report:
        with open(args.report, "a") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"done: {n_ok}/{len(houses)} ok, {len(lines)} excluded")


if __name__ == "__main__":
    main()
