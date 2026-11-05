"""Pruned PUP output (INRIA ply, SH degree 0) -> asset npz (pos/quat/scale/rgb/opacity).

With --albedo-asset and the src_idx.npy sidecar that apply_patches.py makes PUP write, the
rgb of every survivor is taken from its source row of the converted asset, i.e. the texture
albedo; bake_furniture.py then transfers each placed instance's own lighting onto it. Without
them the fine-tuned (lit) colours are kept.

  python -m data_construction.pup.ply_to_npz --ply <model>/point_cloud/iteration_35000/point_cloud.ply \\
      --albedo-asset <converted>/<jid>.npz --out <pruned>/<jid>.npz
"""
import argparse
import os

import numpy as np

C0 = 0.28209479177387814


def read_ply(path):
    from plyfile import PlyData
    v = PlyData.read(path).elements[0]
    pos = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float32)
    op = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], np.float64)))
    scale = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1)).astype(np.float32)
    quat = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1).astype(np.float32)
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    rgb = np.clip(f_dc * C0 + 0.5, 0.0, 1.0)
    return dict(pos=pos, quat=quat, scale=scale, rgb=rgb, opacity=op.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--albedo-asset", default=None,
                    help="converted <jid>.npz whose rgb rows src_idx.npy refers to")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    g = read_ply(args.ply)
    side = os.path.join(os.path.dirname(args.ply), "src_idx.npy")
    if args.albedo_asset and os.path.exists(side):
        src = np.load(side)
        alb = np.load(args.albedo_asset)["rgb"]
        if len(src) != len(g["pos"]) or src.max() >= len(alb):
            raise SystemExit(f"src_idx.npy does not match {args.ply} / {args.albedo_asset}")
        g["rgb"] = alb[src].astype(np.float32)
    elif args.albedo_asset:
        print(f"WARN no src_idx.npy beside {args.ply}; keeping fine-tuned colours")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **g)
    os.replace(tmp, args.out)
    print(f"PLY_TO_NPZ {os.path.basename(args.out)} n={len(g['pos'])}")


if __name__ == "__main__":
    main()
