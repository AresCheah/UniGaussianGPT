"""PUP input for one lit asset: orbit renders of the isolated asset + its starting ply.

Writes, in the layout PUP's NeRF-synthetic reader and prune_finetune.py expect:
  <out>/data/transforms_{train,test}.json   camera_angle_x + frames (OpenGL c2w)
  <out>/data/{train,test}/r_<i>.png         gsplat renders on a white background
  <out>/model/point_cloud/iteration_30000/point_cloud.ply   the asset, SH degree 0

Cameras sit on a Fibonacci sphere around the asset (the asset is complete, so its underside
is observed too), at a distance that frames its bounding sphere.

  python -m data_construction.pup.make_pup_scene --asset <lit>/<jid>.npz --out <scene>/<jid>
"""
import argparse
import json
import math
import os

import numpy as np
import torch

C0 = 0.28209479177387814


def fibonacci_dirs(n, offset=0.0):
    i = np.arange(n) + 0.5 + offset
    z = 1.0 - 2.0 * i / (n + 2 * offset)
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([r * np.cos(phi), z, r * np.sin(phi)], 1)      # y-up (raw_model frame)


def look_at_c2w(eye, target):
    """OpenGL/Blender c2w (camera looks along -z, y up)."""
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(fwd @ up)) > 0.99:
        up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, up, -fwd, eye
    return c2w


def write_ply(path, g):
    from plyfile import PlyData, PlyElement
    n = len(g["pos"])
    op = np.clip(g["opacity"].reshape(-1), 1e-6, 1 - 1e-6)
    cols = {
        "x": g["pos"][:, 0], "y": g["pos"][:, 1], "z": g["pos"][:, 2],
        "nx": np.zeros(n), "ny": np.zeros(n), "nz": np.zeros(n),
        "f_dc_0": (g["rgb"][:, 0] - 0.5) / C0, "f_dc_1": (g["rgb"][:, 1] - 0.5) / C0,
        "f_dc_2": (g["rgb"][:, 2] - 0.5) / C0,
        "opacity": np.log(op / (1 - op)),
        "scale_0": np.log(np.maximum(g["scale"][:, 0], 1e-9)),
        "scale_1": np.log(np.maximum(g["scale"][:, 1], 1e-9)),
        "scale_2": np.log(np.maximum(g["scale"][:, 2], 1e-9)),
        "rot_0": g["quat"][:, 0], "rot_1": g["quat"][:, 1],
        "rot_2": g["quat"][:, 2], "rot_3": g["quat"][:, 3],
    }
    el = np.empty(n, dtype=[(k, "f4") for k in cols])
    for k, v in cols.items():
        el[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, help="lit asset npz (make_lit_asset.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-views", type=int, default=88)
    ap.add_argument("--test-views", type=int, default=12)
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--fov-deg", type=float, default=50.0)
    args = ap.parse_args()

    import cv2
    import gsplat

    g = {k: v for k, v in np.load(args.asset).items()}
    dev = "cuda"
    means = torch.tensor(g["pos"], device=dev)
    quats = torch.nn.functional.normalize(torch.tensor(g["quat"], device=dev), dim=-1)
    scales = torch.tensor(g["scale"], device=dev)
    opac = torch.tensor(g["opacity"].reshape(-1), device=dev)
    colors = torch.tensor(g["rgb"], device=dev)

    lo, hi = g["pos"].min(0).astype(np.float64), g["pos"].max(0).astype(np.float64)
    centre, radius = (lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
    fov = math.radians(args.fov_deg)
    dist = radius / math.sin(fov / 2) * 1.1
    fx = 0.5 * args.res / math.tan(fov / 2)
    K = torch.tensor([[fx, 0, args.res / 2], [0, fx, args.res / 2], [0, 0, 1]],
                     dtype=torch.float32, device=dev)[None]
    white = torch.ones(1, 3, device=dev)

    data = os.path.join(args.out, "data")
    for split, n, off in (("train", args.train_views, 0.0), ("test", args.test_views, 0.37)):
        os.makedirs(os.path.join(data, split), exist_ok=True)
        frames = []
        for i, d in enumerate(fibonacci_dirs(n, off)):
            c2w = look_at_c2w(centre + dist * d, centre)
            cv = c2w.copy()
            cv[:3, 1:3] *= -1                      # OpenGL -> OpenCV for the rasteriser
            vm = torch.tensor(np.linalg.inv(cv), dtype=torch.float32, device=dev)[None]
            with torch.no_grad():
                img, _, _ = gsplat.rasterization(means, quats, scales, opac, colors, vm, K,
                                                 args.res, args.res, backgrounds=white)
            rgb = (img[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            cv2.imwrite(os.path.join(data, split, f"r_{i}.png"), rgb[:, :, ::-1])
            frames.append({"file_path": f"./{split}/r_{i}", "transform_matrix": c2w.tolist()})
        with open(os.path.join(data, f"transforms_{split}.json"), "w") as f:
            json.dump({"camera_angle_x": fov, "frames": frames}, f, indent=1)

    write_ply(os.path.join(args.out, "model", "point_cloud", "iteration_30000",
                           "point_cloud.ply"), g)
    print(f"PUP_SCENE {args.out} gaussians={len(g['pos'])} "
          f"views={args.train_views}+{args.test_views}")


if __name__ == "__main__":
    main()
