"""Empty-room fit on the tokenizer's Voxel-GS parameterisation.

One Gaussian per 2.5 cm voxel anchor, centre = anchor + 1.5 * voxel * tanh(offset),
scale = 2 * voxel * sigmoid(raw) (so every Gaussian stays representable by the tokenizer,
extent <= 5 cm), SH degree 1, loss = 0.8 * L1 + 0.2 * (1 - SSIM), Adam, no densification,
no scene normalisation.

Anchors are initialised from the room mesh (dump_scene_geometry.py --empty-room), one per
(voxel, face orientation), with the mesh albedo as colour, plus the observed voxels the
fixed-budget mesh sampling missed. Mesh anchors are never pruned, so walls and floors stay
closed where they are rarely seen. Anchors observed in few training views are handled
explicitly (frozen colour, frozen higher-order colour, structural colour = albedo x a smooth
per-object gain field), and colour gradients only reach the first surface along each ray.

Output: <out>/v0.025_sigmoid_uniform_tanh/point_cloud/iteration_<N>/ckpt.pth
        dict(anchor, offset, opacity, scale, rotation, f_dc, f_rest[N,45]) raw values
        (the format read by data/vfront.py), plus semantic_mesh.npz with the owning mesh
        object and 3D-FRONT category of every anchor.

Run from the repository root:
  python -m data_construction.fit_room --scene-dir <rend_empty/house> \
      --init-from-mesh <geom_empty/house.npz> --out-dir <fit_empty/house>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import gsplat

from utils.loss_utils import ssim  # the repo's SSIM

C0 = 0.28209479177387814  # SH DC basis
DEPTH_VALID_MAX = 100.0  # metric sentinel cutoff (background >= ~1e10 / 65504)


def load_scene(scene_dir: str):
    """Parse transforms.json + images + depth exactly like the repo's loader would."""
    import cv2
    import Imath
    import OpenEXR

    with open(os.path.join(scene_dir, "transforms.json")) as f:
        meta = json.load(f)
    fovx = meta["camera_angle_x"]

    images, depths, viewmats = [], [], []
    for fr in meta["frames"]:
        name = fr["file_path"]
        img = cv2.imread(os.path.join(scene_dir, name + ".png"))[:, :, ::-1]
        images.append(img.astype(np.float32) / 255.0)

        exr_path = os.path.join(scene_dir, "depth", name + ".exr")
        ef = OpenEXR.InputFile(exr_path)
        dw = ef.header()["dataWindow"]
        W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        pt = Imath.PixelType(Imath.PixelType.FLOAT)
        chan = list(ef.header()["channels"].keys())[0]
        d = np.frombuffer(ef.channel(chan, pt), dtype=np.float32).reshape(H, W)
        depths.append(d.copy())

        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1  # OpenGL/Blender -> OpenCV/COLMAP, same as repo loader
        viewmats.append(np.linalg.inv(c2w))

    H, W = images[0].shape[:2]
    fx = 0.5 * W / math.tan(0.5 * fovx)
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=np.float64)
    return (
        np.stack(images),
        np.stack(depths),
        np.stack(viewmats).astype(np.float32),
        K.astype(np.float32),
    )


def init_from_depth(images, depths, viewmats, K, voxel: float, stride: int = 2):
    """Back-project valid depth pixels, voxelize, average colors per voxel."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts, cols = [], []
    for img, dep, w2c in zip(images, depths, viewmats):
        d = dep[::stride, ::stride]
        rgb = img[::stride, ::stride]
        H, W = d.shape
        vs, us = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        us = us * stride
        vs = vs * stride
        valid = (d > 0.05) & (d < DEPTH_VALID_MAX)
        if valid.sum() == 0:
            continue
        z = d[valid]
        x = (us[valid] - cx) / fx * z
        y = (vs[valid] - cy) / fy * z
        p_cam = np.stack([x, y, z], axis=-1)
        c2w = np.linalg.inv(w2c.astype(np.float64))
        p_world = p_cam @ c2w[:3, :3].T + c2w[:3, 3]
        pts.append(p_world.astype(np.float32))
        cols.append(rgb[valid])
    pts = np.concatenate(pts)
    cols = np.concatenate(cols)

    idx = np.floor(pts / voxel).astype(np.int64)
    # collision-free packed key (coords are far below 2^20 voxels in magnitude)
    OFF = 1 << 20
    key = ((idx[:, 0] + OFF) << 42) | ((idx[:, 1] + OFF) << 21) | (idx[:, 2] + OFF)
    order = np.argsort(key)
    key_s, idx_s, col_s = key[order], idx[order], cols[order]
    first = np.ones(len(key_s), dtype=bool)
    first[1:] = key_s[1:] != key_s[:-1]
    group = np.cumsum(first) - 1
    n_vox = int(group[-1]) + 1
    col_sum = np.zeros((n_vox, 3), dtype=np.float64)
    cnt = np.zeros(n_vox, dtype=np.int64)
    np.add.at(col_sum, group, col_s)
    np.add.at(cnt, group, 1)
    anchors = (idx_s[first].astype(np.float64) + 0.5) * voxel
    mean_col = (col_sum / cnt[:, None]).clip(0.0, 1.0)
    return anchors.astype(np.float32), mean_col.astype(np.float32)


def _grid_smooth_gain(pos, obj, gain, cell, w=None, sigma=0.25):
    """Smooth luminance-gain field: per-object, observation-weighted kernel regression
    (Nadaraya-Watson with a Gaussian of width `sigma` over fine-cell centres). Structure
    below the kernel width is treated as not lighting. Weighting by observation count
    keeps never-observed anchors (still at their initial gain) from imprinting on the
    field."""
    ww = np.full(len(gain), 1e-3) if w is None else w + 1e-3
    from scipy.spatial import cKDTree as _CKDg
    out = gain.copy()
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    for o in np.unique(obj):
        sel = np.flatnonzero(obj == o)
        if len(sel) < 8:
            continue
        p, g, wv = pos[sel], gain[sel], ww[sel]
        # fine cells first (obs-weighted), then a Gaussian kernel over cell centres, so
        # shadows come out as gradients rather than cell-shaped tiles
        ijk = np.floor(p / cell).astype(np.int64)
        order = np.lexsort(ijk.T[::-1])
        sc = ijk[order]
        newgrp = np.ones(len(sc), bool)
        newgrp[1:] = (sc[1:] != sc[:-1]).any(1)
        gid = np.empty(len(sc), np.int64)
        gid[order] = np.cumsum(newgrp) - 1
        ncell = int(gid.max()) + 1
        cw = np.bincount(gid, weights=wv, minlength=ncell)
        cg = np.bincount(gid, weights=g * wv, minlength=ncell) / np.maximum(cw, 1e-9)
        cpos = np.stack([np.bincount(gid, weights=p[:, i] * wv, minlength=ncell)
                         / np.maximum(cw, 1e-9) for i in range(3)], 1)
        # cells nobody observed have garbage centres/means at w~eps; they still count,
        # but any observed cell within reach out-weighs them by ~1000x
        k = min(32, ncell)
        dd, ii = _CKDg(cpos).query(p, k=k, workers=8)
        if k == 1:
            dd, ii = dd[:, None], ii[:, None]
        kw = np.exp(-dd * dd * inv2s2) * cw[ii] + 1e-12
        out[sel] = (cg[ii] * kw).sum(1) / kw.sum(1)
    return np.clip(out, 0.15, 3.0)


def observation_counts(pos_np, depths, viewmats, K, view_ids, dev, tol, images=None):
    """How many of `view_ids` see each point, depth-tested.

    With `images`, also returns the mean observed colour. Mesh-sampled anchors
    need this: their albedo carries no lighting, and starting the fit from a
    lighting-free colour throws away information the renders already hold.
    """
    cnt = torch.zeros(len(pos_np), dtype=torch.int32, device=dev)
    csum = (torch.zeros(len(pos_np), 3, device=dev) if images is not None else None)
    hom = torch.cat([torch.tensor(pos_np, dtype=torch.float32, device=dev),
                     torch.ones(len(pos_np), 1, device=dev)], dim=1)
    fxk = float(K[0, 0])
    for vi in view_ids:
        d_t = torch.tensor(depths[vi], dtype=torch.float32, device=dev)
        Hd, Wd = d_t.shape
        cam = hom @ torch.tensor(viewmats[vi], dtype=torch.float32, device=dev).T
        z = cam[:, 2]
        u = fxk * cam[:, 0] / z.clamp(min=1e-6) + Wd / 2
        v = fxk * cam[:, 1] / z.clamp(min=1e-6) + Hd / 2
        ok = (z > 0.05) & (u >= 0) & (u < Wd) & (v >= 0) & (v < Hd)
        if not bool(ok.any()):
            continue
        idx = ok.nonzero(as_tuple=True)[0]
        vi_l, ui_l = v[idx].long(), u[idx].long()
        hit = (d_t[vi_l, ui_l] - z[idx]).abs() <= tol
        cnt[idx[hit]] += 1
        if csum is not None:
            im_t = torch.tensor(images[vi], dtype=torch.float32, device=dev)
            csum[idx[hit]] += im_t[vi_l[hit], ui_l[hit]]
    if csum is None:
        return cnt
    return cnt, csum / cnt.clamp(min=1).unsqueeze(1).float()


def mesh_voxel_anchors(g, voxel, sample_weight=None):
    """Every mesh surface voxel as an anchor, one per (voxel, face orientation).

    Sampling the mesh makes the geometry independent of camera coverage: it is
    complete by construction, uniform in density, and every anchor knows which
    object it belongs to.

    `sample_weight` (per mesh sample) decides the owner of a cell that straddles
    two objects; weighting by observation count keeps a face nobody can see (the
    back of a frame pressed into a wall) from outvoting the visible one.
    """
    mp = g["points"].astype(np.float64)
    mn = g["normals"].astype(np.float32) if "normals" in g.files else None
    OFF = 1 << 20
    idx = np.floor(mp / voxel).astype(np.int64)
    key = ((idx[:, 0] + OFF) << 42) | ((idx[:, 1] + OFF) << 21) | (idx[:, 2] + OFF)
    if mn is not None:
        ax = np.argmax(np.abs(mn), axis=1)
        key = key * 8 + (ax * 2 + (mn[np.arange(len(mn)), ax] > 0)).astype(np.int64)
    # representative = the group's majority owner (weighted), not the first sample
    obj_all = g["obj"].astype(np.int64)
    order = np.lexsort((obj_all, key))              # by key, then by owner
    key_s, obj_s = key[order], obj_all[order]
    run = np.ones(len(key_s), dtype=bool)           # runs of equal (key, owner)
    run[1:] = (key_s[1:] != key_s[:-1]) | (obj_s[1:] != obj_s[:-1])
    r_start = np.flatnonzero(run)
    if sample_weight is None:
        r_len = np.diff(np.append(r_start, len(key_s))).astype(np.float64)
    else:
        r_len = np.add.reduceat(np.asarray(sample_weight, dtype=np.float64)[order],
                                r_start)
    sel = np.lexsort((-r_len, key_s[r_start]))      # heaviest owner first within a key
    r_start, r_key = r_start[sel], key_s[r_start][sel]
    first = np.ones(len(r_key), dtype=bool)
    first[1:] = r_key[1:] != r_key[:-1]
    reps = order[r_start[first]]                    # still one per key, ascending key
    pos = ((idx[reps].astype(np.float64) + 0.5) * voxel).astype(np.float32)
    if "rgb" in g.files:
        col = (g["rgb"][reps].astype(np.float32) / 255.0)
    else:
        col = np.full((len(reps), 3), 0.5, dtype=np.float32)
    nrm = mn[reps] if mn is not None else None
    # the owning object is known exactly (the anchor came from this mesh sample)
    obj = g["obj"][reps].astype(np.int32)
    return pos, col, nrm, g["category_id"][obj].astype(np.int32), obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--voxel", type=float, default=0.025)
    ap.add_argument("--iters", type=int, default=35000)
    ap.add_argument("--prune-every", type=int, default=1000)
    ap.add_argument("--prune-opacity", type=float, default=0.005)
    ap.add_argument("--prune-until", type=int, default=17500,
                    help="opacity pruning runs only until this iteration")
    ap.add_argument("--opacity-reset-every", type=int, default=3000,
                    help="INRIA-style periodic opacity reset interval; 0 disables")
    ap.add_argument("--opacity-reset-until", type=int, default=8750,
                    help="opacity resets run only until this iteration")
    ap.add_argument("--opacity-lr-post", type=float, default=2.5e-2,
                    help="opacity lr after the last reset (default = base lr)")
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--holdout", type=int, default=68, help="views held out for PSNR")
    ap.add_argument("--max-anchors", type=int, default=5_000_000)
    ap.add_argument("--init-stride", type=int, default=2,
                    help="pixel stride of the depth back-projection that adds observed "
                         "voxels the mesh sampling missed")
    ap.add_argument("--frozen-opacity", type=float, default=0.92,
                    help="opacity of anchors that receive no gradient (see --freeze-by-grad)")
    ap.add_argument("--frozen-disc", type=float, default=0.020,
                    help="tangential sigma of a frozen anchor's surface-aligned disc")
    ap.add_argument("--frozen-thin", type=float, default=0.004,
                    help="sigma of a frozen disc along the surface normal")
    ap.add_argument("--init-from-mesh", required=True,
                    help="room geometry npz (dump_scene_geometry.py --empty-room); every "
                         "mesh surface voxel becomes an anchor")
    ap.add_argument("--noprune-min-scale", type=float, default=0.018,
                    help="minimum effective scale (m) of under-observed anchors, so lattice "
                         "neighbours always overlap. 0 disables.")
    ap.add_argument("--struct-only-scale", action=argparse.BooleanOptionalAction, default=True,
                    help="apply --noprune-min-scale only to structural surfaces "
                         "(wall/floor/ceiling/...); a global minimum inflates small objects")
    ap.add_argument("--keep-all-mesh", action=argparse.BooleanOptionalAction, default=True,
                    help="never prune an anchor that came from the room mesh")
    ap.add_argument("--noprune-opacity-floor", type=float, default=0.60,
                    help="hold under-observed anchors at or above this opacity. 0 disables.")
    ap.add_argument("--freeze-by-grad", type=int, default=2000,
                    help="run N warm-up iterations, accumulate |grad f_dc| per anchor, and "
                         "freeze the anchors that received no gradient at all (pruning is "
                         "suppressed during the warm-up)")
    ap.add_argument("--refine-seed-color", type=int, default=3000,
                    help="after training, fit one exposure scalar per frozen anchor for this "
                         "many iterations (albedo hue kept, geometry fixed)")
    ap.add_argument("--prune-underobserved", type=int, default=12,
                    help="anchors depth-tested visible in fewer than this many training views "
                         "are under-observed: never pruned, opacity and scale floored")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--color-lock-obs", type=int, default=8,
                    help="anchors visible in <= this many training views keep their mesh-"
                         "albedo hue for the whole fit (f_rest = 0, f_dc = albedo x a free "
                         "luminance scalar); geometry and opacity stay free")
    ap.add_argument("--sh-lock-obs", type=int, default=32,
                    help="anchors visible in <= this many training views keep f_rest = 0")
    ap.add_argument("--sh-clamp", type=float, default=0.3,
                    help="clamp every f_rest element to [-c, c] each step (0 disables)")
    ap.add_argument("--struct-albedo-gain", action=argparse.BooleanOptionalAction, default=True,
                    help="structural surfaces keep f_rest = 0 and colour = mesh albedo x a "
                         "smooth per-object luminance gain field, and are exempt from "
                         "opacity resets")
    ap.add_argument("--gain-grid", type=float, default=0.15)
    ap.add_argument("--gain-smooth-every", type=int, default=1000)
    ap.add_argument("--gain-sigma", type=float, default=0.25,
                    help="kernel width (m) of the gain field")
    ap.add_argument("--first-hit-color-grad", action=argparse.BooleanOptionalAction, default=True,
                    help="colour gradients only reach anchors that are the depth-tested "
                         "first surface in the sampled view (|z - depth| < 2 voxels)")
    ap.add_argument("--lum-smooth-obs", type=int, default=12,
                    help="at save time, non-structural anchors visible in <= this many "
                         "training views whose gain is an outlier of their object's gain "
                         "field are set to albedo x field")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda"
    voxel = args.voxel

    images, depths, viewmats, K = load_scene(args.scene_dir)
    n_views = len(images)
    holdout = list(range(0, n_views, max(1, n_views // max(1, args.holdout))))[: args.holdout]
    train_ids = [i for i in range(n_views) if i not in holdout]
    print(f"views: {n_views} (train {len(train_ids)}, holdout {holdout})")

    # Init strictly from training views, so holdout PSNR stays a novel-view metric.
    mesh_nrm = mesh_cat = mesh_obj = None
    if args.init_from_mesh:
        g_init = np.load(args.init_from_mesh, allow_pickle=True)
        # Depth-test every mesh sample against the training views first, so the owner
        # of a straddling voxel is decided by the surface a camera can actually see.
        # Init uses training views only -- holdout frames must not touch the model.
        s_vis = observation_counts(g_init["points"].astype(np.float64), depths,
                                   viewmats, K, train_ids, dev,
                                   2 * voxel).cpu().numpy().astype(np.float64)
        print(f"mesh samples: {100*(s_vis > 0).mean():.1f}% visible to a training view")
        anchors_np, colors_np, mesh_nrm, mesh_cat, mesh_obj = mesh_voxel_anchors(
            g_init, voxel, sample_weight=s_vis + 0.02)
        n_mesh = len(anchors_np)
        # The mesh dump has a fixed point budget, so on large flat surfaces its sample
        # spacing can exceed the voxel size; union in the observed voxels from depth.
        d_anc, d_col = init_from_depth(
            images[train_ids], depths[train_ids], viewmats[train_ids], K, voxel,
            stride=args.init_stride)
        OFF = 1 << 20
        vk = lambda a: (((np.floor(a[:, 0] / voxel).astype(np.int64) + OFF) << 42)
                        | ((np.floor(a[:, 1] / voxel).astype(np.int64) + OFF) << 21)
                        | (np.floor(a[:, 2] / voxel).astype(np.int64) + OFF))
        have = set(vk(anchors_np).tolist())
        extra = np.array([k not in have for k in vk(d_anc).tolist()])
        if extra.any():
            anchors_np = np.concatenate([anchors_np, d_anc[extra]])
            colors_np = np.concatenate([colors_np, d_col[extra]])
            mesh_nrm = np.concatenate(
                [mesh_nrm, np.zeros((int(extra.sum()), 3), np.float32)])
            mesh_cat = np.concatenate(
                [mesh_cat, np.full(int(extra.sum()), -1, np.int32)])
            mesh_obj = np.concatenate(
                [mesh_obj, np.full(int(extra.sum()), -1, np.int32)])
        print(f"initialized {n_mesh} anchors from GT mesh voxels "
              f"+ {int(extra.sum())} observed voxels the mesh sampling missed")
        if extra.any():
            # Adopt the depth-added anchors into mesh objects (nearest mesh anchor within
            # 2 voxels), so the ownership-gated colour handling applies to them too;
            # genuinely non-mesh content finds no neighbour and stays -1.
            from scipy.spatial import cKDTree as _CKD0
            dd0, ii0 = _CKD0(anchors_np[:n_mesh]).query(
                anchors_np[n_mesh:], k=1, workers=8, distance_upper_bound=2 * voxel)
            ok0 = np.isfinite(dd0)
            # luminance-consistency gate: a large lit/albedo mismatch (e.g. emissive
            # window glass next to a wall) means it is not the same surface
            _LW0 = np.array([0.299, 0.587, 0.114])
            _lum_seed = np.maximum(colors_np[n_mesh:] @ _LW0, 1e-4)
            _lum_don = np.maximum(colors_np[np.where(ok0, ii0, 0)] @ _LW0, 1e-4)
            _ratio = _lum_seed / _lum_don
            n_cand = int(ok0.sum())
            ok0 &= (_ratio > 0.30) & (_ratio < 2.2)
            src = ii0[ok0]
            tgt = np.flatnonzero(ok0) + n_mesh
            mesh_obj[tgt] = mesh_obj[src]
            mesh_cat[tgt] = mesh_cat[src]
            # structural adoptees also take the donor's mesh albedo: the albedo x gain
            # projection needs true albedo, and their own seed colour is a lit pixel
            _sn0 = [str(x).lower() for x in g_init["names"]]
            _k0 = ("wall", "floor", "ceiling", "slab", "pocket", "baseboard", "front",
                   "back", "customized", "bay", "beam", "column", "cornice")
            _is0 = np.array([any(n.startswith(k) for k in _k0) for n in _sn0])
            s_ad = (mesh_obj[tgt] >= 0) & _is0[np.clip(mesh_obj[tgt], 0,
                                                       len(_is0) - 1)]
            # all adoptees take the donor's mesh albedo, so the gain field sees one
            # consistent albedo (observed colours still overwrite the init below)
            colors_np[tgt] = colors_np[src]
            print(f"adopted {int(ok0.sum())}/{len(dd0)} obs-seeded anchors into mesh "
                  f"objects ({int(s_ad.sum())} structural, albedo replaced; "
                  f"{n_cand - int(ok0.sum())} in reach but luminance-rejected)")
    if len(anchors_np) > args.max_anchors:
        sel = np.random.choice(len(anchors_np), args.max_anchors, replace=False)
        anchors_np, colors_np = anchors_np[sel], colors_np[sel]
        if mesh_nrm is not None:
            mesh_nrm, mesh_cat = mesh_nrm[sel], mesh_cat[sel]
            mesh_obj = mesh_obj[sel]
    N = len(anchors_np)

    protect = None
    if args.init_from_mesh:
        # Anchors no training view can see get no photometric gradient; they are kept
        # opaque, albedo-coloured and immune to pruning and resets.
        cnt, obs_col = observation_counts(anchors_np, depths, viewmats, K, train_ids,
                                          dev, 2 * voxel, images=images)
        protect = (cnt < max(1, args.prune_underobserved)).cpu().numpy()
        seen_any = (cnt > 0).cpu().numpy()
        albedo_np = colors_np.copy()             # pre-overwrite: pure mesh albedo
        colorlock_np = ((cnt <= args.color_lock_obs).cpu().numpy()
                        if args.color_lock_obs > 0 else None)
        shlock_np = ((cnt <= args.sh_lock_obs).cpu().numpy()
                     if args.sh_lock_obs > 0 else None)
        # keep the albedo only where nothing ever saw the surface
        colors_np = np.where(seen_any[:, None], obs_col.cpu().numpy(), colors_np
                             ).astype(np.float32)
        print(f"mesh init colours: {100*seen_any.mean():.1f}% from observed pixels, "
              f"{100*(~seen_any).mean():.1f}% from mesh albedo")
        print(f"mesh init: {int(protect.sum())}/{len(protect)} anchors "
              f"({100*protect.mean():.1f}%) unobserved -> frozen mesh geometry")

    anchor = torch.tensor(anchors_np, device=dev)  # fixed, not optimized
    offset = torch.zeros(N, 3, device=dev, requires_grad=True)
    # init effective scale ~1 cm (official median), not voxel/2: avoids inflation toward the cap
    scale_raw = torch.full((N, 3), math.log(0.2 / 0.8), device=dev, requires_grad=True)  # logit(0.2): eff = 1cm
    opacity_raw = torch.full((N, 1), math.log(0.1 / 0.9), device=dev, requires_grad=True)  # logit(0.1)
    quat = torch.zeros(N, 4, device=dev)
    quat[:, 0] = 1.0
    quat_from_normal = None       # kept so --freeze-by-grad can re-apply it mid-run
    if protect is not None:
        with torch.no_grad():
            # surface-aligned opaque discs for the frozen block, as the seeds used
            if args.freeze_by_grad <= 0:
                opacity_raw[protect] = math.log(args.frozen_opacity
                                                / (1 - args.frozen_opacity))
            has_n = np.linalg.norm(mesh_nrm, axis=1) > 0.5 if mesh_nrm is not None else None
            if mesh_nrm is not None and has_n.any():
                nrm_t = F.normalize(
                    torch.tensor(np.where(has_n[:, None], mesh_nrm,
                                          np.array([0, 0, 1.0], np.float32)), device=dev), dim=-1)
                up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(N, 3)
                alt = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(N, 3)
                ref = torch.where((nrm_t[:, 2:3].abs() > 0.9), alt, up)
                t1 = F.normalize(torch.cross(nrm_t, ref, dim=-1), dim=-1)
                t2 = F.normalize(torch.cross(nrm_t, t1, dim=-1), dim=-1)
                R = torch.stack([t1, t2, nrm_t], dim=-1)
                w4 = torch.sqrt((1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]).clamp(min=1e-8)) / 2
                q = torch.stack([w4, (R[:, 2, 1] - R[:, 1, 2]) / (4 * w4),
                                 (R[:, 0, 2] - R[:, 2, 0]) / (4 * w4),
                                 (R[:, 1, 0] - R[:, 0, 1]) / (4 * w4)], dim=-1)
                quat_from_normal = F.normalize(q, dim=-1)
                if args.freeze_by_grad <= 0:
                    pm = torch.tensor(protect & has_n, device=dev)
                    quat[pm] = quat_from_normal[pm]
                    sc = torch.tensor([args.frozen_disc, args.frozen_disc,
                                       args.frozen_thin], device=dev) / (2 * voxel)
                    scale_raw[pm] = torch.log(sc / (1 - sc))
    quat.requires_grad_(True)
    f_dc = torch.tensor((colors_np - 0.5) / C0, device=dev).requires_grad_(True)
    f_rest = torch.zeros(N, 3, 3, device=dev, requires_grad=True)  # SH1: 3 basis x 3 ch

    # Scaffold-GS values (city-super/Scaffold-GS arguments/__init__.py): opacity 0.02,
    # scaling 0.007, rotation 0.002, feature 0.0075, offset 0.01 -> 1e-4 exp decay.
    params = [
        {"params": [offset], "lr": 1e-2, "name": "offset"},
        {"params": [scale_raw], "lr": 7e-3, "name": "scale"},
        {"params": [opacity_raw], "lr": 2.5e-2, "name": "opacity"},  # INRIA 2024 value
        {"params": [quat], "lr": 2e-3, "name": "quat"},
        {"params": [f_dc], "lr": 7.5e-3, "name": "f_dc"},
        {"params": [f_rest], "lr": 3.75e-4, "name": "f_rest"},
    ]
    opt = torch.optim.Adam(params, eps=1e-15)
    OFFSET_LR_INIT, OFFSET_LR_FINAL = 1e-2, 1e-4

    imgs_t = torch.tensor(images, device=dev)
    viewmats_t = torch.tensor(viewmats, device=dev)
    K_t = torch.tensor(K, device=dev)[None]
    H, W = images.shape[1:3]
    bg = torch.zeros(1, 3, device=dev)

    def render(view_idx: int):
        means = anchor + 1.5 * voxel * torch.tanh(offset)
        scales = 2 * voxel * torch.sigmoid(scale_raw)
        opac = torch.sigmoid(opacity_raw).squeeze(-1)
        quats = F.normalize(quat, dim=-1)
        sh = torch.cat([f_dc.unsqueeze(1), f_rest], dim=1)  # [N,4,3] degree-1 SH
        img, alpha, _ = gsplat.rasterization(
            means, quats, scales, opac, sh,
            viewmats_t[view_idx : view_idx + 1], K_t, W, H,
            sh_degree=1, backgrounds=bg,
        )
        return img[0].clamp(0, 1)

    n_mesh_anchors = n_mesh if args.init_from_mesh else 0
    struct_t = None
    if args.struct_only_scale and args.init_from_mesh and mesh_obj is not None:
        _sn = [str(x).lower() for x in g_init["names"]]
        _keys = ("wall", "floor", "ceiling", "slab", "pocket", "baseboard", "front",
                 "back", "customized", "bay", "beam", "column", "cornice")
        _is = np.array([any(n.startswith(k) for k in _keys) for n in _sn])
        struct_t = torch.tensor(
            np.where(mesh_obj >= 0, _is[np.clip(mesh_obj, 0, len(_is) - 1)], False),
            device=dev)
        print(f"struct-only scale floor: {100*float(struct_t.float().mean()):.1f}% "
              f"of anchors are structural")
    protect_t = None if protect is None else torch.tensor(protect, device=dev)
    # Survival and supervision are separate decisions: survival (no pruning) follows the
    # depth-tested observation count, the gradient freeze follows --freeze-by-grad.
    noprune_t = None if protect is None else torch.tensor(protect, device=dev)
    # colour lock (see --color-lock-obs): indexed through orig_idx so pruning needs no
    # extra bookkeeping
    colorlock_all_t = albedo_all_t = lum_w_t = shlock_all_t = None
    if args.init_from_mesh and args.color_lock_obs > 0 and colorlock_np is not None:
        colorlock_all_t = torch.tensor(colorlock_np, device=dev)
        albedo_all_t = torch.tensor(albedo_np, device=dev)
        lum_w_t = torch.tensor([0.299, 0.587, 0.114], device=dev)
        print(f"colour lock: {int(colorlock_np.sum())}/{len(colorlock_np)} anchors "
              f"({100*colorlock_np.mean():.1f}%) with obs<= {args.color_lock_obs} kept on "
              "the albedo ray (hue locked, luminance free)")
    if args.init_from_mesh and args.sh_lock_obs > 0 and shlock_np is not None:
        shlock_all_t = torch.tensor(shlock_np, device=dev)
        print(f"SH lock: {int(shlock_np.sum())}/{len(shlock_np)} anchors "
              f"({100*shlock_np.mean():.1f}%) with obs<= {args.sh_lock_obs} keep f_rest=0")
    # full structural-ownership mask in ORIGINAL index space (indexed via orig_idx, so
    # pruning needs no bookkeeping); struct_obj_is is per-object for the lum-smooth skip
    struct_all_t = struct_obj_is = None
    if args.init_from_mesh and mesh_obj is not None:
        _sn2 = [str(x).lower() for x in g_init["names"]]
        _keys2 = ("wall", "floor", "ceiling", "slab", "pocket", "baseboard", "front",
                  "back", "customized", "bay", "beam", "column", "cornice")
        struct_obj_is = np.array([any(n.startswith(k) for k in _keys2) for n in _sn2])
        _sa = np.where(mesh_obj >= 0,
                       struct_obj_is[np.clip(mesh_obj, 0, len(struct_obj_is) - 1)], False)
        struct_all_t = torch.tensor(_sa, device=dev)
        if args.struct_albedo_gain:
            print(f"struct albedo-gain: {100*_sa.mean():.1f}% of anchors on "
                  "albedo x smooth-gain, f_rest=0, exempt from opacity reset")
    if albedo_all_t is None and args.init_from_mesh and args.struct_albedo_gain:
        albedo_all_t = torch.tensor(albedo_np, device=dev)
        lum_w_t = torch.tensor([0.299, 0.587, 0.114], device=dev)
    orig_idx = torch.arange(N, device=dev)   # survivors -> rows of colors_np / mesh_cat

    def prune():
        nonlocal anchor, offset, scale_raw, opacity_raw, quat, f_dc, f_rest, opt, params
        nonlocal protect_t, noprune_t, struct_t, orig_idx
        with torch.no_grad():
            alive = torch.sigmoid(opacity_raw).squeeze(-1) >= args.prune_opacity
            if noprune_t is not None:
                alive = alive | noprune_t     # thinly-observed mesh geometry is never pruned
            if args.keep_all_mesh and n_mesh_anchors:
                # a mesh anchor samples the true surface; pruning it can only open a hole
                alive = alive | (orig_idx < n_mesh_anchors)
            keep = alive.nonzero(as_tuple=True)[0]
        if len(keep) == len(anchor):
            return 0
        removed = len(anchor) - len(keep)
        anchor = anchor[keep]
        new_tensors = {}
        for group in opt.param_groups:
            p = group["params"][0]
            state = opt.state.pop(p, None)
            new_p = p.detach()[keep].requires_grad_(True)
            if state is not None and "exp_avg" in state:
                state["exp_avg"] = state["exp_avg"][keep]
                state["exp_avg_sq"] = state["exp_avg_sq"][keep]
                opt.state[new_p] = state
            group["params"] = [new_p]
            new_tensors[group["name"]] = new_p
        offset = new_tensors["offset"]
        scale_raw = new_tensors["scale"]
        opacity_raw = new_tensors["opacity"]
        quat = new_tensors["quat"]
        f_dc = new_tensors["f_dc"]
        f_rest = new_tensors["f_rest"]
        if protect_t is not None:
            protect_t = protect_t[keep]
        if noprune_t is not None:
            noprune_t = noprune_t[keep]
        if struct_t is not None:
            struct_t = struct_t[keep]
        orig_idx = orig_idx[keep]
        return removed

    t0 = time.time()
    # "No camera supervises this anchor" is measured directly: run unfrozen for a warm-up,
    # sum |grad f_dc| per anchor, and freeze only what is still exactly zero.
    grad_acc = (torch.zeros(N, device=dev) if args.freeze_by_grad > 0 else None)
    if args.freeze_by_grad > 0:
        protect_t = None                      # nothing frozen during the warm-up
        print(f"freeze-by-grad: {args.freeze_by_grad} unfrozen warm-up iterations, "
              f"pruning suppressed; depth-test said {100*protect.mean():.1f}% unobserved")

    for it in range(1, args.iters + 1):
        # Scaffold-GS style exponential decay for the offset group (0.01 -> 1e-4).
        decay = (OFFSET_LR_FINAL / OFFSET_LR_INIT) ** (it / args.iters)
        for group in opt.param_groups:
            if group["name"] == "offset":
                group["lr"] = OFFSET_LR_INIT * decay
            elif group["name"] == "opacity" and it > args.opacity_reset_until:
                group["lr"] = args.opacity_lr_post

        vid = train_ids[np.random.randint(len(train_ids))]
        pred = render(vid)
        gt = imgs_t[vid]
        l1 = (pred - gt).abs().mean()
        pred_b = pred.permute(2, 0, 1)[None]
        gt_b = gt.permute(2, 0, 1)[None]
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim(pred_b, gt_b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if protect_t is not None:
            # frozen mesh block: no gradient reaches it, so a stray gradient from a
            # partially-visible neighbour can never drag it off the true surface
            for group in opt.param_groups:
                p = group["params"][0]
                if p.grad is not None:
                    p.grad[protect_t] = 0
        if grad_acc is not None and it <= args.freeze_by_grad:
            if f_dc.grad is not None:
                grad_acc += f_dc.grad.abs().sum(-1)
        if args.first_hit_color_grad and f_dc.grad is not None:
            # colour gradients only from views whose GT depth confirms this anchor is
            # the visible surface (after grad_acc so freeze-by-grad semantics unchanged)
            with torch.no_grad():
                Pl = anchor + 1.5 * voxel * torch.tanh(offset.detach())
                w2c_ = viewmats_t[vid]
                camp = Pl @ w2c_[:3, :3].T + w2c_[:3, 3]
                zc = camp[:, 2]
                fx_, fy_ = K_t[0, 0, 0], K_t[0, 1, 1]
                cx_, cy_ = K_t[0, 0, 2], K_t[0, 1, 2]
                uu = (camp[:, 0] * fx_ / zc + cx_).round().long()
                vv = (camp[:, 1] * fy_ / zc + cy_).round().long()
                okp = (zc > 1e-3) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
                dep_ = torch.as_tensor(depths[vid], device=dev)
                idxp = vv.clamp(0, H - 1) * W + uu.clamp(0, W - 1)
                zb = dep_.reshape(-1)[idxp]
                nf = ~(okp & (zb < 1e8) & ((zc - zb).abs() < 2 * voxel))
                f_dc.grad[nf] = 0
                if f_rest.grad is not None:
                    f_rest.grad[nf] = 0
        opt.step()
        with torch.no_grad():
            # keep DC colors inside the displayable gamut (|f_dc| <= (1-0.5)/C0)
            f_dc.clamp_(-1.7726, 1.7726)
            if colorlock_all_t is not None:
                lk = colorlock_all_t[orig_idx]
                if lk.any():
                    alb = albedo_all_t[orig_idx][lk]
                    rgb = f_dc[lk] * C0 + 0.5
                    lum_c = (rgb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                    lum_a = (alb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                    ratio = (lum_c / lum_a).clamp(0.15, 3.0)
                    f_dc[lk] = (alb * ratio - 0.5) / C0
                    f_rest[lk] = 0.0
            if shlock_all_t is not None:
                sl = shlock_all_t[orig_idx]
                if sl.any():
                    f_rest[sl] = 0.0
            if args.sh_clamp > 0:
                f_rest.clamp_(-args.sh_clamp, args.sh_clamp)
            if args.struct_albedo_gain and struct_all_t is not None:
                smx = struct_all_t[orig_idx]
                if smx.any():
                    alb = albedo_all_t[orig_idx][smx]
                    rgb = f_dc[smx] * C0 + 0.5
                    r = ((rgb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                         / (alb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                         ).clamp(0.15, 3.0)
                    f_dc[smx] = (alb * r - 0.5) / C0
                    f_rest[smx] = 0.0
                if it % args.gain_smooth_every == 0:
                    si = smx.nonzero(as_tuple=True)[0]
                    if len(si) > 1000:
                        oi_np = orig_idx[si].cpu().numpy()
                        alb_s = albedo_np[oi_np].astype(np.float64)
                        obj_s = mesh_obj[oi_np]
                        pos_s = (anchor[si] + 1.5 * voxel
                                 * torch.tanh(offset.detach()[si])).cpu().numpy()
                        rgb_s = (f_dc[si].detach().cpu().numpy().astype(np.float64)
                                 * C0 + 0.5)
                        LW_ = np.array([0.299, 0.587, 0.114])
                        g_s = np.clip(np.maximum(rgb_s @ LW_, 1e-4)
                                      / np.maximum(alb_s @ LW_, 1e-4), 0.15, 3.0)
                        w_s = np.minimum(cnt.cpu().numpy()[oi_np], 20
                                         ).astype(np.float64)
                        g_sm = _grid_smooth_gain(pos_s, obj_s, g_s, args.gain_grid,
                                                 w_s, sigma=args.gain_sigma)
                        new_s = np.clip(alb_s * g_sm[:, None], 0, 1)
                        f_dc[si] = torch.tensor((new_s - 0.5) / C0, dtype=f_dc.dtype,
                                                device=dev)
            # Not pruning thinly-observed anchors is not enough to keep a surface solid:
            # floor their opacity and let the colour keep training.
            if noprune_t is not None and args.noprune_opacity_floor > 0:
                fl = math.log(args.noprune_opacity_floor
                              / (1 - args.noprune_opacity_floor))
                opacity_raw[noprune_t] = opacity_raw[noprune_t].clamp(min=fl)
            # Anchors sit on a voxel lattice, so a Gaussian must be wide enough that its
            # neighbours overlap or the surface leaks from new angles. Applied to
            # structural surfaces only: inflating thin structure blurs it.
            if noprune_t is not None and args.noprune_min_scale > 0:
                lo = args.noprune_min_scale / (2 * voxel)
                lo = math.log(lo / (1 - lo))
                tgt = noprune_t if struct_t is None else (noprune_t & struct_t)
                scale_raw[tgt] = scale_raw[tgt].clamp(min=lo)

        if grad_acc is not None and it == args.freeze_by_grad:
            with torch.no_grad():
                supervised = (grad_acc > 0).cpu().numpy()
                old_protect = protect
                protect = ~supervised
                msg = ""
                if old_protect is not None and len(old_protect) == len(protect):
                    agree = float((protect == old_protect).mean())
                    rescued = int((old_protect & supervised).sum())
                    msg = (f"; depth test said {100*old_protect.mean():.1f}%, the two "
                           f"agree on {100*agree:.1f}%, {rescued} anchors "
                           f"({100*rescued/max(len(protect),1):.1f}%) were frozen by the "
                           f"depth test but DO receive gradient")
                print(f"freeze-by-grad: {100*protect.mean():.1f}% of anchors got NO "
                      f"gradient in {args.freeze_by_grad} iters{msg}")
                protect_t = torch.tensor(protect, device=dev)   # gradient freeze only
                # give the newly identified block the frozen treatment the depth-test
                # path applied at init: opaque, surface-aligned discs, albedo colour
                opacity_raw[protect_t] = math.log(args.frozen_opacity
                                                  / (1 - args.frozen_opacity))
                oi_np = orig_idx.cpu().numpy()
                if mesh_nrm is not None and quat_from_normal is not None:
                    hn = np.linalg.norm(mesh_nrm, axis=1) > 0.5
                    hn_live = torch.tensor(hn[oi_np], device=dev) & protect_t
                    if bool(hn_live.any()):
                        sc_t = torch.tensor([args.frozen_disc, args.frozen_disc,
                                             args.frozen_thin], device=dev) / (2 * voxel)
                        scale_raw[hn_live] = torch.log(sc_t / (1 - sc_t))
                        quat[hn_live] = quat_from_normal[
                            torch.tensor(oi_np, device=dev)][hn_live]
                # an anchor that never got a gradient still carries its init colour, so
                # only the ones the warm-up moved need resetting to albedo
                f_dc[protect_t] = torch.tensor(
                    (colors_np[oi_np][protect] - 0.5) / C0,
                    dtype=torch.float32, device=dev)

        if it % args.prune_every == 0 and it <= args.prune_until \
                and it > (args.freeze_by_grad if grad_acc is not None else 0):
            removed = prune()
            if removed:
                print(f"[{it}] pruned {removed} -> {len(anchor)}")

        # INRIA/Scaffold-GS-style opacity reset: periodically push all opacities down to
        # 0.01 so only Gaussians repeatedly supported by the images re-inflate.
        if (
            args.opacity_reset_every > 0
            and it <= args.opacity_reset_until
            and it % args.opacity_reset_every == 0
        ):
            with torch.no_grad():
                reset_logit = math.log(0.01 / 0.99)
                keep_mask = noprune_t
                if args.struct_albedo_gain and struct_all_t is not None:
                    # structural surfaces sit out the reset entirely: the reset window is
                    # when occluded wall/floor anchors "see through" semi-transparent
                    # furniture and absorb its colours
                    smx = struct_all_t[orig_idx]
                    keep_mask = smx if keep_mask is None else (keep_mask | smx)
                if keep_mask is None:
                    opacity_raw.clamp_(max=reset_logit)
                else:
                    keep_op = opacity_raw[keep_mask].clone()
                    opacity_raw.clamp_(max=reset_logit)
                    opacity_raw[keep_mask] = keep_op
                state = opt.state.get(opacity_raw)
                if state is not None and "exp_avg" in state:
                    state["exp_avg"].zero_()
                    state["exp_avg_sq"].zero_()
            print(f"[{it}] opacity reset")
        if it % args.log_every == 0 or it == args.iters:
            with torch.no_grad():
                psnrs = []
                for hv in holdout:
                    p = render(hv)
                    mse = ((p - imgs_t[hv]) ** 2).mean().item()
                    psnrs.append(-10 * math.log10(max(mse, 1e-10)))
            print(
                f"[{it}/{args.iters}] loss={loss.item():.4f} holdout_psnr={np.mean(psnrs):.2f} "
                f"N={len(anchor)} elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    # ---- save in GaussianGPT's exact format (raw / pre-activation values) ----
    out_dir = os.path.join(
        args.out_dir, "v0.025_sigmoid_uniform_tanh", "point_cloud", f"iteration_{args.iters}"
    )
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        # re-apply the colour/SH locks once before saving
        if colorlock_all_t is not None:
            lk = colorlock_all_t[orig_idx]
            if lk.any():
                alb = albedo_all_t[orig_idx][lk]
                rgb = f_dc[lk] * C0 + 0.5
                lum_c = (rgb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                lum_a = (alb * lum_w_t).sum(-1, keepdim=True).clamp(min=1e-4)
                ratio = (lum_c / lum_a).clamp(0.15, 3.0)
                f_dc[lk] = (alb * ratio - 0.5) / C0
                f_rest[lk] = 0.0
        if shlock_all_t is not None:
            sl = shlock_all_t[orig_idx]
            if sl.any():
                f_rest[sl] = 0.0
        if args.sh_clamp > 0:
            f_rest.clamp_(-args.sh_clamp, args.sh_clamp)
        if args.struct_albedo_gain and struct_all_t is not None:
            smx = struct_all_t[orig_idx]
            si = smx.nonzero(as_tuple=True)[0]
            if len(si) > 1000:
                oi_np = orig_idx[si].cpu().numpy()
                alb_s = albedo_np[oi_np].astype(np.float64)
                obj_s = mesh_obj[oi_np]
                pos_s = (anchor[si]
                         + 1.5 * voxel * torch.tanh(offset.detach()[si])).cpu().numpy()
                rgb_s = f_dc[si].detach().cpu().numpy().astype(np.float64) * C0 + 0.5
                LW_ = np.array([0.299, 0.587, 0.114])
                g_s = np.clip(np.maximum(rgb_s @ LW_, 1e-4)
                              / np.maximum(alb_s @ LW_, 1e-4), 0.15, 3.0)
                w_s = np.minimum(cnt.cpu().numpy()[oi_np], 20).astype(np.float64)
                g_sm = _grid_smooth_gain(pos_s, obj_s, g_s, args.gain_grid, w_s,
                                          sigma=args.gain_sigma)
                new_s = np.clip(alb_s * g_sm[:, None], 0, 1)
                f_dc[si] = torch.tensor((new_s - 0.5) / C0, dtype=f_dc.dtype, device=dev)
                f_rest[si] = 0.0
                print(f"struct gain final smooth: {len(si)} anchors")
        if (args.lum_smooth_obs > 0 and args.init_from_mesh and mesh_obj is not None
                and cnt is not None):
            oi_np = orig_idx.cpu().numpy()
            obs_live = cnt.cpu().numpy()[oi_np]
            obj_live = mesh_obj[oi_np]
            alb_live = albedo_np[oi_np]
            pos_live = (anchor + 1.5 * voxel * torch.tanh(offset.detach())).cpu().numpy()
            cur = f_dc.detach().cpu().numpy().astype(np.float64) * C0 + 0.5
            LUMW_ = np.array([0.299, 0.587, 0.114])
            low = (obs_live <= args.lum_smooth_obs) & (obj_live >= 0)
            # same estimator as the structural gain field (per-object kernel regression
            # in lit/albedo ratio space)
            if args.struct_albedo_gain and struct_obj_is is not None:
                _isf = np.zeros(len(obj_live), bool)
                _vo = obj_live >= 0
                _isf[_vo] = ~struct_obj_is[np.clip(obj_live[_vo], 0,
                                                   len(struct_obj_is) - 1)]
            else:
                _isf = obj_live >= 0
            sel = np.flatnonzero(_isf)
            n_fix = 0
            if len(sel):
                lum_a = np.maximum(alb_live[sel] @ LUMW_, 1e-4)
                lum_c = np.maximum(cur[sel] @ LUMW_, 1e-4)
                gsel = np.clip(lum_c / lum_a, 0.15, 3.0)
                wsel = np.minimum(obs_live[sel], 20).astype(np.float64)
                sm = _grid_smooth_gain(pos_live[sel], obj_live[sel], gsel,
                                       args.gain_grid, wsel, sigma=args.gain_sigma)
                # repaint outliers only: an anchor whose gain agrees with the field keeps
                # its learned colour; obs <= 2 is always repainted
                dev_r = gsel / np.maximum(sm, 1e-6)
                rep = low[sel] & (((dev_r > 1.6) | (dev_r < 0.6))
                                  | (obs_live[sel] <= 2))
                rows = sel[rep]
                new_c = cur.copy()
                new_c[rows] = np.clip(alb_live[rows] * sm[rep][:, None], 0, 1)
                n_fix = len(rows)
                f_dc.copy_(torch.tensor((new_c - 0.5) / C0, dtype=f_dc.dtype,
                                        device=dev))
            print(f"luminance smooth: {n_fix} outlier anchors (obs<="
                  f"{args.lum_smooth_obs}) clamped to albedo x kernel gain field")
        f_rest_full = torch.zeros(len(anchor), 3, 15, device=dev)  # [ch, basis] channel-major
        # optimized f_rest is [N, basis, ch] (gsplat layout) -> transpose into storage layout
        f_rest_full[:, :, :3] = f_rest.transpose(1, 2)
        payload = {
            "anchor": anchor.cpu().numpy().astype(np.float32),
            "offset": offset.detach().cpu().numpy().astype(np.float32),
            "opacity": opacity_raw.detach().cpu().numpy().astype(np.float32),
            "scale": scale_raw.detach().cpu().numpy().astype(np.float32),
            "rotation": F.normalize(quat.detach(), dim=-1).cpu().numpy().astype(np.float32),
            "f_dc": f_dc.detach().clamp(-5, 5).cpu().numpy().astype(np.float32),
            "f_rest": f_rest_full.reshape(len(anchor), 45).clamp(-5, 5).cpu().numpy().astype(np.float32),
        }

    if protect_t is not None:
        # The frozen block carries raw albedo; the fitted anchors carry albedo x the
        # scene's lighting. Match the two exposures with the ratio the fit produced.
        oi = orig_idx.cpu().numpy()
        pm = protect_t.cpu().numpy()
        # anchors the gain fields already repainted are excluded here
        if args.struct_albedo_gain and struct_all_t is not None:
            pm &= ~struct_all_t.cpu().numpy()[oi]
        if (args.lum_smooth_obs > 0 and mesh_obj is not None and cnt is not None
                and args.struct_albedo_gain):
            _obs_oi = cnt.cpu().numpy()[oi]
            pm &= ~((mesh_obj[oi] >= 0) & (_obs_oi <= args.lum_smooth_obs))
        alb = colors_np[oi]
        cats = mesh_cat[oi] if mesh_cat is not None else np.zeros(len(pm), np.int32)
        lumw = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        lum_fit = (np.asarray(payload["f_dc"]) * C0 + 0.5) @ lumw
        lum_alb = alb @ lumw
        g_all = float(np.clip((np.median(lum_fit[~pm]) + 1e-4)
                              / (np.median(lum_alb[~pm]) + 1e-4), 0.25, 2.5))
        gains = np.full(len(pm), g_all, dtype=np.float32)
        for c in np.unique(cats[pm]):
            don = (~pm) & (cats == c)
            if int(don.sum()) >= 32:
                gains[pm & (cats == c)] = np.clip(
                    (np.median(lum_fit[don]) + 1e-4) / (np.median(lum_alb[don]) + 1e-4),
                    0.25, 2.5)
        # per category is one number per house; refine it from nearby solved anchors
        don_idx = np.flatnonzero(~pm)
        if len(don_idx) >= 64 and pm.any():
            from scipy.spatial import cKDTree as _KDT
            gm = (np.asarray(payload["anchor"], dtype=np.float64)
                  + 1.5 * voxel * np.tanh(np.asarray(payload["offset"], dtype=np.float64)))
            ratio = np.clip((lum_fit[don_idx] + 1e-4) / (lum_alb[don_idx] + 1e-4), 0.25, 2.5)
            kq = min(48, len(don_idx))
            dd, ii = _KDT(gm[don_idx]).query(gm[pm], k=kq, workers=16)
            dd, ii = np.atleast_2d(dd.T).T, np.atleast_2d(ii.T).T
            # restrict donors to roughly parallel faces (comparable irradiance)
            nr = mesh_nrm[oi] if mesh_nrm is not None else None
            if nr is not None and np.linalg.norm(nr, axis=1).max() > 0.5:
                nn = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
                same = np.abs(np.einsum("ij,ikj->ik", nn[pm], nn[don_idx][ii])) > 0.7
            else:
                same = np.ones(ii.shape, dtype=bool)
            r_k = ratio[ii]
            with np.errstate(invalid="ignore"):
                loc = np.nanmedian(np.where(same, r_k, np.nan), axis=1)
            loc = np.where(np.isfinite(loc), loc, np.median(r_k, axis=1))
            # a donor 2 m away says nothing about this alcove's lighting
            near = dd[:, 0] < 0.6
            g_local = gains[pm].copy()
            g_local[near] = loc[near]
            gains[pm] = g_local
            print(f"frozen block exposure: {100*near.mean():.1f}% relit from neighbours "
                  f"within 60cm (median gain x{np.median(loc[near]) if near.any() else 0:.2f}), "
                  f"rest per-category")
        newc = np.clip(alb * gains[:, None], 0, 1)
        fdc = np.asarray(payload["f_dc"]).copy()
        fdc[pm] = (newc[pm] - 0.5) / C0
        payload["f_dc"] = fdc.astype(np.float32)
        print(f"frozen block exposure: global x{g_all:.2f}, "
              f"{len(np.unique(cats[pm]))} categories matched")

        if args.refine_seed_color > 0:
            # one exposure scalar per frozen anchor: the albedo hue is trusted, only the
            # lighting is unknown; anchors no view sees keep the estimate above
            t_ref = time.time()
            with torch.no_grad():
                g_means = (torch.tensor(payload["anchor"], device=dev)
                           + 1.5 * voxel * torch.tanh(torch.tensor(payload["offset"], device=dev)))
                g_scales = 2 * voxel * torch.sigmoid(torch.tensor(payload["scale"], device=dev))
                g_opac = torch.sigmoid(torch.tensor(payload["opacity"], device=dev)).squeeze(-1)
                g_quats = F.normalize(torch.tensor(payload["rotation"], device=dev), dim=-1)
                g_rest = torch.tensor(payload["f_rest"], device=dev
                                      ).reshape(-1, 3, 15)[:, :, :3].transpose(1, 2)
                base_dc = torch.tensor(payload["f_dc"], device=dev)
                pm_t = torch.tensor(pm, device=dev)
                col0 = (base_dc[pm_t] * C0 + 0.5).clamp(1e-3, 1)
            r_exp = torch.zeros(int(pm.sum()), 1, device=dev, requires_grad=True)
            opt_r = torch.optim.Adam([r_exp], lr=2e-2, eps=1e-15)
            for _ in range(args.refine_seed_color):
                vid = train_ids[np.random.randint(len(train_ids))]
                dc = base_dc.clone()
                dc[pm_t] = ((col0 * torch.exp(r_exp.clamp(-1.2, 1.2))).clamp(0, 1) - 0.5) / C0
                img, _, _ = gsplat.rasterization(
                    g_means, g_quats, g_scales, g_opac,
                    torch.cat([dc.unsqueeze(1), g_rest], dim=1),
                    viewmats_t[vid:vid + 1], K_t, W, H, sh_degree=1, backgrounds=bg)
                pred, gt = img[0].clamp(0, 1), imgs_t[vid]
                loss = (0.8 * (pred - gt).abs().mean()
                        + 0.2 * (1.0 - ssim(pred.permute(2, 0, 1)[None],
                                            gt.permute(2, 0, 1)[None]))
                        + 1e-3 * r_exp.pow(2).mean())
                opt_r.zero_grad(set_to_none=True)
                loss.backward()
                opt_r.step()
            with torch.no_grad():
                e = r_exp.clamp(-1.2, 1.2)
                fdc = np.asarray(payload["f_dc"]).copy()
                fdc[pm] = (((col0 * torch.exp(e)).clamp(0, 1) - 0.5) / C0).cpu().numpy()
                payload["f_dc"] = fdc.astype(np.float32)
            ex = e.detach().cpu().numpy().reshape(-1)
            print(f"frozen block relight: {args.refine_seed_color} iters in "
                  f"{time.time()-t_ref:.0f}s, {100*(np.abs(ex) > 0.02).mean():.1f}% relit "
                  f"(median x{float(np.exp(np.median(ex))):.2f})")

    # metrics first, the checkpoint last and atomically (its existence means "fitted")
    metrics = {
        "num_gaussians": int(len(anchor)),
        "final_holdout_psnr": float(np.mean(psnrs)),
        "iters": args.iters,
        "seconds": round(time.time() - t0, 1),
        "n_views": int(n_views),
        "holdout_ids": [int(h) for h in holdout],
        "argv": sys.argv,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    tmp_path = os.path.join(out_dir, f".ckpt.tmp.{os.getpid()}")
    if mesh_cat is not None:
        # exact per-anchor semantics: each anchor was generated from a mesh sample
        oi = orig_idx.cpu().numpy()
        cat_live, obj_live = mesh_cat[oi].copy(), mesh_obj[oi].copy()
        miss = cat_live < 0
        if miss.any():
            # anchors added from depth that found no owner take the nearest mesh surface
            from scipy.spatial import cKDTree as _KD
            pos_all = (np.asarray(payload["anchor"], dtype=np.float64)
                       + 1.5 * voxel * np.tanh(np.asarray(payload["offset"], dtype=np.float64)))
            _, ii = _KD(g_init["points"].astype(np.float64)).query(pos_all[miss], k=1,
                                                                   workers=8)
            o = g_init["obj"][ii].astype(np.int32)
            obj_live[miss] = o
            cat_live[miss] = g_init["category_id"][o].astype(np.int32)
            print(f"semantic sidecar: {int(miss.sum())} union anchors labelled by "
                  "nearest mesh surface")
        n_saved = len(np.asarray(payload["anchor"]))
        if len(cat_live) != n_saved:
            print(f"WARNING: semantic sidecar {len(cat_live)} != {n_saved} anchors, "
                  "not written")
        else:
            np.savez_compressed(os.path.join(out_dir, "semantic_mesh.npz"),
                                category=cat_live, obj=obj_live,
                                names=g_init["names"])
            known = int((cat_live >= 0).sum())
            print(f"semantic sidecar: {known}/{n_saved} anchors labelled from mesh "
                  f"({100*known/max(n_saved,1):.2f}%)")

    torch.save(payload, tmp_path)
    os.replace(tmp_path, os.path.join(out_dir, "ckpt.pth"))
    print(f"FIT_DONE {out_dir} N={len(anchor)} psnr={np.mean(psnrs):.2f}")


if __name__ == "__main__":
    main()
