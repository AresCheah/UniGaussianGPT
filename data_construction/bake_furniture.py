"""Transfer the furnished renders' lighting onto converted furniture Gaussians, per instance.

Every Gaussian of a placed instance is projected into the furnished renders and accepted
where its depth agrees with the rendered depth (adaptive tolerance) inside a 1-px-eroded
mask of that instance; accepted pixel colours are averaged. Gaussians no camera observes
take their albedo times a smooth per-instance gain field estimated from the observed ones,
so undersides read as shading. Unseen discs stacked under a seen surface of the same
instance (a buried duplicate layer, e.g. a blanket under a runner) are dropped.

Output: per-instance npz (raw_model frame, same schema as the input assets with lit rgb),
<jid>__<key>.npz -- the same jid at two placements carries two different bakes.

Run from the repository root:
  python -m data_construction.bake_furniture --house <id> --rend <rend_full/house> \
      --layout <layout/house.json> --furn-dir <assets> --out <baked/house>
"""
import argparse
import json
import os

import numpy as np
import torch

from data_construction.compose_scene import instance_npz_name, quat_to_mat


def load_scene_tolerant(scene_dir):
    """Read a render package, skipping frames with a missing or corrupt png or depth."""
    import json as _json
    import math as _math
    import cv2
    import Imath
    import OpenEXR
    with open(os.path.join(scene_dir, "transforms.json")) as f:
        meta = _json.load(f)
    images, depths, viewmats, names, skipped = [], [], [], [], 0
    for fr in meta["frames"]:
        name = fr["file_path"]
        img = cv2.imread(os.path.join(scene_dir, name + ".png"))
        exr_path = os.path.join(scene_dir, "depth", name + ".exr")
        if img is None or not os.path.isfile(exr_path):
            skipped += 1
            continue
        try:
            ef = OpenEXR.InputFile(exr_path)
            dw = ef.header()["dataWindow"]
            W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            chan = list(ef.header()["channels"].keys())[0]
            d = np.frombuffer(ef.channel(chan, pt), dtype=np.float32).reshape(H, W)
        except Exception:
            skipped += 1
            continue
        images.append(img[:, :, ::-1].astype(np.float32) / 255.0)
        depths.append(d.copy())
        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1
        viewmats.append(np.linalg.inv(c2w))
        names.append(name)
    if skipped:
        print(f"BAKE_WARN skipped {skipped} incomplete frames in {scene_dir}")
    if len(images) < 50:
        raise RuntimeError(f"only {len(images)} usable frames in {scene_dir}")
    H, W = images[0].shape[:2]
    fx = 0.5 * W / _math.tan(0.5 * meta["camera_angle_x"])
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=np.float64)
    return (np.stack(images), np.stack(depths),
            np.stack(viewmats).astype(np.float32), K.astype(np.float32), names)

LUMW = np.array([0.299, 0.587, 0.114])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--house", required=True)
    ap.add_argument("--rend", required=True, help="furnished scene dir (images+depth)")
    ap.add_argument("--layout", required=True)
    ap.add_argument("--furn-dir", required=True,
                    help="per-jid asset npz (geometry + albedo rgb)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view-stride", type=int, default=1)
    ap.add_argument("--min-seen", type=int, default=3)
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    images, depths, viewmats, K, frame_names = load_scene_tolerant(args.rend)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = images.shape[1:3]
    frames = frame_names          # aligned with images/depths (skipped frames removed)

    lay = json.load(open(args.layout))
    insts = [i for i in lay["instances"] if i["role"] in ("extract", "lamp_hide")]
    # per-pixel instance gate: the depth test alone cannot separate touching surfaces
    attr = json.load(open(os.path.join(args.rend, "instance_attribute_map.json")))
    idx2inst = np.full(max(e["idx"] for e in attr) + 1, -1, np.int32)
    name2j = {}
    for j, inst in enumerate(insts):
        for nm in inst["object_names"]:
            name2j[nm] = j
    for e in attr:
        j = name2j.get(e["name"], -1)
        if j >= 0:
            idx2inst[e["idx"]] = j
    idx2inst_t = torch.tensor(idx2inst, device=dev)

    gs, spans, world, owner, kept_insts = [], [], [], [], []
    n = 0
    for j, inst in enumerate(insts):
        npz_p = os.path.join(args.furn_dir, f"{inst['jid']}.npz")
        if not os.path.isfile(npz_p):
            print(f"BAKE_SKIP {inst['key']} missing {inst['jid']}.npz")
            continue
        kept_insts.append(inst)
        g = dict(np.load(npz_p))
        M = np.array(inst["matrix_world"], dtype=np.float64)
        world.append(g["pos"].astype(np.float64) @ M[:3, :3].T + M[:3, 3])
        gs.append(g)
        spans.append((n, n + len(world[-1])))
        owner.append(np.full(len(world[-1]), j, np.int32))
        n += len(world[-1])
    pts = torch.tensor(np.concatenate(world), dtype=torch.float32, device=dev)
    own_t = torch.tensor(np.concatenate(owner), device=dev)

    acc = torch.zeros(n, 3, device=dev)
    cnt = torch.zeros(n, device=dev)
    for v in range(0, len(images), args.view_stride):
        wm = torch.tensor(viewmats[v], device=dev)
        pc = pts @ wm[:3, :3].T + wm[:3, 3]
        z = pc[:, 2]
        u = (pc[:, 0] / z * fx + cx).round().long()
        vv = (pc[:, 1] / z * fy + cy).round().long()
        ok = (z > 0.05) & (u >= 0) & (u < W) & (vv >= 0) & (vv < H)
        idx = ok.nonzero(as_tuple=True)[0]
        if not len(idx):
            continue
        dmap = torch.tensor(depths[v], device=dev)
        zb = dmap[vv[idx], u[idx]]
        imap = torch.tensor(
            np.load(os.path.join(args.rend, "instance",
                                 os.path.basename(frames[v]) + ".npy")).astype(np.int64),
            device=dev).clamp(0, len(idx2inst_t) - 1)
        # 1-px-eroded instance gate: the id map is not antialiased but the RGB is, so
        # require the 4-neighbourhood to agree before trusting a pixel
        vi, ui = vv[idx], u[idx]
        gate = idx2inst_t[imap[vi, ui]] == own_t[idx]
        for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            gate &= (idx2inst_t[imap[(vi + dv).clamp(0, H - 1),
                                     (ui + du).clamp(0, W - 1)]] == own_t[idx])
        # adaptive: depth within one pixel of a slanted surface spans more at range
        hit = idx[(zb < 1e8) & ((z[idx] - zb).abs() < 0.03 + 0.006 * z[idx]) & gate]
        if not len(hit):
            continue
        img = torch.tensor(images[v], device=dev)
        acc[hit] += img[vv[hit], u[hit]]
        cnt[hit] += 1

    acc, cnt = acc.cpu().numpy(), cnt.cpu().numpy()
    os.makedirs(args.out, exist_ok=True)
    from scipy.spatial import cKDTree
    tot_seen = 0
    for inst, g, (a, b) in zip(kept_insts, gs, spans):
        alb = g["rgb"].astype(np.float64)
        lit = np.zeros_like(alb)
        acc_loc = acc[a:b]
        cnt_loc = cnt[a:b]
        seen = cnt_loc >= args.min_seen
        # Drop stacked hidden layers: an unseen disc with a seen same-instance disc
        # within 1.2 cm mostly along that disc's normal is a buried duplicate surface
        # that would z-fight through the visible one. Lateral neighbours are kept.
        if seen.any() and (~seen).any():
            from scipy.spatial import cKDTree as _KD
            iu = np.flatnonzero(~seen)
            isn = np.flatnonzero(seen)
            d2s, j2s = _KD(g["pos"][isn]).query(g["pos"][iu], k=1, workers=8)
            nrm = quat_to_mat(g["quat"][isn[j2s]].astype(np.float64))[:, :, 2]
            disp = g["pos"][iu] - g["pos"][isn[j2s]]
            dl = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
            along = np.abs((disp * nrm).sum(1)) / dl
            buried = (d2s < 0.012) & (along > 0.6)
            if buried.any():
                keep = np.ones(b - a, bool)
                keep[iu[buried]] = False
                for k in ("pos", "quat", "scale", "opacity"):
                    g[k] = g[k][keep]
                alb = alb[keep]
                lit = lit[keep]
                seen = seen[keep]
                acc_loc = acc_loc[keep]
                cnt_loc = cnt_loc[keep]
                n_buried = int(buried.sum())
            else:
                n_buried = 0
        else:
            n_buried = 0
        lit[seen] = acc_loc[seen] / cnt_loc[seen, None]
        if seen.any() and (~seen).any():
            # unseen faces take albedo x a smooth per-instance gain field (2 cm cells,
            # Gaussian kernel over cell centres), which reads as shading when an edit
            # turns a never-seen side around
            lum_a = np.maximum(alb @ LUMW, 1e-4)
            gain = np.clip((lit[seen] @ LUMW) / lum_a[seen], 0.05, 4.0)
            p_seen = g["pos"][seen]
            cell = 0.02
            ijk = np.floor(p_seen / cell).astype(np.int64)
            order = np.lexsort(ijk.T[::-1])
            sc_ = ijk[order]
            new_ = np.ones(len(sc_), bool)
            new_[1:] = (sc_[1:] != sc_[:-1]).any(1)
            gid = np.empty(len(sc_), np.int64)
            gid[order] = np.cumsum(new_) - 1
            ncell = int(gid.max()) + 1
            cw = np.bincount(gid, minlength=ncell).astype(np.float64)
            cg = np.bincount(gid, weights=gain, minlength=ncell) / cw
            cpos = np.stack([np.bincount(gid, weights=p_seen[:, i], minlength=ncell)
                             / cw for i in range(3)], 1)
            k = min(24, ncell)
            dd_, ii_ = cKDTree(cpos).query(g["pos"][~seen], k=k, workers=8)
            if k == 1:
                dd_, ii_ = dd_[:, None], ii_[:, None]
            kw = np.exp(-(dd_ ** 2) / (2 * 0.08 ** 2)) * cw[ii_] + 1e-12
            gfield = (cg[ii_] * kw).sum(1) / kw.sum(1)
            lit[~seen] = np.clip(alb[~seen] * gfield[:, None], 0, 1)
        elif not seen.any():
            lit = np.clip(alb * 0.75, 0, 1)
        tot_seen += int(seen.sum())
        if n_buried:
            print(f"  {inst['category']}#{inst['key'][-8:]}: dropped {n_buried} buried-layer discs")
        out = {k: g[k] for k in ("pos", "quat", "scale", "opacity")}
        out["rgb"] = lit.astype(np.float32)
        np.savez_compressed(os.path.join(args.out, instance_npz_name(inst)), **out)
    print(f"BAKE_DONE {args.house} {len(kept_insts)}/{len(insts)} instances, "
          f"{100 * tot_seen / max(n, 1):.1f}% gaussians directly seen")


if __name__ == "__main__":
    main()
