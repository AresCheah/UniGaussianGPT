"""Compose furniture Gaussians into an empty-room fit -> full-scene ckpt.pth.

Inputs
  --empty-fit   root containing <house>/v0.025_sigmoid_uniform_tanh/point_cloud/iteration_*/ckpt.pth
                (fit_room.py output; its tensors pass through unchanged except at contacts)
  --layout      layout.json from dump_layout.py (instances with world matrices + roles)
  --furn-dir    per-instance npz from bake_furniture.py (<jid>__<key>.npz), or per-jid
                <jid>.npz: pos/quat/scale/rgb/opacity in the raw_model frame

Transform per instance: x' = A x + t with [A|t] = matrix_world (contains Rx(-90)*R(quat)*S;
3.5% of 3D-FRONT instances have det(A) < 0, i.e. are mirrored). Covariance:
Sigma' = A R diag(s^2) R^T A^T; the batched SVD of B = A*R*diag(s) gives the new frame U and
radii directly and handles mirroring and non-uniform scale exactly.

Contacts (fitted floor Gaussians are the source of contact artifacts):
  - floor Gaussians within --contact-retile of furniture become flat up-facing 1.5 cm discs
    coloured from the undisturbed floor around them,
  - other room Gaussians within --contact-clear are removed,
  - other room Gaussians within --contact-trim-radius get sigma <= --contact-trim.
The tokenizer keeps the most opaque Gaussian per voxel; in voxels shared by furniture and
room, furniture gets priority by raising its opacity logit just above the room's.

Output per house under --out:
  v0.025_sigmoid_uniform_tanh/point_cloud/iteration_<same>/ckpt.pth   (payload dict, float32)
  .../semantic.npz   category/obj/names per Gaussian: room part from the fit's
                     semantic_mesh.npz, furniture part from the layout
  .../compose_meta.json  per-instance Gaussian counts
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

VOXEL = 0.025
C0 = 0.28209479177387814
LUMW = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def instance_npz_name(inst):
    """Per-instance asset filename: the same jid placed twice carries two different bakes."""
    return f"{inst['jid']}__{inst['key'].replace('/', '_')}.npz"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def quat_to_mat(q):
    """[N,4] wxyz -> [N,3,3]"""
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def mat_to_quat(R):
    """[N,3,3] -> [N,4] wxyz (Shepperd, vectorised; same as mesh_to_gaussians)."""
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2.0
    q[c0, 0] = 0.25 * s; q[c0, 1] = (m21[c0] - m12[c0]) / s
    q[c0, 2] = (m02[c0] - m20[c0]) / s; q[c0, 3] = (m10[c0] - m01[c0]) / s
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2.0
    q[c1, 0] = (m21[c1] - m12[c1]) / s; q[c1, 1] = 0.25 * s
    q[c1, 2] = (m01[c1] + m10[c1]) / s; q[c1, 3] = (m02[c1] + m20[c1]) / s
    s = np.sqrt(np.maximum(1.0 - m00[c2] + m11[c2] - m22[c2], 1e-12)) * 2.0
    q[c2, 0] = (m02[c2] - m20[c2]) / s; q[c2, 1] = (m01[c2] + m10[c2]) / s
    q[c2, 2] = 0.25 * s; q[c2, 3] = (m12[c2] + m21[c2]) / s
    s = np.sqrt(np.maximum(1.0 - m00[c3] - m11[c3] + m22[c3], 1e-12)) * 2.0
    q[c3, 0] = (m10[c3] - m01[c3]) / s; q[c3, 1] = (m02[c3] + m20[c3]) / s
    q[c3, 2] = (m12[c3] + m21[c3]) / s; q[c3, 3] = 0.25 * s
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def _sh1_matrix(A):
    """Coefficient transform for the SH l=1 band under the linear map A. gsplat's
    degree-1 basis is C1*(-y, z, -x) = C1*P*d, so world-frame coefficients co-rotate as
    c' = P O P^T c, with O the polar (orthogonal; reflections fine, l=1 is linear in d)
    factor of A -- scale stretch has no SH representation."""
    Uo, _, Vo = np.linalg.svd(A)
    O = Uo @ Vo
    P = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
    return P @ O @ P.T


def transform_gaussians(g, M):
    """Apply a 4x4 world matrix (possibly mirrored / non-uniform scale) to a gaussian npz.

    Returns (pos, quat, scale, rest): rest is None when the npz carries no f_rest (the
    converted assets are DC-only); otherwise the l=1 band is co-rotated with _sh1_matrix."""
    A = M[:3, :3]
    t = M[:3, 3]
    pos = g["pos"].astype(np.float64) @ A.T + t
    R = quat_to_mat(g["quat"].astype(np.float64))
    B = np.einsum("ij,njk,nk->nik", A, R, g["scale"].astype(np.float64))
    Bt = torch.from_numpy(B)
    U, S, _ = torch.linalg.svd(Bt)                     # B = U S V^T; Sigma' = U S^2 U^T
    U, S = U.numpy(), S.numpy()
    neg = np.linalg.det(U) < 0
    U[neg, :, 2] *= -1.0                               # make proper rotations; S column sign-free
    quat = mat_to_quat(U)
    scale = np.maximum(S, 1e-6)
    rest = None
    if "f_rest" in g and np.any(g["f_rest"]):
        rest = np.asarray(g["f_rest"], dtype=np.float64).reshape(len(pos), 3, 15).copy()
        if rest[:, :, 3:].any():
            raise NotImplementedError("only degree-1 SH re-projection is implemented")
        rest[:, :, :3] = np.einsum("ij,ncj->nci", _sh1_matrix(A), rest[:, :, :3])
        rest = rest.reshape(len(pos), 45).astype(np.float32)
    return pos, quat, scale, rest


def load_empty_ckpt(root, house):
    cks = sorted(glob.glob(f"{root}/{house}/*/point_cloud/*/ckpt.pth"),
                 key=lambda p: int(p.rsplit("iteration_", 1)[1].split("/")[0]))
    if not cks:
        raise FileNotFoundError(f"no empty-fit ckpt under {root}/{house}")
    ck = cks[-1]
    d = torch.load(ck, map_location="cpu", weights_only=False)
    return ck, {k: np.asarray(v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--house", required=True)
    ap.add_argument("--empty-fit", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--furn-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sigma", type=float, default=0.05,
                    help="hard representability cap of the ckpt parameterisation (2*voxel)")
    ap.add_argument("--tokenizer-priority", choices=["none", "furniture"],
                    default="furniture",
                    help="the tokenizer keeps the max-opacity Gaussian per voxel; "
                         "'furniture' raises the strongest furniture logit in each voxel "
                         "shared with the room just above the room's best (rendering is "
                         "unchanged, the sigmoid is saturated)")
    ap.add_argument("--contact-trim", type=float, default=0.02,
                    help="cap the sigma of non-floor room Gaussians to this (m) within "
                         "--contact-trim-radius of any furniture point. 0 disables")
    ap.add_argument("--contact-trim-radius", type=float, default=0.10)
    ap.add_argument("--contact-retile", type=float, default=0.10,
                    help="replace floor Gaussians within this distance (m) of furniture "
                         "by flat tiles (zero offset, 1.5 cm up-facing discs, colour from "
                         "the undisturbed floor). 0 disables")
    ap.add_argument("--contact-clear", type=float, default=0.03,
                    help="remove non-floor room Gaussians within this distance (m) of any "
                         "furniture point. 0 disables")
    args = ap.parse_args()

    ck_path, room = load_empty_ckpt(args.empty_fit, args.house)
    n_room = len(room["anchor"])
    lay = json.load(open(args.layout))

    inst_meta = []
    fpos, fquat, fscale, frgb, fopa, fcat, fobj = [], [], [], [], [], [], []
    frest = []
    names_extra = []
    for inst in lay["instances"]:
        if inst["role"] not in ("extract", "lamp_hide"):
            continue
        # the per-instance bake wins over a per-jid asset
        npz = os.path.join(args.furn_dir, instance_npz_name(inst))
        if not os.path.isfile(npz):
            npz = os.path.join(args.furn_dir, f"{inst['jid']}.npz")
        if not os.path.isfile(npz):
            inst_meta.append({"key": inst["key"], "jid": inst["jid"], "n": 0,
                              "missing_npz": True})
            print(f"COMPOSE_WARN no converted gaussians for {inst['key']} "
                  f"({inst['category']}, jid {inst['jid']}) -- instance left empty")
            continue
        g = dict(np.load(npz))
        M = np.array(inst["matrix_world"], dtype=np.float64)
        pos, quat, scale, rest = transform_gaussians(g, M)
        obj_idx = len(names_extra)
        names_extra.append(f"furniture/{inst['category']}#{inst['key']}")
        fpos.append(pos)
        fquat.append(quat)
        fscale.append(scale)
        frgb.append(g["rgb"].astype(np.float64))
        fopa.append(g["opacity"].astype(np.float64))
        fcat.append(np.full(len(pos), inst["category_id"], dtype=np.int32))
        fobj.append(np.full(len(pos), obj_idx, dtype=np.int32))
        frest.append(rest)
        inst_meta.append({"key": inst["key"], "jid": inst["jid"], "n": int(len(pos)),
                          "category": inst["category"], "mirrored": bool(np.linalg.det(M[:3, :3]) < 0)})

    if not fpos:
        raise RuntimeError("layout contains no extract/lamp_hide instances with gaussians")
    fpos = np.concatenate(fpos)
    fquat = np.concatenate(fquat)
    fscale = np.concatenate(fscale)
    frgb = np.concatenate(frgb)
    fopa = np.concatenate(fopa)
    _blens = [len(x) for x in fobj]
    fcat = np.concatenate(fcat)
    fobj = np.concatenate(fobj)
    if any(r is not None for r in frest):
        frest = np.concatenate([r if r is not None else np.zeros((n, 45), np.float32)
                                for r, n in zip(frest, _blens)])
    else:
        frest = None

    keep_room = None
    if args.contact_trim > 0 or args.contact_clear > 0 or args.contact_retile > 0:
        from scipy.spatial import cKDTree
        rm_pos = room["anchor"].astype(np.float64) + 1.5 * VOXEL * np.tanh(
            room["offset"].astype(np.float64))
        reach = max(args.contact_trim_radius, args.contact_clear,
                    args.contact_retile, 0.20)
        dd, _ = cKDTree(fpos).query(rm_pos, k=1, workers=16,
                                    distance_upper_bound=reach)
        # the walking floor is the HIGHEST strong horizontal plane near the bottom
        # (the 1st percentile lands on SlabBottom, 10-20 cm below it)
        zs = rm_pos[:, 2]
        z0 = np.percentile(zs, 0.5)
        lowsel = zs < z0 + 0.40
        histc, hedges = np.histogram(zs[lowsel], bins=40)
        strong = np.flatnonzero(histc > 0.25 * histc.max())
        zf = hedges[strong.max()] + 0.5 * (hedges[1] - hedges[0])
        floor_band = np.abs(zs - zf) < 0.045
        if args.contact_retile > 0:
            # Fitted floor splats near furniture veil it (halo), or read as specks when
            # shrunk, or open holes when deleted: replace them in place with flat tiles
            # (no offset, up-facing discs, colour of the undisturbed floor nearby).
            ret = floor_band & (dd < args.contact_retile)
            don = floor_band & ((~np.isfinite(dd)) | (dd >= 0.15))
            if ret.any() and don.sum() >= 64:
                off = room["offset"].copy(); off[ret] = 0.0
                room["offset"] = off
                sc = room["scale"].copy()
                sc[ret, 0] = sc[ret, 1] = np.float32(_logit(0.015 / (2 * VOXEL)))
                sc[ret, 2] = np.float32(_logit(0.003 / (2 * VOXEL)))
                room["scale"] = sc
                rot = room["rotation"].copy()
                rot[ret] = np.array([1, 0, 0, 0], dtype=rot.dtype)
                room["rotation"] = rot
                op = room["opacity"].copy(); op[ret] = np.float32(_logit(0.995))
                room["opacity"] = op
                di, ji = cKDTree(rm_pos[don]).query(rm_pos[ret], k=16, workers=16)
                fdc = room["f_dc"].copy()
                fdc[ret] = np.median(room["f_dc"][np.flatnonzero(don)[ji]], axis=1)
                room["f_dc"] = fdc
                fr = room["f_rest"].copy(); fr[ret] = 0.0
                room["f_rest"] = fr
                print(f"contact retile: {int(ret.sum())} floor anchors replaced by "
                      f"flat tiles within {args.contact_retile*100:.0f}cm of furniture")
        if args.contact_clear > 0:
            gone = (~floor_band) & (dd < args.contact_clear)
            if gone.any():
                keep_room = ~gone
                for k in ("anchor", "offset", "opacity", "scale", "rotation",
                          "f_dc", "f_rest"):
                    room[k] = room[k][keep_room]
                dd = dd[keep_room]
                floor_band = floor_band[keep_room]
                print(f"contact clear: deleted {int(gone.sum())} non-floor room "
                      f"anchors within {args.contact_clear*100:.1f}cm of furniture")
        if args.contact_trim > 0:
            near = (~floor_band) & np.isfinite(dd) & (dd < args.contact_trim_radius)
            cap = _logit(np.clip(args.contact_trim / (2.0 * VOXEL), 1e-4, 1 - 1e-6))
            sc = room["scale"].copy()
            sc[near] = np.minimum(sc[near], np.float32(cap))
            room["scale"] = sc
            print(f"contact trim: {int(near.sum())} wall anchors near furniture "
                  f"capped to sigma<={args.contact_trim*100:.1f}cm")
    n_room = len(room["anchor"])

    # ---- repack furniture into the ckpt parameterisation --------------------------------
    anchor = (np.floor(fpos / VOXEL) + 0.5) * VOXEL
    off = np.clip((fpos - anchor) / (1.5 * VOXEL), -0.999999, 0.999999)
    offset = np.arctanh(off)
    n_capped = int((fscale.max(1) > args.max_sigma).sum())
    scale_raw = _logit(np.clip(fscale / (2.0 * VOXEL), 1e-4, 1.0 - 1e-6))
    scale_raw = np.clip(scale_raw, -10.0, 10.0)
    opa_raw = np.clip(_logit(fopa), -10.0, 10.0)[:, None]
    f_dc = (frgb - 0.5) / C0
    f_rest = frest if frest is not None else np.zeros((len(fpos), 45), dtype=np.float32)

    n_bump = 0
    if args.tokenizer_priority == "furniture":
        # mirror data/sparsify.py: voxel key from np.round(mean / voxel)
        rm_pos = room["anchor"].astype(np.float64) + 1.5 * VOXEL * np.tanh(
            room["offset"].astype(np.float64))
        OFF = 1 << 20
        def _vk(a):
            i = np.round(a / VOXEL).astype(np.int64)
            return ((i[:, 0] + OFF) << 42) | ((i[:, 1] + OFF) << 21) | (i[:, 2] + OFF)
        rk, fk = _vk(rm_pos), _vk(fpos)
        com = np.intersect1d(np.unique(rk), np.unique(fk))
        if len(com):
            ro = room["opacity"].reshape(-1).astype(np.float64)
            order_r = np.argsort(rk, kind="stable")
            rk2, ro2 = rk[order_r], ro[order_r]
            rmax = np.maximum.reduceat(ro2, np.searchsorted(rk2, com, "left"))
            order_f = np.argsort(fk, kind="stable")
            fk2 = fk[order_f]
            lo = np.searchsorted(fk2, com, "left")
            hi = np.searchsorted(fk2, com, "right")
            opa_flat = opa_raw.reshape(-1).copy()
            for a, b, rmx in zip(lo, hi, rmax):
                rows = order_f[a:b]
                j = rows[int(np.argmax(opa_flat[rows]))]
                opa_flat[j] = max(opa_flat[j], max(float(rmx), 10.0) + 0.25)
            opa_raw = opa_flat[:, None].astype(np.float64)
            n_bump = len(com)
            print(f"tokenizer priority: {n_bump} colliding voxels handed to furniture")

    payload = {
        "anchor": np.concatenate([room["anchor"], anchor.astype(np.float32)]),
        "offset": np.concatenate([room["offset"], offset.astype(np.float32)]),
        "opacity": np.concatenate([room["opacity"], opa_raw.astype(np.float32)]),
        "scale": np.concatenate([room["scale"], scale_raw.astype(np.float32)]),
        "rotation": np.concatenate([room["rotation"], fquat.astype(np.float32)]),
        "f_dc": np.concatenate([room["f_dc"], f_dc.astype(np.float32)]),
        "f_rest": np.concatenate([room["f_rest"], f_rest]),
    }

    rel = os.path.relpath(os.path.dirname(ck_path),
                          os.path.join(args.empty_fit, args.house))
    out_dir = os.path.join(args.out, args.house, rel)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, ".ckpt.tmp")
    torch.save({k: torch.from_numpy(v) for k, v in payload.items()}, tmp)
    os.replace(tmp, os.path.join(out_dir, "ckpt.pth"))

    # ---- semantics: room part from the empty fit, furniture part known exactly ----------
    sem_src = os.path.join(os.path.dirname(ck_path), "semantic_mesh.npz")
    if os.path.isfile(sem_src):
        sm = np.load(sem_src, allow_pickle=True)
        room_names = list(sm["names"])
        sm_cat = np.asarray(sm["category"])
        sm_obj = np.asarray(sm["obj"])
        if keep_room is not None:
            sm_cat, sm_obj = sm_cat[keep_room], sm_obj[keep_room]
        cat = np.concatenate([sm_cat, fcat])
        obj = np.concatenate([sm_obj, fobj + len(room_names)])
        names = np.array(room_names + names_extra)
        np.savez_compressed(os.path.join(out_dir, "semantic.npz"),
                            category=cat.astype(np.int32), obj=obj.astype(np.int32),
                            names=names)
    else:
        print("COMPOSE_WARN empty fit has no semantic_mesh.npz; semantics skipped")

    with open(os.path.join(out_dir, "compose_meta.json"), "w") as f:
        json.dump({"house": args.house, "n_room": n_room,
                   "n_furniture": int(len(fpos)), "sigma_capped": n_capped,
                   "priority_voxels": n_bump, "instances": inst_meta}, f, indent=1)
    print(f"COMPOSE_DONE {out_dir}/ckpt.pth room={n_room} furniture={len(fpos)} "
          f"capped={n_capped}")


if __name__ == "__main__":
    main()
