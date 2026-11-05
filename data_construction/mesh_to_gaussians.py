"""Training-free textured mesh -> 3D Gaussians (furniture conversion).

Points are sampled on each triangle in proportion to its area (2 * per_meter^2 samples per
m^2). Each Gaussian is a flat disc in the triangle plane, as in SuGaR and GaMeS: its rotation
is the triangle frame, its in-plane extents follow the local sample spacing times an overlap
factor, its aspect ratio and extent are capped, its colour is a bilinear texture lookup.
No normalisation: raw_model.obj is in metres, and compose_scene.py applies the 3D-FRONT world
matrix. Because the mesh is complete, the asset includes its back and underside.

Output per mesh: <out>.npz with
  pos [N,3] float32 (raw_model.obj frame, metres)   quat [N,4] float32 wxyz
  scale [N,3] float32 (metres, sigma)               rgb [N,3] float32 in [0,1] (texture albedo)
  opacity [N] float32 (linear, 0..1)
Optionally --ply writes a standard 3DGS ply of the same data for viewers.

Usage:
  python -m data_construction.mesh_to_gaussians --obj <jid>/raw_model.obj --out <jid>.npz
  python -m data_construction.mesh_to_gaussians --jid-list jids.txt \
      --future-dir <3D-FUTURE-model> --out-dir <assets>/
"""
import argparse
import os
import sys

import numpy as np


def load_textured_mesh(obj_path):
    """-> (verts [V,3] f64, faces [F,3] i64, uv [V,2] f64 or None, texture HxWx3 float or None)

    force='mesh' keeps per-vertex UVs across seams. 3D-FUTURE OBJs collapse to a single
    SimpleMaterial because all submaterials reference the same texture.png.
    """
    import trimesh
    mesh = trimesh.load(obj_path, force="mesh", process=True)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uv, tex = None, None
    vis = getattr(mesh, "visual", None)
    mat = getattr(vis, "material", None)
    img = None
    if mat is not None:
        img = getattr(mat, "image", None)                  # SimpleMaterial (OBJ)
        if img is None:
            img = getattr(mat, "baseColorTexture", None)   # PBRMaterial (glTF)
    if img is not None and getattr(vis, "uv", None) is not None and len(vis.uv) == len(verts):
        uv = np.asarray(vis.uv, dtype=np.float64)
        tex = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    elif getattr(vis, "vertex_colors", None) is not None and len(getattr(vis, "vertex_colors")) == len(verts):
        # vertex-colour fallback: bake into a fake per-vertex "uv-less" path
        vc = np.asarray(vis.vertex_colors, dtype=np.float32)[:, :3] / 255.0
        return verts, faces, None, vc                      # tex slot carries per-vertex rgb
    return verts, faces, uv, tex


def convert(verts, faces, uv, tex, per_meter=140.0, density_k=2.0,
            min_scale=5e-4, max_scale=0.02, max_aspect=4.0, overlap=2.0,
            opacity=0.99, seed=0):
    """Vectorised sampler. per_meter: target splat spacing = 1/per_meter metres."""
    rs = np.random.RandomState(seed)
    tri = verts[faces]                                     # [F,3,3]
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)                  # 2*area
    area = 0.5 * area2
    ok = area > 1e-12
    # splats per face: k * area * per_meter^2, at least 1 for every non-degenerate face
    pm_face = np.full(len(faces), float(per_meter))
    lam = density_k * area * pm_face * pm_face
    n_f = np.where(ok, np.maximum(np.ceil(lam), 1).astype(np.int64), 0)
    total = int(n_f.sum())
    if total == 0:
        raise RuntimeError("no gaussians produced (all faces degenerate)")

    fid = np.repeat(np.arange(len(faces)), n_f)            # [N] face of each splat
    # uniform barycentric samples
    r1 = np.sqrt(rs.rand(total))
    r2 = rs.rand(total)
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    t = tri[fid]
    pos = w0[:, None] * t[:, 0] + w1[:, None] * t[:, 1] + w2[:, None] * t[:, 2]

    # face frame: tangent = longest edge projected into the plane, normal = face normal.
    n = np.zeros_like(cross)
    n[ok] = cross[ok] / area2[ok, None]
    # pick the longest of the three edges per face as the tangent seed
    e3 = tri[:, 2] - tri[:, 1]
    E = np.stack([e1, e2, e3], axis=1)                     # [F,3,3]
    elen = np.linalg.norm(E, axis=2)
    tang = E[np.arange(len(faces)), np.argmax(elen, axis=1)]
    tang = tang - n * np.einsum("ij,ij->i", tang, n)[:, None]
    tlen = np.linalg.norm(tang, axis=1)
    bad_t = tlen < 1e-12
    if bad_t.any():                                        # sliver fallback: any perpendicular
        alt = np.cross(n[bad_t], np.array([1.0, 0.0, 0.0]))
        alt2 = np.cross(n[bad_t], np.array([0.0, 1.0, 0.0]))
        use2 = np.linalg.norm(alt, axis=1) < 1e-6
        alt[use2] = alt2[use2]
        tang[bad_t] = alt
        tlen = np.linalg.norm(tang, axis=1)
    tang /= np.maximum(tlen, 1e-12)[:, None]
    bitang = np.cross(n, tang)

    # rotation matrix columns = (tangent, bitangent, normal); quaternion from that matrix.
    R = np.stack([tang, bitang, n], axis=2)                # [F,3,3], columns are the frame
    quat = _mat_to_quat(R)                                 # [F,4] wxyz

    # scale: cover the face area with n_f discs; elongate along the triangle aspect
    # aspect capped: sliver triangles would otherwise become needle splats
    rf = np.ones(len(faces))
    rf[ok] = np.clip((elen.max(axis=1)[ok] ** 2) / (4.0 * area[ok]), 1.0, max_aspect)
    per_splat_area = np.where(ok, area / np.maximum(n_f, 1), 0.0)
    # `overlap` > 1 makes neighbouring discs overlap: exact 1-sigma tiling leaves low-alpha
    # gaps through which the interior or background shows. Tiny one-splat faces (seams,
    # rope wraps) sit in dense clusters and get half the extra overlap.
    ov = np.where(lam >= 1.0, overlap, 1.0 + 0.5 * (overlap - 1.0))
    s_iso = ov * np.sqrt(per_splat_area / np.pi)           # sigma if isotropic
    s1 = np.clip(s_iso * np.sqrt(rf), min_scale, max_scale)
    s2 = np.clip(s_iso / np.sqrt(rf), min_scale, max_scale)
    s3 = np.full(len(faces), 1e-4)
    scale = np.stack([s1, s2, s3], axis=1)

    # colour
    if tex is not None and uv is not None:
        uvw = w0[:, None] * uv[faces[fid, 0]] + w1[:, None] * uv[faces[fid, 1]] \
            + w2[:, None] * uv[faces[fid, 2]]
        rgb = _bilinear(tex, uvw)
    elif tex is not None and uv is None and tex.ndim == 2:  # per-vertex colours in tex slot
        rgb = w0[:, None] * tex[faces[fid, 0]] + w1[:, None] * tex[faces[fid, 1]] \
            + w2[:, None] * tex[faces[fid, 2]]
    else:
        rgb = np.full((total, 3), 0.5, dtype=np.float32)

    return {
        "pos": pos.astype(np.float32),
        "quat": quat[fid].astype(np.float32),
        "scale": scale[fid].astype(np.float32),
        "rgb": np.clip(rgb, 0.0, 1.0).astype(np.float32),
        "opacity": np.full(total, opacity, dtype=np.float32),
    }


def _mat_to_quat(R):
    """[F,3,3] rotation matrices (columns = frame axes) -> wxyz quaternions, vectorised.

    Shepperd's method with the numerically-stable branch per element.
    """
    F = R.shape[0]
    q = np.empty((F, 4), dtype=np.float64)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2.0
    q[c0, 0] = 0.25 * s
    q[c0, 1] = (m21[c0] - m12[c0]) / s
    q[c0, 2] = (m02[c0] - m20[c0]) / s
    q[c0, 3] = (m10[c0] - m01[c0]) / s
    s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2.0
    q[c1, 0] = (m21[c1] - m12[c1]) / s
    q[c1, 1] = 0.25 * s
    q[c1, 2] = (m01[c1] + m10[c1]) / s
    q[c1, 3] = (m02[c1] + m20[c1]) / s
    s = np.sqrt(np.maximum(1.0 - m00[c2] + m11[c2] - m22[c2], 1e-12)) * 2.0
    q[c2, 0] = (m02[c2] - m20[c2]) / s
    q[c2, 1] = (m01[c2] + m10[c2]) / s
    q[c2, 2] = 0.25 * s
    q[c2, 3] = (m12[c2] + m21[c2]) / s
    s = np.sqrt(np.maximum(1.0 - m00[c3] - m11[c3] + m22[c3], 1e-12)) * 2.0
    q[c3, 0] = (m10[c3] - m01[c3]) / s
    q[c3, 1] = (m02[c3] + m20[c3]) / s
    q[c3, 2] = (m12[c3] + m21[c3]) / s
    q[c3, 3] = 0.25 * s
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def _bilinear(tex, uv):
    """Bilinear texel lookup, OBJ convention (v up, origin bottom-left), tiling wrap."""
    h, w = tex.shape[:2]
    u = uv[:, 0] - np.floor(uv[:, 0])
    v = uv[:, 1] - np.floor(uv[:, 1])
    x = u * (w - 1)
    y = (1.0 - v) * (h - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None]
    fy = (y - y0)[:, None]
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy)
            + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)


C0 = 0.28209479177387814


def write_ply(path, g):
    """Standard 3DGS ply (SH degree 0) for viewers."""
    n = len(g["pos"])
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    f_dc = (g["rgb"] - 0.5) / C0
    op = np.log(np.clip(g["opacity"], 1e-6, 1 - 1e-6) / (1 - np.clip(g["opacity"], 1e-6, 1 - 1e-6)))
    cols = np.concatenate([g["pos"], np.zeros((n, 3), np.float32), f_dc, op[:, None],
                           np.log(np.maximum(g["scale"], 1e-9)), g["quat"]], axis=1).astype(np.float32)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {n}\n"
              + "".join(f"property float {p}\n" for p in names) + "end_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(cols.tobytes())


def convert_one(obj_path, out_path, args, ply_path=None):
    verts, faces, uv, tex = load_textured_mesh(obj_path)
    g = convert(verts, faces, uv, tex, per_meter=args.per_meter, density_k=args.density_k,
                max_scale=args.max_scale, max_aspect=args.max_aspect, overlap=args.overlap,
                opacity=args.opacity, seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **g)
    if ply_path:
        write_ply(ply_path, g)
    src = "tex" if (tex is not None and uv is not None) else ("vcol" if tex is not None else "GREY")
    print(f"MESH2GS {os.path.basename(out_path)} n={len(g['pos'])} colour={src} "
          f"verts={len(verts)} faces={len(faces)}")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj")
    ap.add_argument("--out")
    ap.add_argument("--jid-list", help="file with one jid per line; batch mode")
    ap.add_argument("--future-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--per-meter", type=float, default=140.0,
                    help="sample spacing: density_k * per_meter^2 discs per m^2")
    ap.add_argument("--density-k", type=float, default=2.0)
    ap.add_argument("--max-scale", type=float, default=0.02, help="max sigma (m)")
    ap.add_argument("--max-aspect", type=float, default=4.0,
                    help="bound on the long/short in-plane axis ratio")
    ap.add_argument("--overlap", type=float, default=2.0,
                    help="disc size relative to exact tiling of the face area")
    ap.add_argument("--opacity", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ply", action="store_true", help="also write a viewer ply next to each npz")
    args = ap.parse_args()

    if args.jid_list:
        jids = [l.strip() for l in open(args.jid_list) if l.strip()]
        fails = 0
        for jid in jids:
            obj = os.path.join(args.future_dir, jid, "raw_model.obj")
            out = os.path.join(args.out_dir, f"{jid}.npz")
            if os.path.exists(out):
                continue
            try:
                convert_one(obj, out, args, ply_path=(out[:-4] + ".ply" if args.ply else None))
            except Exception as e:  # noqa: BLE001  batch must report, not die
                fails += 1
                print(f"MESH2GS_FAIL {jid}: {e}")
        print(f"MESH2GS_BATCH done={len(jids) - fails} fail={fails}")
        sys.exit(1 if fails else 0)
    else:
        convert_one(args.obj, args.out, args, ply_path=(args.out[:-4] + ".ply" if args.ply else None))


if __name__ == "__main__":
    main()
