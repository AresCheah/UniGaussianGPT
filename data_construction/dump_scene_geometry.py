import blenderproc as bproc  # noqa: E402  MUST be the first statement (BlenderProc requirement)

# Dump a 3D-FRONT house as world-space surface samples: position, normal, texture albedo and
# the owning object of every sample. With --empty-room the furniture removed by the layout is
# skipped, so the samples describe exactly the empty room that fit_room.py fits.
#
# The house is loaded through BlenderProc's front_3d loader rather than by re-implementing the
# transforms (3D-FRONT stores architecture with Y and Z swapped and furniture poses that need a
# -90 deg X rotation into Blender's frame), so the samples cannot disagree with the renders.
# Points are sampled per triangle in proportion to area.

import argparse
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--front-json", required=True)
parser.add_argument("--future-dir", required=True)
parser.add_argument("--texture-dir", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--points", type=int, default=1_500_000,
                    help="total surface samples; spread over objects by area")
parser.add_argument("--empty-room", default=None,
                    help="layout.json from dump_layout.py: skip 'extract' and 'lamp_hide' "
                         "instances so the dump matches the empty-room render (the room fit "
                         "must not re-create removed furniture or camera-hidden lamps)")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)

bproc.init()

def fill_front3d_textures(src, texdir):
    """3D-FRONT materials reference textures by jid with an empty URL; BlenderProc needs the URL."""
    import json as _json, os as _os, tempfile as _tf
    J = _json.load(open(src))
    for mm in J.get("material", []):
        if not mm.get("texture") and mm.get("jid") and _os.path.exists(_os.path.join(texdir, mm["jid"], "texture.png")):
            mm["texture"] = f"https://3dfront.local/{mm['jid']}/texture.png"
    out = _tf.NamedTemporaryFile("w", suffix=".json", prefix="front3d_tex_", delete=False); _json.dump(J, out); out.close(); return out.name

objs = bproc.loader.load_front3d(
    json_path=fill_front3d_textures(args.front_json, args.texture_dir),
    future_model_path=args.future_dir,
    front_3D_texture_path=args.texture_dir,
    label_mapping=bproc.utility.LabelIdMapping.from_csv(
        bproc.utility.resolve_resource(os.path.join("front_3D", "3D_front_mapping.csv"))),
)

import bmesh  # noqa: E402  (only available inside Blender)
import bpy  # noqa: E402

# matrix_world is computed lazily: without a depsgraph update every 3D-FUTURE object reads back
# with an identity transform (architecture meshes are baked in world coordinates).
bpy.context.view_layer.update()

# --- material albedo sources, so every surface sample carries its texture colour ---
_imgcache = {}


def _image_pixels(img):
    """RGB pixel array, or None when the image cannot supply one.

    A texture can be referenced but carry no data (unloaded, zero-size, or a
    single-channel map). Slicing [..., :3] then yields a (h, w, 0) array whose
    per-face samples concatenate into a shape mismatch thousands of faces later,
    with an error naming neither the object nor the image. Reject it up front and
    let the caller fall back to the material's base colour.
    """
    key = img.name
    if key not in _imgcache:
        w, h = img.size
        if w <= 0 or h <= 0 or img.channels < 3 or not img.has_data:
            _imgcache[key] = None
        else:
            buf = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(buf)
            px = buf.reshape(h, w, img.channels)[..., :3]
            _imgcache[key] = px.copy() if px.shape[2] == 3 else None
    return _imgcache[key]


def _find_teximage(node, depth=0):
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node.image
    if depth >= 3:
        return None
    for inp in node.inputs:
        for lk in inp.links:
            img = _find_teximage(lk.from_node, depth + 1)
            if img is not None:
                return img
    return None


def _color_source(mat):
    """-> ("img", HxWx3 float array) or ("const", rgb)."""
    gray = ("const", np.array([0.6, 0.6, 0.6], dtype=np.float32))
    if mat is None or not mat.use_nodes:
        return gray
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return gray
    inp = bsdf.inputs["Base Color"]
    if inp.is_linked:
        img = _find_teximage(inp.links[0].from_node)
        if img is not None:
            try:
                px = _image_pixels(img)
                if px is not None:
                    return ("img", px)
            except Exception:
                pass
    return ("const", np.array(inp.default_value[:3], dtype=np.float32))


_skip_names = set()
if args.empty_room:
    import json  # noqa: E402

    with open(args.empty_room) as _f:
        for _inst in json.load(_f)["instances"]:
            if _inst["role"] in ("extract", "lamp_hide"):
                _skip_names.update(_inst["object_names"])
    print(f"empty room: skipping {len(_skip_names)} furniture/lamp objects")

tris, owner, meta, uvs, fsrc, sources = [], [], [], [], [], []
for oi, o in enumerate(objs):
    if not isinstance(o, bproc.types.MeshObject):
        continue
    be = o.blender_obj
    if be.type != "MESH":
        continue
    if be.name in _skip_names:
        continue
    bm = bmesh.new()
    bm.from_mesh(be.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    M = np.array(be.matrix_world)
    v = np.array([list(x.co) for x in bm.verts], dtype=np.float64)
    if len(v) == 0:
        bm.free(); continue
    v = (np.c_[v, np.ones(len(v))] @ M.T)[:, :3]      # to world space
    f = np.array([[l.vert.index for l in fc.loops] for fc in bm.faces], dtype=np.int64)
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is not None:
        u = np.array([[list(l[uv_layer].uv) for l in fc.loops] for fc in bm.faces],
                     dtype=np.float32)
    else:
        u = np.zeros((len(f), 3, 2), dtype=np.float32)
    slot_src = [len(sources) + i for i in range(max(len(be.material_slots), 1))]
    for slot in (be.material_slots if len(be.material_slots) else [None]):
        sources.append(_color_source(slot.material if slot else None))
    mi = np.array([fc.material_index for fc in bm.faces], dtype=np.int64)
    mi = np.clip(mi, 0, len(slot_src) - 1)
    bm.free()
    if len(f) == 0:
        continue
    tris.append(v[f])
    uvs.append(u)
    fsrc.append(np.array(slot_src, dtype=np.int32)[mi])
    owner.append(np.full(len(f), len(meta), dtype=np.int32))
    try:
        cid = int(o.get_cp("category_id"))
    except Exception:
        cid = -1
    meta.append({"idx": len(meta), "name": be.name, "category_id": cid})

T = np.concatenate(tris, 0)                    # [F,3,3]
O = np.concatenate(owner, 0)                   # [F]
U = np.concatenate(uvs, 0)                     # [F,3,2]
S = np.concatenate(fsrc, 0)                    # [F] index into sources
# A few 3D-FRONT scenes carry faces with non-finite vertices; their NaN area would poison the
# sampling weights, so drop them up front.
finite = np.isfinite(T).all(axis=(1, 2))
if not finite.all():
    print(f"dropping {int((~finite).sum())} of {len(T)} faces with non-finite vertices")
    T, O, U, S = T[finite], O[finite], U[finite], S[finite]
area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
area = np.nan_to_num(area, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
# Half the budget by area, half split evenly between objects: pure area weighting hands almost
# everything to walls, floor and ceiling and leaves small objects thinly sampled.
n_obj = int(O.max()) + 1
w_area = area / max(area.sum(), 1e-12)
w_even = np.zeros_like(area)
for o in range(n_obj):
    m = O == o
    if m.any() and area[m].sum() > 0:
        w_even[m] = area[m] / area[m].sum() / n_obj
w = 0.5 * w_area + 0.5 * w_even
w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).clip(min=0.0)
if w.sum() <= 0:                               # every face degenerate: sample uniformly
    w = np.ones_like(area)
n = np.random.RandomState(0).multinomial(args.points, w / w.sum())
keep = n > 0
T, O, n, U, S = T[keep], O[keep], n[keep], U[keep], S[keep]

rs = np.random.RandomState(1)
# face normals, exported per point so a consumer can orient surface-aligned discs
fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
pts, pid, nrm, cols = [], [], [], []
for t, o, k, nv, u, s in zip(T, O, n, fn, U, S):
    r1 = np.sqrt(rs.rand(k, 1)); r2 = rs.rand(k, 1)
    pts.append((1 - r1) * t[0] + r1 * (1 - r2) * t[1] + r1 * r2 * t[2])
    pid.append(np.full(k, o, dtype=np.int32))
    nrm.append(np.tile(nv, (k, 1)))
    kind, data = sources[s]
    if kind == "img":
        uv = (1 - r1) * u[0] + r1 * (1 - r2) * u[1] + r1 * r2 * u[2]
        uv = uv - np.floor(uv)                    # tiling wrap
        h, w = data.shape[:2]
        px = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
        py = np.clip((uv[:, 1] * h).astype(np.int64), 0, h - 1)
        cols.append(data[py, px])
    else:
        cols.append(np.tile(data, (k, 1)))
pts = np.concatenate(pts, 0).astype(np.float32)
pid = np.concatenate(pid, 0)
nrm = np.concatenate(nrm, 0).astype(np.float32)
cols = (np.clip(np.concatenate(cols, 0), 0, 1) * 255).astype(np.uint8)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
np.savez_compressed(args.out, points=pts, obj=pid, normals=nrm, rgb=cols,
                    names=np.array([m["name"] for m in meta]),
                    category_id=np.array([m["category_id"] for m in meta], dtype=np.int32))
print(f"GEOMETRY_DUMP {args.out} objects={len(meta)} points={len(pts)}")
