import blenderproc as bproc  # noqa: E402  MUST be the first statement (BlenderProc requirement)

# Dump the per-instance furniture layout of a 3D-FRONT house: jid + world matrix + role.
#
# This file is the contract between the construction steps: the empty-room render and the
# empty-room geometry dump remove exactly the instances marked here, and the composer places
# the converted furniture Gaussians with exactly the matrices recorded here. The matrices come
# from Blender's own matrix_world after load_front3d, not from re-implementing the transform
# chain -- Blender cannot disagree with the renderer. A closed-form cross-check against the
# formula  M = Rx(-90) @ Q(rot) @ diag(scale), t = pos.xzy  runs anyway and reports drift.
#
# Roles:
#   extract   -- furniture (footprint >= 0.15 m^2 or height >= 0.6 m): removed from the empty
#                room, converted mesh->GS, composed back
#   lamp_hide -- emissive lamps ("lamp" in the loader name): kept in the empty-room scene as
#                camera-invisible light sources, geometry converted mesh->GS like extract
#   keep      -- small items and build elements (railings etc.): stay part of the room fit
#
# Run:  blenderproc run dump_layout.py -- --front-json ... --future-dir ... --texture-dir ...
#           --out layout.json

import argparse
import json
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--front-json", required=True)
parser.add_argument("--future-dir", required=True)
parser.add_argument("--texture-dir", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--footprint-min", type=float, default=0.15,
                    help="XY footprint (m^2) above which furniture is extracted")
parser.add_argument("--height-min", type=float, default=0.6,
                    help="world height (m) above which furniture is extracted even if slim")
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)

bproc.init()
objs = bproc.loader.load_front3d(
    json_path=args.front_json,
    future_model_path=args.future_dir,
    front_3D_texture_path=args.texture_dir,
    label_mapping=bproc.utility.LabelIdMapping.from_csv(
        bproc.utility.resolve_resource(os.path.join("front_3D", "3D_front_mapping.csv"))),
)

import bpy  # noqa: E402
from math import radians  # noqa: E402

import mathutils  # noqa: E402

# matrix_world is evaluated lazily; without this every furniture object reads back at the
# origin.
bpy.context.view_layer.update()

with open(args.front_json, "r", encoding="utf-8") as f:
    house = json.load(f)
uid2furn = {e["uid"]: e for e in house.get("furniture", [])}

# Never extract these even when large: they are architecture that happens to live in the
# furniture list, and moving them can never make sense.
NEVER_EXTRACT = ("railing", "build element", "partition", "stair")


def classify(name_lc, dx, dy, dz, is_lamp):
    if any(k in name_lc for k in NEVER_EXTRACT):
        return "keep"
    if is_lamp:
        return "lamp_hide"
    if dx * dy >= args.footprint_min or dz >= args.height_min:
        return "extract"
    return "keep"


# group placed furniture objects into instances: one OBJ can load as several Blender
# objects that all carry the same uid and the same world matrix
instances = {}
for o in objs:
    if not isinstance(o, bproc.types.MeshObject):
        continue
    be = o.blender_obj
    try:
        if o.get_cp("3D_future_type") != "Object":
            continue
        uid = o.get_cp("uid")
    except Exception:
        continue
    M = np.array(be.matrix_world, dtype=np.float64)
    key = (uid, tuple(np.round(M, 6).ravel()))
    inst = instances.setdefault(key, {
        "uid": uid, "matrix": M, "object_names": [], "bbs": [],
        "category_id": -1, "room_id": -1,
    })
    inst["object_names"].append(be.name)
    bb = np.asarray(o.get_bound_box(), dtype=np.float64)
    bb = bb[np.isfinite(bb).all(axis=1)]
    if len(bb):
        inst["bbs"].append(bb)
    try:
        inst["category_id"] = int(o.get_cp("category_id"))
    except Exception:
        pass
    try:
        inst["room_id"] = int(o.get_cp("room_id"))
    except Exception:
        pass

out_instances = []
counts = {"extract": 0, "lamp_hide": 0, "keep": 0}
for i, ((uid, _), inst) in enumerate(sorted(instances.items(), key=lambda kv: kv[0])):
    furn = uid2furn.get(uid, {})
    jid = furn.get("jid", "")
    # the loader's own naming rule: category, else title prefix, else "others"
    name = furn.get("category") or (furn.get("title") or "").split("/")[0] or "others"
    name_lc = name.lower()
    is_lamp = "lamp" in name_lc          # the loader's emission rule, verbatim
    if inst["bbs"]:
        bb = np.concatenate(inst["bbs"], axis=0)
        bmin, bmax = bb.min(0), bb.max(0)
    else:
        bmin = bmax = np.zeros(3)
    dx, dy, dz = (bmax - bmin).tolist()
    role = classify(name_lc, dx, dy, dz, is_lamp)
    counts[role] += 1
    out_instances.append({
        "key": f"{uid}#{i}",
        "uid": uid,
        "jid": jid,
        "category": name,
        "category_id": inst["category_id"],
        "room_id": inst["room_id"],
        "is_lamp_emissive": is_lamp,
        "role": role,
        "matrix_world": inst["matrix"].tolist(),
        "bbox_world": [bmin.tolist(), bmax.tolist()],
        "dims": [dx, dy, dz],
        "object_names": sorted(inst["object_names"]),
    })

# ---- closed-form cross-check against the house JSON -------------------------------------
# M_formula = Rx(-90) @ R(quat wxyz) @ diag(scale), t = pos.xzy. Duplicate placements of
# the same uid are matched by nearest translation.
mismatch = 0
formula = {}
for room in house["scene"]["room"]:
    for ch in room.get("children", []):
        if "furniture" not in ch.get("instanceid", ""):
            continue
        if ch["ref"] not in uid2furn:
            continue
        rot = mathutils.Quaternion(ch["rot"]).to_matrix().to_4x4()
        rx = mathutils.Matrix.Rotation(radians(-90), 4, "X")
        M = np.array(rx @ rot, dtype=np.float64)
        M[:3, :3] = M[:3, :3] @ np.diag(ch["scale"])
        M[:3, 3] = [ch["pos"][0], ch["pos"][2], ch["pos"][1]]
        formula.setdefault(ch["ref"], []).append(M)
for rec in out_instances:
    cands = formula.get(rec["uid"], [])
    if not cands:
        continue
    Mw = np.array(rec["matrix_world"])
    best = min(cands, key=lambda M: np.linalg.norm(M[:3, 3] - Mw[:3, 3]))
    if not np.allclose(best, Mw, atol=1e-4):
        mismatch += 1
        print(f"LAYOUT_MISMATCH {rec['key']} {rec['category']}\n"
              f"  blender {np.round(Mw, 4).tolist()}\n  formula {np.round(best, 4).tolist()}")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w") as f:
    json.dump({"house": os.path.basename(args.front_json)[:-5],
               "instances": out_instances}, f, indent=1)
neg = sum(1 for r in out_instances if np.linalg.det(np.array(r["matrix_world"])[:3, :3]) < 0)
print(f"LAYOUT_DUMP {args.out} instances={len(out_instances)} "
      f"extract={counts['extract']} lamp_hide={counts['lamp_hide']} keep={counts['keep']} "
      f"mirrored={neg} formula_mismatch={mismatch}")
