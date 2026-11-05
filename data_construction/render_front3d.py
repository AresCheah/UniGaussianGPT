import blenderproc as bproc  # noqa: E402  MUST be the first statement (BlenderProc requirement)

# BlenderProc script: render one 3D-FRONT house to multi-view RGB + depth (+ category and
# instance maps) along a walk-through camera trajectory.
#
# Run via:  blenderproc run render_front3d.py -- --front-json <house.json> \
#               --future-dir <3D-FUTURE-model> --texture-dir <3D-FRONT-texture> \
#               --output-dir <raw/house_id> [--empty-room layout.json]
#
# Outputs (converted by export_transforms.py):
#     frame_NNNN_rgb.npy   uint8  [H,W,3]
#     frame_NNNN_depth.npy float32 [H,W]  (metres; non-hit = large sentinel)
#     frame_NNNN_{category,instance}.npy  uint16 (with --semantics)
#     cameras.json         {camera_angle_x, frames: [{index, c2w (OpenGL/Blender convention)}]}
#
# Cameras: a walk through every room at standing height looking a fixed distance ahead,
# N inspection poses per furniture object (each verified by a ray cast to actually see it),
# and extra rejection-sampled coverage poses for what the walk misses.
import argparse
import json
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--front-json", required=True)
parser.add_argument("--no-fill-textures", action="store_true",
                    help="do not fill material texture URLs. 3D-FRONT jsons reference wall/floor/"
                         "ceiling textures by material jid with an empty texture URL, and BlenderProc "
                         "only applies a texture when the URL is set, so without the fill every wall "
                         "and floor renders as a flat colour.")
parser.add_argument("--future-dir", required=True)
parser.add_argument("--texture-dir", required=True)
parser.add_argument("--output-dir", required=True)
parser.add_argument("--num-views", type=int, default=100,
                    help="walk-through poses when --views-per-100m2 is 0")
parser.add_argument("--poses-from", default=None,
                    help="reuse the exact c2w poses of an existing transforms.json instead of "
                         "sampling (BlenderProc's samplers are not reproducible across runs)")
parser.add_argument("--pitch-min", type=float, default=60.0,
                    help="pitch range of the extra coverage poses, degrees; 90 = horizontal, "
                         ">90 looks up")
parser.add_argument("--pitch-max", type=float, default=125.0)
parser.add_argument("--height-min", type=float, default=1.0)
parser.add_argument("--height-max", type=float, default=2.2)
parser.add_argument("--cpu-threads", type=int, default=0,
                    help="cap Blender's CPU threads (the denoiser runs on the CPU)")
parser.add_argument("--semantics", action="store_true",
                    help="also write per-pixel category and instance maps (needed by "
                         "bake_furniture.py for the furnished renders)")
parser.add_argument("--all-rooms", action="store_true",
                    help="sample coverage cameras over every floor mesh, area-weighted, "
                         "instead of BlenderProc's furnished-rooms-only sampler")
parser.add_argument("--coverage-score-min", type=float, default=0.15,
                    help="BlenderProc scene_coverage_score floor for coverage poses")
parser.add_argument("--no-background", action="store_true",
                    help="official front_3d example's check; rejects poses that see the void")
parser.add_argument("--black-world", action="store_true",
                    help="paint the world black, so the room is lit only by the 3D-FRONT "
                         "ceiling emitters and lamps and open walls show the same black "
                         "background the Gaussian renderer uses")
parser.add_argument("--views-per-100m2", type=float, default=0.0,
                    help="scale the walk-through budget by floor area; 0 keeps --num-views")
parser.add_argument("--min-views", type=int, default=250)
parser.add_argument("--max-views", type=int, default=1600)
parser.add_argument("--traj-clearance", type=float, default=0.45,
                    help="obstacle-check min clearance for trajectory poses (m)")
parser.add_argument("--traj-lookahead-m", type=float, default=3.0,
                    help="aim the walk camera at a point this many metres ahead along the "
                         "path (0 = three waypoints ahead)")
parser.add_argument("--traj-scan-deg", type=float, default=22.0,
                    help="amplitude of the left/right scanning sweep (deg)")
parser.add_argument("--traj-extra-coverage", type=int, default=0,
                    help="after the walk, add N rejection-sampled coverage poses for "
                         "corners and areas the walk missed")
parser.add_argument("--traj-look-furniture", type=float, default=0.28,
                    help="fraction of frames aimed at a nearby furniture centre")
parser.add_argument("--traj-furniture-orbit", type=int, default=0,
                    help="guarantee N inspection poses per furniture object, each from a "
                         "different side and verified by a ray cast to hit the object")
parser.add_argument("--res", type=int, default=768)
parser.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--gpu", action="store_true", help="render with Cycles CUDA instead of CPU")
parser.add_argument("--ceiling-light", type=float, default=0.8, help="ceiling emission strength (loader default 0.8)")
parser.add_argument("--lamp-light", type=float, default=7.0, help="lamp emission strength (loader default 7.0)")
parser.add_argument("--empty-room", default=None,
                    help="layout.json from dump_layout.py. Renders the EMPTY room: 'extract' "
                         "instances are deleted, 'lamp_hide' lamps stay in the scene as light "
                         "sources but are invisible to camera rays, 'keep' items stay")
args = parser.parse_args()

np.random.seed(args.seed)
os.makedirs(args.output_dir, exist_ok=True)

bproc.init()
if args.gpu:
    # desired_gpu_ids=[0]: GPU-only (BlenderProc otherwise also enables the CPU device;
    # hybrid rendering thrashes CPU across many concurrent workers)
    bproc.renderer.set_render_devices(desired_gpu_device_type="CUDA", desired_gpu_ids=[0])
mapping_file = bproc.utility.resolve_resource(os.path.join("front_3D", "3D_front_mapping.csv"))
mapping = bproc.utility.LabelIdMapping.from_csv(mapping_file)

bproc.renderer.set_light_bounces(
    diffuse_bounces=4, glossy_bounces=4, max_bounces=8,
    transmission_bounces=8, transparent_max_bounces=8,
)


def fill_front3d_textures(src, texdir):
    """Write a copy of the scene json whose materials carry a texture URL naming their jid folder."""
    import json as _json, tempfile as _tf
    J = _json.load(open(src)); n = 0
    for m in J.get("material", []):
        if m.get("texture"):
            continue
        jid = m.get("jid", "")
        if jid and os.path.exists(os.path.join(texdir, jid, "texture.png")):
            m["texture"] = f"https://3dfront.local/{jid}/texture.png"; n += 1
    out = _tf.NamedTemporaryFile("w", suffix=".json", prefix="front3d_tex_", delete=False)
    _json.dump(J, out); out.close()
    print(f"texture fill: {n} materials now reference their jid texture", flush=True)
    return out.name

front_json_for_load = args.front_json if args.no_fill_textures else fill_front3d_textures(args.front_json, args.texture_dir)
loaded_objects = bproc.loader.load_front3d(
    json_path=front_json_for_load,
    future_model_path=args.future_dir,
    front_3D_texture_path=args.texture_dir,
    label_mapping=mapping,
    ceiling_light_strength=args.ceiling_light,
    lamp_light_strength=args.lamp_light,
)

if args.empty_room:
    # Object names are deterministic: dump_layout.py ran the same loader on the same
    # json, so matching by Blender name is exact (duplicates included).
    with open(args.empty_room) as _f:
        _lay = json.load(_f)
    _role = {nm: inst["role"] for inst in _lay["instances"] for nm in inst["object_names"]}
    _remaining, _ndel, _nhide = [], 0, 0
    for o in loaded_objects:
        r = _role.get(o.get_name()) if isinstance(o, bproc.types.MeshObject) else None
        if r == "extract":
            o.delete()
            _ndel += 1
            continue
        if r == "lamp_hide":
            o.blender_obj.visible_camera = False
            _nhide += 1
        _remaining.append(o)
    loaded_objects = _remaining
    print(f"empty room: deleted {_ndel} furniture objects, camera-hid {_nhide} lamp objects")

class AllRoomsSampler:
    """Sample uniformly over the floor area of every room, not just furnished ones.

    BlenderProc's Front3DPointInRoomSampler keeps only floors with more than two 3D-FUTURE
    objects standing on them, which discards most rooms (and every empty room). Area
    weighting keeps a closet from getting as many cameras as the living room.
    """

    def __init__(self, objects, min_area=0.5):
        floors = [o for o in objects
                  if isinstance(o, bproc.types.MeshObject)
                  and o.get_name().lower().startswith("floor")]
        self.floors, areas = [], []
        for o in floors:
            bb = np.asarray(o.get_bound_box())
            a = float((bb[:, 0].max() - bb[:, 0].min()) * (bb[:, 1].max() - bb[:, 1].min()))
            if a >= min_area:
                self.floors.append(o)
                areas.append(a)
        if not self.floors:
            raise RuntimeError("no floor meshes found")
        self.w = np.asarray(areas) / float(np.sum(areas))
        print(f"room sampler: {len(self.floors)} floors, total area {np.sum(areas):.1f} m2")

    def sample(self, height, max_tries=1000):
        for _ in range(max_tries):
            i = int(np.random.choice(len(self.floors), p=self.w))
            f = self.floors[i]
            bb = np.asarray(f.get_bound_box())
            p = np.array([np.random.uniform(bb[:, 0].min(), bb[:, 0].max()),
                          np.random.uniform(bb[:, 1].min(), bb[:, 1].max()),
                          f.get_location()[2] + height])
            # the bounding box of an L-shaped room covers area the room does not
            if f.position_is_above_object(p):
                return p
        raise RuntimeError("no valid point found")


point_sampler = (AllRoomsSampler(loaded_objects) if args.all_rooms
                 else bproc.sampler.Front3DPointInRoomSampler(loaded_objects))
bvh_tree = bproc.object.create_bvh_tree_multi_objects(
    [o for o in loaded_objects if isinstance(o, bproc.types.MeshObject)]
)


def _is_interesting(name: str) -> bool:
    for category_name in ["chair", "sofa", "table", "bed", "cabinet", "shelf", "desk"]:
        if category_name in name.lower():
            return True
    return False


special_objects = [
    o.get_cp("category_id")
    for o in loaded_objects
    if isinstance(o, bproc.types.MeshObject) and _is_interesting(o.get_name())
]

if args.black_world:
    import bpy          # only valid after bproc.init(); the blenderproc import must stay first
    world = bpy.context.scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 0.0

bproc.camera.set_resolution(args.res, args.res)

# Bigger flats need proportionally more cameras.
mesh_objs = [o for o in loaded_objects if isinstance(o, bproc.types.MeshObject)]
_bb = np.concatenate([np.asarray(o.get_bound_box()) for o in mesh_objs], axis=0)
# A few 3D-FRONT meshes carry NaN vertices; ignore non-finite rows of the bound box.
_fin = _bb[np.isfinite(_bb).all(axis=1)]
if len(_fin):
    floor_area = float((_fin[:, 0].max() - _fin[:, 0].min()) * (_fin[:, 1].max() - _fin[:, 1].min()))
else:
    floor_area = float("nan")
if args.views_per_100m2 > 0:
    if np.isfinite(floor_area) and floor_area > 0:
        scaled = int(round(args.views_per_100m2 * floor_area / 100.0))
        args.num_views = int(np.clip(scaled, args.min_views, args.max_views))
    else:
        print(f"WARN degenerate bbox (floor_area={floor_area}); using --min-views")
        args.num_views = args.min_views
print(f"footprint {floor_area:.1f} m2 -> num_views {args.num_views}")

STRUCTURAL = ("floor", "ceiling", "wall", "door", "window", "slab", "baseboard",
              "pocket", "hole", "front", "back", "cornice", "beam", "column", "stair")


def _is_structural(name):
    n = name.lower()
    return any(n.startswith(k) or f"/{k}" in n for k in STRUCTURAL)


def _bbox_xy(o):
    bb = np.asarray(o.get_bound_box())
    bb = bb[np.isfinite(bb).all(axis=1)]
    if not len(bb):
        return None
    return bb[:, 0].min(), bb[:, 0].max(), bb[:, 1].min(), bb[:, 1].max(), bb[:, 2].min(), bb[:, 2].max()


def _look_at_euler(eye, target):
    """Blender XYZ euler for a camera at `eye` looking at `target`.

    With rx=pi/2 the camera looks along +Y; rz rotates that in the ground plane and
    rx offsets the elevation, so forward = (-sin rz, cos rz, 0) at rx = pi/2.
    """
    d = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    horiz = float(np.hypot(d[0], d[1]))
    if horiz < 1e-6:
        horiz = 1e-6
    yaw = float(np.arctan2(-d[0], d[1]))
    pitch = float(np.pi / 2 + np.arctan2(d[2], horiz))
    return np.array([pitch, 0.0, yaw])


def _trajectory_waypoints(objects, n_target, rng):
    """Candidate points -> per-room coverage selection -> connected walk path.

    Grid + centres + boundary/corner + furniture stand-off candidates, budget split by
    floor area with farthest-point selection inside each room, then a turn-penalised
    nearest-neighbour path per room and door-aware links between rooms.
    """
    floors, furn, doors = [], [], []
    for o in objects:
        if not isinstance(o, bproc.types.MeshObject):
            continue
        nm = o.get_name()
        bb = _bbox_xy(o)
        if bb is None:
            continue
        if nm.lower().startswith("floor"):
            area = (bb[1] - bb[0]) * (bb[3] - bb[2])
            if area >= 0.5:
                floors.append((o, bb, area))
        elif nm.lower().startswith("door"):
            doors.append(((bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2))
        elif not _is_structural(nm):
            furn.append(bb)
    if not floors:
        raise RuntimeError("trajectory: no floor meshes")

    total_area = sum(a for _, _, a in floors)
    rooms = []
    for fo, bb, area in floors:
        x0, x1, y0, y1, _, _ = bb
        z = float(fo.get_location()[2])
        cands = []

        def _ok(px, py):
            for fx0, fx1, fy0, fy1, fz0, fz1 in furn:
                if fx0 - 0.12 <= px <= fx1 + 0.12 and fy0 - 0.12 <= py <= fy1 + 0.12 \
                        and fz0 <= z + 1.6 and fz1 >= z + 0.35:
                    return False
            return bool(fo.position_is_above_object(np.array([px, py, z + 1.5])))

        step = max(0.55, min(1.1, np.sqrt(area) / 6.0))
        nx = max(2, int((x1 - x0) / step))
        ny = max(2, int((y1 - y0) / step))
        for gx in np.linspace(x0 + 0.35, x1 - 0.35, nx):
            for gy in np.linspace(y0 + 0.35, y1 - 0.35, ny):
                if _ok(gx, gy):
                    cands.append((gx, gy))
        for px, py in [((x0 + x1) / 2, (y0 + y1) / 2),
                       (x0 + 0.6, y0 + 0.6), (x1 - 0.6, y0 + 0.6),
                       (x0 + 0.6, y1 - 0.6), (x1 - 0.6, y1 - 0.6)]:
            if _ok(px, py):
                cands.append((px, py))
        for fx0, fx1, fy0, fy1, fz0, fz1 in furn:
            cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            r = 0.75 + max(fx1 - fx0, fy1 - fy0) / 2
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                px, py = cx + r * np.cos(a), cy + r * np.sin(a)
                if x0 + 0.3 <= px <= x1 - 0.3 and y0 + 0.3 <= py <= y1 - 0.3 and _ok(px, py):
                    cands.append((px, py))
        if len(cands) < 3:                      # fallback: bbox interpolation
            for t in np.linspace(0.2, 0.8, 5):
                px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
                if _ok(px, py):
                    cands.append((px, py))
        if cands:
            rooms.append({"pts": np.asarray(cands, dtype=float), "z": z, "area": area})

    if not rooms:
        raise RuntimeError("trajectory: no valid candidate points")

    # budget by floor area, but every room keeps at least a few nodes
    picked = []
    for r in rooms:
        quota = max(3, int(round(n_target * r["area"] / max(total_area, 1e-6))))
        pts = r["pts"]
        quota = min(quota, len(pts))
        sel = [int(rng.integers(len(pts)))]
        d = np.linalg.norm(pts - pts[sel[0]], axis=1)
        while len(sel) < quota:                 # farthest-point selection
            i = int(np.argmax(d))
            sel.append(i)
            d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
        picked.append({"pts": pts[sel], "z": r["z"],
                       "c": pts[sel].mean(axis=0)})

    # order rooms by spatial proximity, entering via the nearest door when there is one
    order = [0]
    while len(order) < len(picked):
        cur = picked[order[-1]]["c"]
        rest = [i for i in range(len(picked)) if i not in order]
        order.append(min(rest, key=lambda i: np.linalg.norm(picked[i]["c"] - cur)))

    path = []
    for oi, ri in enumerate(order):
        pts = list(map(tuple, picked[ri]["pts"]))
        z = picked[ri]["z"]
        start = pts.pop(int(np.argmin([np.linalg.norm(np.asarray(p) - (
            np.asarray(path[-1][:2]) if path else picked[ri]["c"])) for p in pts])))
        seq = [start]
        prev_dir = None
        while pts:                              # nearest neighbour with turn penalty
            cur = np.asarray(seq[-1])
            best, bi = None, None
            for i, p in enumerate(pts):
                v = np.asarray(p) - cur
                dist = float(np.linalg.norm(v))
                pen = 0.0
                if prev_dir is not None and dist > 1e-6:
                    cosang = float(np.dot(v / dist, prev_dir))
                    pen = 0.9 * (1.0 - cosang)
                if best is None or dist + pen < best:
                    best, bi = dist + pen, i
            nxt = pts.pop(bi)
            v = np.asarray(nxt) - cur
            if np.linalg.norm(v) > 1e-6:
                prev_dir = v / np.linalg.norm(v)
            seq.append(nxt)
        if path and doors:                      # transit through the nearest doorway
            a = np.asarray(path[-1][:2])
            b = np.asarray(seq[0])
            dpt = min(doors, key=lambda d: np.linalg.norm(np.asarray(d) - a)
                      + np.linalg.norm(np.asarray(d) - b))
            path.append((float(dpt[0]), float(dpt[1]), z))
        path.extend([(float(p[0]), float(p[1]), z) for p in seq])

    # densify long links, then resample to an even spacing
    dense = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        a3, b3 = np.asarray(a), np.asarray(b)
        seg = float(np.linalg.norm(b3[:2] - a3[:2]))
        for t in np.linspace(0, 1, max(2, int(seg / 0.35)))[1:]:
            dense.append(tuple(a3 + t * (b3 - a3)))
    dense = np.asarray(dense)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense[:, :2], axis=0), axis=1))]
    if cum[-1] < 1e-6:
        return dense
    s = np.linspace(0, cum[-1], n_target)
    out = np.stack([np.interp(s, cum, dense[:, k]) for k in range(3)], axis=1)
    return out


poses = 0

if not args.poses_from:
    rng = np.random.default_rng(args.seed)
    furn_centres, furn_bboxes, furn_names = [], [], []
    for o in loaded_objects:
        if isinstance(o, bproc.types.MeshObject) and not _is_structural(o.get_name()):
            # camera-invisible lamps (empty-room mode) render as nothing
            if not getattr(o.blender_obj, "visible_camera", True):
                continue
            bb = _bbox_xy(o)
            if bb is None:
                continue
            area = (bb[1] - bb[0]) * (bb[3] - bb[2])
            if area > 0.15:                       # walk-through glances: substantial furniture
                furn_centres.append(np.array([(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2,
                                              (bb[4] + bb[5]) / 2]))
            # inspection poses: every object down to 0.02 m2 of footprint
            if area > 0.02:
                furn_bboxes.append(bb)
                furn_names.append(o.get_name())
    furn_seen = [0] * len(furn_centres)
    # Inspection poses stand back proportionally to the object; cap the eye height below the
    # ceiling underside so tall objects do not put the camera through the ceiling.
    _cz = [_bbox_xy(o)[4] for o in loaded_objects
           if isinstance(o, bproc.types.MeshObject)
           and "ceiling" in o.get_name().lower() and _bbox_xy(o) is not None]
    ceil_cap = (float(np.median(_cz)) - 0.25) if _cz else None
    _fz = [_bbox_xy(o)[5] for o in loaded_objects
           if isinstance(o, bproc.types.MeshObject)
           and o.get_name().lower().startswith("floor") and _bbox_xy(o) is not None]
    floor_z = float(np.median(_fz)) if _fz else 0.0
    print(f"ceiling underside: {'%.2f m' % (ceil_cap + 0.25) if ceil_cap else 'unknown'}"
          f" -> inspection eye height capped at "
          f"{'%.2f m' % ceil_cap if ceil_cap else 'uncapped'}")
    # oversample the walk, then filter in order so the kept poses stay contiguous
    wps = _trajectory_waypoints(loaded_objects, int(args.num_views * 1.6), rng)
    cum_len = float(np.sum(np.linalg.norm(np.diff(np.asarray(wps)[:, :2], axis=0), axis=1)))
    print(f"trajectory: {len(wps)} waypoints over {len(furn_centres)} furniture objects")
    checks = {"min": args.traj_clearance}
    if args.no_background:
        checks["no_background"] = True
    last_kept = None
    for i, wp in enumerate(wps):
        if poses >= args.num_views:
            break
        eye = np.array([wp[0] + float(rng.normal(0, 0.06)),
                        wp[1] + float(rng.normal(0, 0.06)),
                        wp[2] + 1.55 + 0.05 * np.sin(i * 0.7)])
        # Look ahead by arc length, not by waypoint index: waypoints are resampled to the
        # view budget, so an index offset would tilt the sight line into the floor.
        if args.traj_lookahead_m > 0:
            step_m = max(cum_len / max(len(wps) - 1, 1), 1e-3)
            j = min(i + max(1, int(round(args.traj_lookahead_m / step_m))), len(wps) - 1)
        else:
            j = min(i + 3, len(wps) - 1)
        ahead = wps[j]
        target = np.array([ahead[0], ahead[1], wp[2] + 1.45])
        if furn_centres and rng.random() < args.traj_look_furniture:
            # pick the least-looked-at object in range, so every object gets seen
            d = [np.linalg.norm(c[:2] - eye[:2]) for c in furn_centres]
            near = [j for j, dd in enumerate(d) if 1.0 < dd < 4.5]
            if near:
                j = min(near, key=lambda k: (furn_seen[k], d[k]))
                furn_seen[j] += 1
                target = furn_centres[j]
        rot = _look_at_euler(eye, target)
        rot[2] += np.radians(args.traj_scan_deg) * np.sin(i * 0.9)
        rot[0] = float(np.clip(rot[0], np.radians(58), np.radians(118)))
        m = bproc.math.build_transformation_mat(eye, rot)
        if not bproc.camera.perform_obstacle_in_view_check(m, checks, bvh_tree):
            continue
        if last_kept is not None and np.linalg.norm(eye[:2] - last_kept[:2]) > 3.0:
            continue                            # no jumps back across the flat
        bproc.camera.add_camera_pose(m)
        last_kept = eye
        poses += 1
    print(f"trajectory poses: {poses}/{args.num_views}")
    if args.traj_furniture_orbit > 0 and furn_bboxes:
        # Guaranteed inspection poses: for every furniture object, stand off from each
        # side in turn and aim at it.
        want = args.traj_furniture_orbit
        got = {}
        NDIR = 16
        for rnd in range(want):
            for oi, bb in enumerate(furn_bboxes):
                if got.get(oi, 0) > rnd:
                    continue
                cx, cy = (bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2
                height = bb[5] - bb[4]
                cz = bb[4] + min(height * 0.6, 1.2)
                target = np.array([cx, cy, cz])
                half = max(bb[1] - bb[0], bb[3] - bb[2]) / 2
                # frame the object: d ~ 3.2*half puts it across about half the frame
                base = float(np.clip(3.2 * half, 0.55, 2.6))
                eye_z = bb[4] + float(np.clip(height * 1.1 + 0.35, 0.55, 1.6))
                if ceil_cap is not None:
                    eye_z = min(eye_z, ceil_cap)
                # distinct directions each round; a wardrobe against a wall only has
                # a couple of workable sides, so start each round at a fresh offset
                dirs = [(rnd + NDIR // want * j) % NDIR for j in range(NDIR)]
                placed = False
                # pass 1 demands the ray land on the object; pass 2 accepts landing
                # near it, so a thin floor lamp the ray keeps missing still gets a
                # dedicated view instead of silently getting none
                for tol in (0.1, 0.45):
                  for k in dirs:
                    ang = k * (2 * np.pi / NDIR) + 0.19
                    for dist in (base, base * 1.4, base * 0.75, base * 2.0):
                        r = half + dist
                        eye = np.array([cx + r * np.cos(ang), cy + r * np.sin(ang),
                                        eye_z])
                        # the obstacle check does not prove the object is visible:
                        # confirm with a ray cast that the target is actually hit
                        d = target - eye
                        rng_d = float(np.linalg.norm(d))
                        hit, hloc, _n, _fi, _ho, _m = bproc.object.scene_ray_cast(
                            eye, d / max(rng_d, 1e-9), rng_d + 0.5)
                        # accept on bbox containment, not object identity: a 3D-FUTURE
                        # piece can load as several mesh objects
                        if not hit or not (bb[0] - tol <= hloc[0] <= bb[1] + tol
                                           and bb[2] - tol <= hloc[1] <= bb[3] + tol
                                           and bb[4] - tol <= hloc[2] <= bb[5] + tol):
                            continue
                        rot = _look_at_euler(eye, target)
                        # inspection poses are deliberate close-ups: the walk-through's
                        # eye-level pitch limit would veto looking down at a lamp base
                        # or up at a tall wardrobe's top
                        rot[0] = float(np.clip(rot[0], np.radians(35), np.radians(145)))
                        m = bproc.math.build_transformation_mat(eye, rot)
                        # a fixed 0.6m clearance would veto every pose close enough to
                        # resolve a small object
                        ck = {"min": min(0.6, dist * 0.8)}
                        if args.no_background:
                            ck["no_background"] = True
                        if bproc.camera.perform_obstacle_in_view_check(m, ck, bvh_tree):
                            bproc.camera.add_camera_pose(m)
                            poses += 1
                            got[oi] = got.get(oi, 0) + 1
                            placed = True
                            break
                    if placed:
                        break
                  if placed:
                      break
        covered = sum(1 for v in got.values() if v > 0)
        print(f"furniture inspection poses: {sum(got.values())} over {covered}/"
              f"{len(furn_bboxes)} objects (target {want} each); "
              f"objects with none: {[furn_names[i] for i in range(len(furn_bboxes)) if not got.get(i)][:6]}")

    if args.traj_extra_coverage > 0:
        extra, etries = 0, 0
        while etries < 120000 and extra < args.traj_extra_coverage:
            etries += 1
            height = np.random.uniform(args.height_min, args.height_max)
            lo_p = np.radians(args.pitch_min)
            hi_p = np.radians(args.pitch_max)
            location = point_sampler.sample(height)
            rotation = np.random.uniform([lo_p, 0, 0], [hi_p, 0, 2 * np.pi])
            m = bproc.math.build_transformation_mat(location, rotation)
            echecks = {"min": 1.0}
            if args.no_background:
                echecks["no_background"] = True
            if (bproc.camera.perform_obstacle_in_view_check(m, echecks, bvh_tree)
                    and bproc.camera.scene_coverage_score(
                        m, special_objects, special_objects_weight=10.0)
                    > args.coverage_score_min):
                bproc.camera.add_camera_pose(m)
                extra += 1
                poses += 1
        print(f"extra coverage poses: {extra}/{args.traj_extra_coverage} "
              f"(tries {etries})")

else:
    import json as _json
    meta = _json.load(open(args.poses_from))
    for fr in meta["frames"][: args.num_views]:
        bproc.camera.add_camera_pose(np.array(fr["transform_matrix"], dtype=np.float64))
        poses += 1
    print(f"reused {poses} poses from {args.poses_from}")
if poses < max(args.min_views, int(round(0.6 * args.num_views))):
    # a house that cannot yield a usable view budget is skipped before rendering
    print(f"RENDER_INCOMPLETE poses={poses}/{args.num_views}")
    sys.exit(3)
if poses < args.num_views:
    # short of the footprint-scaled target but above the floor: render what there is
    print(f"RENDER_SHORT poses={poses}/{args.num_views}")
    args.num_views = poses

bproc.renderer.set_max_amount_of_samples(args.samples)
bproc.renderer.set_denoiser("INTEL")
if args.cpu_threads:
    bproc.renderer.set_cpu_threads(args.cpu_threads)
bproc.renderer.enable_depth_output(activate_antialiasing=False)
if args.semantics:
    bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])
data = bproc.renderer.render()

# Intrinsics: horizontal FoV from the projection matrix.
K = bproc.camera.get_intrinsics_as_K_matrix()
camera_angle_x = 2.0 * np.arctan(args.res / (2.0 * K[0][0]))

frames = []
for i in range(poses):
    rgb = np.asarray(data["colors"][i], dtype=np.uint8)
    depth = np.asarray(data["depth"][i], dtype=np.float32)
    if args.semantics:
        ck = "category_id_segmaps" if "category_id_segmaps" in data else "category_id"
        ik = "instance_segmaps" if "instance_segmaps" in data else "instance"
        if ck in data:
            np.save(os.path.join(args.output_dir, f"frame_{i:04d}_category.npy"),
                    np.asarray(data[ck][i], dtype=np.uint16))
        if ik in data:
            np.save(os.path.join(args.output_dir, f"frame_{i:04d}_instance.npy"),
                    np.asarray(data[ik][i], dtype=np.uint16))
    np.save(os.path.join(args.output_dir, f"frame_{i:04d}_rgb.npy"), rgb)
    np.save(os.path.join(args.output_dir, f"frame_{i:04d}_depth.npy"), depth)
    c2w = bproc.camera.get_camera_pose(i)  # OpenGL/Blender convention camera-to-world
    frames.append({"index": i, "c2w": np.asarray(c2w, dtype=np.float64).tolist()})

if args.semantics:
    # BlenderProc returns the instance-id -> object mapping alongside the segmaps; it is the only
    # link from a rendered instance id back to the 3D-FRONT object.
    amap = data.get("instance_attribute_maps")
    if amap:
        # one map per frame, each listing only the instances that frame sees: take the union
        merged = {}
        for per_frame in (amap if isinstance(amap, list) else [amap]):
            for e in (per_frame if isinstance(per_frame, list) else [per_frame]):
                if isinstance(e, dict) and "idx" in e:
                    merged[int(e["idx"])] = e
        with open(os.path.join(args.output_dir, "instance_attribute_map.json"), "w") as f:
            json.dump([merged[k] for k in sorted(merged)], f, indent=1)

with open(os.path.join(args.output_dir, "cameras.json"), "w") as f:
    json.dump(
        {
            "camera_angle_x": float(camera_angle_x),
            "res": args.res,
            "num_frames": poses,
            "front_json": os.path.basename(args.front_json),
            "frames": frames,
        },
        f,
    )
print(f"RENDER_DONE poses={poses}")
