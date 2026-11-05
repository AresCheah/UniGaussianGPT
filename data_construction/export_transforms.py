"""Convert render_front3d.py raw output (npy + cameras.json) into the scene layout the
VFront dataloader (and fit_room.py / bake_furniture.py) read.

Per scene:
    <out>/<house_id>/
        transforms.json            camera_angle_x + frames[{file_path, transform_matrix}]
        render_NNNN.png            RGB
        depth/render_NNNN.exr      metric depth, single HALF channel, ZIP compressed

        category/render_NNNN.npy   per-pixel category ids   (only with --semantics renders)
        instance/render_NNNN.npy   per-pixel instance ids
        instance_attribute_map.json instance id -> Blender object name

file_path in transforms.json is "render_NNNN" (no extension); depth resolves to
<scene>/depth/render_NNNN.exr. Needs OpenEXR and cv2.
"""
import argparse
import json
import os
import shutil

import numpy as np


# Depth is stored as one HALF channel (the loader reads channel 0 only; half precision costs
# under 2 mm on the 2.5 cm lattice). BlenderProc marks "no hit" with 1e10, which overflows half
# to inf; everything downstream masks on `depth < 50`, so the sentinel is clamped to 1000.
SENTINEL_CLAMP = 1000.0


def write_exr_single(path: str, depth: np.ndarray) -> None:
    import Imath
    import OpenEXR

    h, w = depth.shape
    header = OpenEXR.Header(w, h)
    header["channels"] = {"Y": Imath.Channel(Imath.PixelType(Imath.PixelType.HALF))}
    header["compression"] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    out = OpenEXR.OutputFile(path, header)
    d = np.minimum(depth.astype(np.float32), SENTINEL_CLAMP).astype(np.float16)
    out.writePixels({"Y": d.tobytes()})
    out.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True, help="output dir of render_front3d.py")
    parser.add_argument("--out-dir", required=True, help="final scene dir (…/<house_id>)")
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    import cv2

    with open(os.path.join(args.raw_dir, "cameras.json")) as f:
        cams = json.load(f)

    os.makedirs(os.path.join(args.out_dir, "depth"), exist_ok=True)

    frames_out = []
    for fr in cams["frames"]:
        i = fr["index"]
        rgb = np.load(os.path.join(args.raw_dir, f"frame_{i:04d}_rgb.npy"))
        depth = np.load(os.path.join(args.raw_dir, f"frame_{i:04d}_depth.npy"))
        name = f"render_{i:04d}"
        # semantic channels keep the frame name, so a label map pairs with its depth and pose
        for ch in ("category", "instance"):
            src = os.path.join(args.raw_dir, f"frame_{i:04d}_{ch}.npy")
            if os.path.exists(src):
                d = os.path.join(args.out_dir, ch)
                os.makedirs(d, exist_ok=True)
                np.save(os.path.join(d, name + ".npy"), np.load(src))
        cv2.imwrite(os.path.join(args.out_dir, name + ".png"), rgb[:, :, ::-1])
        write_exr_single(os.path.join(args.out_dir, "depth", name + ".exr"), depth)
        frames_out.append({"file_path": name, "transform_matrix": fr["c2w"]})

    transforms = {"camera_angle_x": cams["camera_angle_x"], "frames": frames_out}
    # instance id -> object name; bake_furniture.py uses it to gate pixels per instance
    _am = os.path.join(args.raw_dir, "instance_attribute_map.json")
    if os.path.exists(_am):
        shutil.copy(_am, os.path.join(args.out_dir, "instance_attribute_map.json"))
    with open(os.path.join(args.out_dir, "transforms.json"), "w") as f:
        json.dump(transforms, f, indent=1)

    if not args.keep_raw:
        shutil.rmtree(args.raw_dir)
    print(f"EXPORT_DONE {args.out_dir} frames={len(frames_out)}")


if __name__ == "__main__":
    main()
