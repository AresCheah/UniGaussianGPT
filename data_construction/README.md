# Composable training scenes

GaussianGPT fits one set of Gaussians to each furnished room, so every surface that is
hidden in the furnished room (the floor under a sofa, the back of a wardrobe) is missing or
filled with whatever the optimizer found cheapest, and no Gaussian knows which object it
belongs to. We instead build each scene from two separately represented parts: the **empty
room**, fitted to renders of the room with its furniture removed, and every piece of
**furniture**, converted from its complete 3D-FUTURE mesh. Composing the two with the
3D-FRONT layout gives scenes in which hidden surfaces exist as Gaussians and every Gaussian
carries a category and an instance index.

```
3D-FRONT house --> split: empty room / furniture --> render + fit room
                                                 --> convert + prune + bake furniture
               --> compose with the layout (labels, contacts) --> tokenize (8 variants)
```

## Requirements

- The training environment of this repository (gsplat, PyTorch, scipy, opencv, plyfile),
  plus `trimesh` and `OpenEXR`.
- [BlenderProc](https://github.com/DLR-RM/BlenderProc) 2.8.0 with Blender 4.2.1
  (`pip install blenderproc==2.8.0`; the scripts are started with `blenderproc run
  --custom-blender-path <blender-4.2.1>`).
- [3D-FRONT](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset),
  3D-FUTURE-model and 3D-FRONT-texture (see the main README for availability).
- [PUP 3D-GS](https://github.com/andyhtet/gaussian-splatting-pup) at commit `aacf016`, with
  its submodules built, patched by `pup/apply_patches.py`:

  ```bash
  git clone --recursive https://github.com/andyhtet/gaussian-splatting-pup.git
  cd gaussian-splatting-pup && git checkout aacf01604481422fe4830e03b27a61c50b88255d
  python <this repo>/data_construction/pup/apply_patches.py --pup-dir .
  ```

  The patches add voxel-stratified pruning, a 5 cm scale clamp after every fine-tuning step,
  source-row tracking of the survivors, and a `--first_iter` option for the second round.
  PUP is distributed under its own (Inria) license; we only ship the patch script.

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 1. Split furniture from the room | `dump_layout.py` (BlenderProc) | `layout/<house>.json`: jid, world matrix, category, role per instance |
| 2. Empty-room surface samples | `dump_scene_geometry.py --empty-room` (BlenderProc) | `geom_empty/<house>.npz` |
| 3. Furnished renders | `render_front3d.py` + `export_transforms.py` | `rend_full/<house>/` (RGB, depth, category, instance) |
| 4. Empty-room renders | `render_front3d.py --empty-room` + `export_transforms.py` | `rend_empty/<house>/` |
| 5. Empty-room fit | `fit_room.py` | `fit_empty/<house>/.../ckpt.pth` + `semantic_mesh.npz` |
| 6. Furniture conversion (per jid) | `mesh_to_gaussians.py` | `furniture/converted/<jid>.npz` |
| 7. Furniture colours (per instance) | `bake_furniture.py` | `furniture/baked_converted/<house>/<jid>__<key>.npz` |
| 8. Furniture pruning (per jid) | `pup/make_lit_asset.py`, `pup/make_pup_scene.py`, `pup/prune_asset.sh`, `pup/ply_to_npz.py` | `furniture/pruned/<jid>.npz` |
| 9. Furniture colours on the pruned assets | `bake_furniture.py` | `furniture/baked/<house>/` |
| 10. Composition | `compose_scene.py` | `compose/<house>/.../ckpt.pth` + `semantic.npz` |
| 11. Slot labels (after tokenization) | `scripts/build_slot_labels.py` | `<slot_labels>/<house>/<variant>.npz` |

`build_house.sh` runs steps 1-7 (`scene`) and 9-10 (`compose`) for one house;
`build_assets.sh` runs step 8 for one jid. Every step skips when its output exists.

```bash
export FRONT_JSON_DIR=<3D-FRONT> FUTURE_DIR=<3D-FUTURE-model> TEXTURE_DIR=<3D-FRONT-texture>
export BLENDER=<blender-4.2.1-linux-x64> OUT_ROOT=<out> PUP_DIR=<gaussian-splatting-pup>

# 1. every house: renders, room fit, conversion, first bake
while read H; do bash data_construction/build_house.sh scene $H; done < houses.txt
# 2. every jid that occurs in a layout: pruning
ls $OUT_ROOT/furniture/converted | sed 's/\.npz$//' | \
  while read J; do bash data_construction/build_assets.sh $J; done
# 3. every house: final bake and composition
while read H; do bash data_construction/build_house.sh compose $H; done < houses.txt
```

The Python steps are modules of this repository and run from its root
(`python -m data_construction.<script> --help`). Renders and fits need a GPU; renders also use
a temporary directory (`TMPDIR`) of a few GB per house.

## Notes on the steps

- **Splitting.** Large movable instances (by footprint or height) become furniture; build
  elements stay in the room. Emissive lamps stay in the empty room as light sources but are
  hidden from the camera, and are composed back like other furniture.
- **Rendering.** Cycles with the scene's own emitters as the only light. Cameras walk
  through every room at standing height, orbit each piece of furniture, and get extra poses
  for surfaces the walk misses; the number of views scales with the floor area.
- **Empty-room fit.** Fitted directly in the tokenizer's format (one Gaussian per 2.5 cm
  voxel, bounded offset and scale), initialized from the room mesh, so every Gaussian stays
  representable by the tokenizer. Gaussians seen in few views keep colours derived from the
  mesh albedo.
- **Furniture.** Each 3D-FUTURE mesh is converted once into surface discs, including its
  back and underside, then pruned with patched PUP 3D-GS. Colours are baked per placed
  instance from the furnished renders where the Gaussian is visible, and from the texture
  elsewhere.
- **Composition.** Furniture is placed with the layout's world matrices (covariances are
  transformed exactly, including reflections); room Gaussians at contacts are re-tiled or
  removed. Furniture Gaussians take the category and instance of their source object, room
  Gaussians the category of the room-mesh element they were initialized from.

The settings of every step are the flags in `build_house.sh` and `build_assets.sh`.

## Output format

`ckpt.pth` (under `<house>/v0.025_sigmoid_uniform_tanh/point_cloud/iteration_35000/`) is a
`torch.save` dict of float32 arrays holding **pre-activation** values, the format read by
`data/vfront.py`:

| key | shape | activation at load |
| --- | --- | --- |
| `anchor` | [N,3] | none (2.5 cm voxel anchors, metres) |
| `offset` | [N,3] | `1.5·voxel·tanh()`, added to the anchor |
| `opacity` | [N,1] | logit |
| `scale` | [N,3] | `2·voxel·sigmoid()` |
| `rotation` | [N,4] | L2-normalized quaternion (wxyz) |
| `f_dc` | [N,3] | SH degree 0 |
| `f_rest` | [N,45] | higher-order SH, channel-major [N,3,15]; only degree 1 is used |

`semantic.npz` next to it holds, per Gaussian in the same order, `category` (raw 3D-FRONT
category id; folded into the 23 classes of `conf/semantic_classes.json` by
`semantic_classes.py`) and `obj` (index into `names`, one entry per room-mesh element or
furniture instance).

## Using the data

The tokenizer is fine-tuned on the composed scenes with the furnished renders as cameras
(`data=unigs_houses data.data_path=$OUT_ROOT/compose data.transforms_path=$OUT_ROOT/rend_full
data.img_path=$OUT_ROOT/rend_full`), then `tokenize_dataset.py` writes the token streams (8
rotation/reflection variants per house) and `scripts/build_slot_labels.py` the per-latent
class tables that `data.slot_labels_path` points to; see the main README.
