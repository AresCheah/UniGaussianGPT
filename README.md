<div align="center">
  <img src="fig/logo.jpg" width="100%" alt="UniGaussianGPT" />
</div>

<h1 align="center">UniGaussianGPT: Unified Autoregressive Understanding and Generation of Composable 3D Gaussian Scenes</h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.07585"><img src="https://img.shields.io/badge/arXiv-2612.07585-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv 2612.07585"></a>
  <a href="https://aresxie.top/unigaussiangpt/"><img src="https://img.shields.io/badge/Project%20Page-000000?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/AresCheah/UniGaussianGPT"><img src="https://img.shields.io/badge/Code-181717?style=for-the-badge&logo=github&logoColor=white" alt="Code"></a>
  <a href="https://aresxie.top/unigaussiangpt/assets/video/promo.mp4"><img src="https://img.shields.io/badge/Video-FF0000?style=for-the-badge&logo=airplayvideo&logoColor=white" alt="Promo Video"></a>
  <a href="https://huggingface.co/Ares788/UniGaussianGPT"><img src="https://img.shields.io/badge/Checkpoints-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Checkpoints (Hugging Face)"></a>
</p>

<p align="center">
  <a href="https://aresxie.top/">Yuchen Xie</a><sup>1,*</sup> &nbsp;
  <a href="https://lhmd.top/">Weijie Wang</a><sup>2,*</sup> &nbsp;
  <a href="https://gaozihui.github.io/">Zihui Gao</a><sup>1</sup> &nbsp;
  <a href="https://qihangcao.github.io/">Qihang Cao</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=U_FlSxYAAAAJ&hl=en">Jinghao Guo</a><sup>1</sup> &nbsp;
  <a href="https://donydchen.github.io/">Donny Y. Chen</a><sup>3</sup> &nbsp;
  <a href="https://jwbian.net/">Jia-Wang Bian</a><sup>1,†</sup>
</p>

<p align="center">
  <sup>1</sup>Nanyang Technological University &nbsp; &nbsp;
  <sup>2</sup>Zhejiang University &nbsp; &nbsp;
  <sup>3</sup>Monash University
</p>

<p align="center"><sup>*</sup>Equal contribution. &nbsp; <sup>†</sup>Corresponding author.</p>

<p align="center">
  <a href="https://aresxie.top/unigaussiangpt/assets/video/promo.mp4"><img src="fig/demo_preview.webp" alt="UniGaussianGPT demo: a house written token by token, labeled with one click, and completed from a partial scene" width="100%"></a>
</p>

**UniGaussianGPT generates 3D Gaussian scenes and knows what every Gaussian is.**<br>
One autoregressive transformer writes the scene token by token, and the same hidden state that predicts
the next token also predicts the category of every region it has written.

## Highlights

<table>
  <tr>
    <td width="50%"><b>🧩 Composable Training Scenes</b><br>Empty rooms fitted on their own, every piece of furniture converted from its complete mesh, composed with the 3D-FRONT layout: hidden surfaces exist, and every Gaussian has a category and an instance.</td>
    <td width="50%"><b>🎯 Attribute Loss</b><br>The tokenizer's decoded opacity, scale and color are supervised per voxel in 3D, so content no camera sees survives tokenization.</td>
  </tr>
  <tr>
    <td width="50%"><b>🏷️ Category Head</b><br>A small head on the GPT's hidden state labels each latent as it is written. No category tokens enter the sequence, so sampling is unchanged.</td>
    <td width="50%"><b>🎨 Labeled Outputs</b><br>Generated, completed and encoded scenes all come out with a category per Gaussian, ready to select, remove or render by class.</td>
  </tr>
</table>

## Method

<p align="center">
  <img src="fig/method.webp" alt="UniGaussianGPT pipeline" width="100%">
</p>

A sparse VQ-VAE turns a scene into a grid of discrete latents, each written as a position token and a
feature token. The GPT predicts the sequence one token at a time with its generation head, and the
VQ-VAE decoder turns the tokens back into Gaussians; a semantic head reads the hidden state after each
feature token to label that latent. The tokenizer is trained on composed scenes with an attribute loss
that keeps occluded Gaussians, and the semantic head on voxel-wise labels from the same scenes. The architecture, tokenizer and sampling follow
[GaussianGPT](https://github.com/nicolasvonluetzow/GaussianGPT).

## Results

<p align="center">
  <img src="fig/teaser.jpg" alt="Generated scenes with their semantic labels" width="100%">
  <br><sub>Generated scenes with a category for every Gaussian, and rendered views with the masks of selected objects.</sub>
</p>

<p align="center">
  <img src="fig/qualitative.webp" alt="Semantics, unconditional generation, completion and editing" width="100%">
  <br><sub>Semantic understanding, unconditional generation, completion and editing.</sub>
</p>

## Installation

The environment is GaussianGPT's (CUDA 12.9, PyTorch 2.8). Several dependencies are compiled from source,
so build with a GPU visible.

```bash
export TORCH_CUDA_ARCH_LIST="8.6;8.0"   # your GPU architectures, e.g. Ampere (3090, A6000, A100)

conda create -n unigaussiangpt python=3.10 nvidia::cuda-toolkit=12.9 conda-forge::glm ninja
conda activate unigaussiangpt
ln -s "$CONDA_PREFIX/lib" "$CONDA_PREFIX/lib64"
conda env config vars set CUDA_HOME="$CONDA_PREFIX" && export CUDA_HOME="$CONDA_PREFIX"

pip install torch==2.8.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu129
pip install --no-build-isolation -r requirements.txt   # builds gsplat and pytorch3d; slow

# Flash Attention
git clone https://github.com/Dao-AILab/flash-attention.git && cd flash-attention
git checkout v2.8.2 && MAX_JOBS=4 python setup.py install && cd ..

# MinkowskiEngine (CUDA 12 fork)
git clone https://github.com/alpsaur/MinkowskiEngine.git --branch cuda12-compat && cd MinkowskiEngine
conda install -c conda-forge "blas=*=openblas" openblas openblas-devel
python setup.py install --blas_include_dirs="${CONDA_PREFIX}/include" --blas=openblas && cd ..
```

Data construction additionally needs BlenderProc, Blender 4.2.1 and PUP 3D-GS, see
[Building the composable scenes](#building-the-composable-scenes).

<details>
<summary>Build notes</summary>

- **gsplat / pytorch3d.** `requirements.txt` compiles both from pinned commits. If the install fails, it
  is almost always one of these two: build them individually to see the full nvcc error, and check that
  `TORCH_CUDA_ARCH_LIST` and `CUDA_HOME` are set.
- **`MAX_JOBS`.** Each nvcc job needs several GB of RAM; lower it (down to 1) if the Flash Attention build
  is killed. `FLASH_ATTN_CUDA_ARCHS=80` restricts Flash Attention to sm_80, which also runs on sm_86 and
  cuts compile time and memory.
- **GCC <= 13 for MinkowskiEngine.** GCC 14 fails against PyTorch 2.8's pybind11 (`ambiguous template
  instantiation`). `openblas-devel` can pull a newer GCC into the env; if `${CXX} --version` reports 14+,
  run `conda install -c conda-forge gcc_linux-64=11 gxx_linux-64=11` and reactivate the env. If conda
  balks at re-solving `cuda-toolkit`, add `cuda-toolkit=12.9.2 --freeze-installed`.
- **Official MinkowskiEngine.** Alternatively, clone [NVIDIA/MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)
  and apply the CUDA 12 patches from
  [issue #543](https://github.com/NVIDIA/MinkowskiEngine/issues/543#issuecomment-1773458776) before building.
- **`torch_scatter` (optional).** Only needed for `model.make_unique=true`, which is off in the shipped
  configs: `pip install --no-build-isolation torch-scatter -f "https://data.pyg.org/whl/torch-2.8.0+cu129.html"`.

</details>

## Data

We train on 3D-FRONT houses rebuilt as composable scenes, using GaussianGPT's house-level split
(`data_splits/vfront_houses_{train,val}.txt`). Source data: 3D-FRONT, 3D-FUTURE-model and 3D-FRONT-texture
([3D-FRONT and 3D-FUTURE](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset)); please
follow the dataset licenses. GaussianGPT's own datasets and configs work as in its release.

### Building the composable scenes

GaussianGPT fits one set of Gaussians to each furnished room, so hidden surfaces (the floor under a sofa,
the back of a wardrobe) are missing and no Gaussian knows which object it belongs to. We build every house
from two separately represented parts and compose them with the 3D-FRONT layout, which gives scenes in
which hidden surfaces exist and every Gaussian has a category and an instance:

```
3D-FRONT house
 ├─ empty room   render without furniture ─> fit in the tokenizer's format ─┐
 ├─ furniture    3D-FUTURE mesh ─> Gaussians ─> PUP pruning ─> bake colors ─┤
 └─ layout ─────────────────────────────────────────────────────────────────┴─> compose
```

**Setup.** On top of the training environment, install BlenderProc with Blender 4.2.1, and PUP 3D-GS with
our patches (voxel-stratified pruning, a 5 cm scale clamp, source-row tracking of the survivors):

```bash
pip install blenderproc==2.8.0 trimesh OpenEXR
wget https://download.blender.org/release/Blender4.2/blender-4.2.1-linux-x64.tar.xz
tar xf blender-4.2.1-linux-x64.tar.xz

# PUP 3D-GS at aacf016: install its submodules as in its README, then patch it
git clone --recursive https://github.com/andyhtet/gaussian-splatting-pup.git
cd gaussian-splatting-pup && git checkout aacf01604481422fe4830e03b27a61c50b88255d
python <this repo>/data_construction/pup/apply_patches.py --pup-dir . && cd ..
```

**Build.** Three passes: `build_house.sh scene` per house (layout, furnished and empty-room renders,
empty-room fit, furniture conversion, first color bake), `build_assets.sh` per furniture model (PUP
pruning; a model is shared by all houses that place it), and `build_house.sh compose` per house (final bake
and composition). Every step skips when its output exists, so an interrupted run can simply be restarted,
and houses or models can be split across GPUs and machines.

```bash
export FRONT_JSON_DIR=<3D-FRONT> FUTURE_DIR=<3D-FUTURE-model> TEXTURE_DIR=<3D-FRONT-texture>
export BLENDER=<blender-4.2.1-linux-x64> PUP_DIR=<gaussian-splatting-pup> OUT_ROOT=<out>
cat data_splits/vfront_houses_{train,val}.txt > houses.txt

# 1. per house: layout, renders, empty-room fit, furniture conversion, first bake
while read H; do bash data_construction/build_house.sh scene $H; done < houses.txt
# 2. per furniture model: PUP pruning
ls $OUT_ROOT/furniture/converted | sed 's/\.npz$//' | \
  while read J; do bash data_construction/build_assets.sh $J; done
# 3. per house: final bake and composition
while read H; do bash data_construction/build_house.sh compose $H; done < houses.txt
```

Renders and fits need a GPU, and renders a temporary directory (`TMPDIR`) of a few GB per house.

**Output.** `$OUT_ROOT/compose` and `$OUT_ROOT/rend_full` are what the training commands below read:

```
$OUT_ROOT/
├── compose/<house>/v0.025_sigmoid_uniform_tanh/point_cloud/iteration_35000/
│   ├── ckpt.pth        Gaussians in GaussianGPT's 3D-FRONT format
│   └── semantic.npz    category and instance of every Gaussian
├── rend_full/<house>/  furnished renders, the cameras that supervise the tokenizer
└── layout/  rend_empty/  fit_empty/  furniture/  ...   intermediates
```

The 23 classes and the mapping from the 3D-FRONT categories are in
[`conf/semantic_classes.json`](conf/semantic_classes.json).

<details>
<summary>Pipeline steps</summary>

| Step | Script | Output |
| --- | --- | --- |
| 1. Split furniture from the room | `dump_layout.py` (BlenderProc) | `layout/<house>.json` |
| 2. Empty-room surface samples | `dump_scene_geometry.py --empty-room` (BlenderProc) | `geom_empty/<house>.npz` |
| 3. Furnished renders | `render_front3d.py` + `export_transforms.py` | `rend_full/<house>/` |
| 4. Empty-room renders | `render_front3d.py --empty-room` + `export_transforms.py` | `rend_empty/<house>/` |
| 5. Empty-room fit | `fit_room.py` | `fit_empty/<house>/` |
| 6. Furniture conversion (per model) | `mesh_to_gaussians.py` | `furniture/converted/<jid>.npz` |
| 7. Furniture colors (per instance) | `bake_furniture.py` | `furniture/baked_converted/<house>/` |
| 8. Furniture pruning (per model) | `pup/make_lit_asset.py`, `pup/make_pup_scene.py`, `pup/prune_asset.sh`, `pup/ply_to_npz.py` | `furniture/pruned/<jid>.npz` |
| 9. Furniture colors on the pruned models | `bake_furniture.py` | `furniture/baked/<house>/` |
| 10. Composition | `compose_scene.py` | `compose/<house>/` |

Steps 1-7 are `build_house.sh scene`, step 8 is `build_assets.sh`, steps 9-10 are `build_house.sh
compose`. What each step does and the checkpoint format are in
[`data_construction/README.md`](data_construction/README.md).

</details>

## Training

Both stages start from the GaussianGPT 3D-FRONT weights (`vqvae_vfront.ckpt`, `gpt_vfront.ckpt`, see the
[GaussianGPT checkpoints](https://github.com/nicolasvonluetzow/GaussianGPT#checkpoints)). Outputs go to
`experiment.log_dir` (`logs/` by default); multiple GPUs are used automatically.

**1. VQ-VAE with the attribute loss**

```bash
python train_ae.py data=unigs_houses \
    data.data_path=$OUT_ROOT/compose \
    data.transforms_path=$OUT_ROOT/rend_full data.img_path=$OUT_ROOT/rend_full \
    experiment.checkpoint_path=vqvae_vfront.ckpt experiment.continue_mode=weights_only \
    training.losses.attr_weight=3.0 experiment.name=vqvae_unigs
```

`attr_weight=0.0` (the default) gives GaussianGPT's objective.

**2. Tokenization** (8 rotation/reflection variants per house)

```bash
python tokenize_dataset.py data=unigs_houses \
    data.data_path=$OUT_ROOT/compose \
    data.transforms_path=$OUT_ROOT/rend_full data.img_path=$OUT_ROOT/rend_full \
    experiment.checkpoint_path=<vqvae_unigs.ckpt> \
    training.tokenization.output_dir=<tokens_dir> \
    training.tokenization.generate_augmented_samples=true
```

**3. Per-latent category labels**

```bash
python -m scripts.build_slot_labels --houses-file houses.txt \
    --tokens-root <tokens_dir> --gauss-root $OUT_ROOT/compose --out <slot_labels_dir>
```

Each latent cell takes the majority class of its Gaussians, after the variant's rotation and flip. A
table that disagrees with its token file by more than 5% is not written, and that variant trains without
category labels.

**4. GPT with the category head**

```bash
python train_gpt.py data=tokenized_unigs model=gpt_semantic \
    data.data_path=<tokens_dir> data.vqvae_path=<vqvae_unigs.ckpt> \
    data.slot_labels_path=<slot_labels_dir> \
    experiment.checkpoint_path=gpt_vfront.ckpt experiment.continue_mode=weights_only \
    experiment.name=gpt_unigs
```

The GaussianGPT weights load with `strict=False` and the head starts fresh. The category loss is weighted
by `training.semantic_loss_weight`, and the classes in `ignore_class_ids` of `conf/semantic_classes.json`
are left out; `training.semantic_freeze_gpt=true` trains only the head. `data.vqvae_path` must be the
VQ-VAE that wrote the tokens.

## Checkpoints

The pre-trained weights are on Hugging Face: [Ares788/UniGaussianGPT](https://huggingface.co/Ares788/UniGaussianGPT), packed in one zip.

```bash
mkdir -p checkpoints && cd checkpoints
wget https://huggingface.co/Ares788/UniGaussianGPT/resolve/main/UniGaussianGPT_checkpoints.zip
# or: hf download Ares788/UniGaussianGPT UniGaussianGPT_checkpoints.zip --local-dir .
unzip UniGaussianGPT_checkpoints.zip && cd ..
```

| File | Description |
| --- | --- |
| `checkpoints/vqvae_unigs.ckpt` | VQ-VAE fine-tuned on the composed scenes with the attribute loss |
| `checkpoints/gpt_unigs.ckpt` | GPT with the category head, trained on the tokens of `vqvae_unigs.ckpt` |

Always use the two together: the GPT's tokens only decode correctly with this VQ-VAE.

## Usage

All entry points are GaussianGPT's. With a category head, every decoded scene (`.pt`) also carries
`semantic`, one class id per Gaussian (indexing `labels` in `conf/semantic_classes.json`).

**Generate** new scenes with their categories:

```bash
python generate_chunks.py checkpoint=checkpoints/gpt_unigs.ckpt \
    vqvae_checkpoint=checkpoints/vqvae_unigs.ckpt \
    num_samples=4 temperature=0.9 top_p=0.9 store_samples=true output_dir=outputs/generate
# -> outputs/generate/samples/sample_*.pt
```

**Complete and label** existing scenes. Encode them first with the VQ-VAE (scenes in the format of
[Building the composable scenes](#building-the-composable-scenes), house ids in `my_houses.txt`), then
let the GPT write the missing half:

```bash
python tokenize_dataset.py data=unigs_houses \
    data.data_path=$OUT_ROOT/compose \
    data.transforms_path=$OUT_ROOT/rend_full data.img_path=$OUT_ROOT/rend_full \
    data.train_split=my_houses.txt data.val_split=my_houses.txt \
    experiment.checkpoint_path=checkpoints/vqvae_unigs.ckpt \
    training.tokenization.output_dir=outputs/tokens

python complete_chunks.py checkpoint=checkpoints/gpt_unigs.ckpt \
    vqvae_checkpoint=checkpoints/vqvae_unigs.ckpt \
    data=tokenized_unigs data.data_path=outputs/tokens \
    data.vqvae_path=checkpoints/vqvae_unigs.ckpt data.slot_labels_path=null \
    data.load_augmented_tokens=false \
    data.train_split=my_houses.txt data.val_split=my_houses.txt \
    prompt_mode=spatial_half_x num_completions=4 output_dir=outputs/complete
# -> outputs/complete/samples/shard_*/sample_*_{gt,partial,completion_*}.pt
```

**Render** a scene in RGB or in class colors:

```bash
python render_topdown.py --input outputs/generate/samples/sample_0000.pt \
    --quantile 75 --color-by semantic
python render_orbit_batch.py --input outputs/generate/samples \
    --output-dir outputs/renders --color-by semantic
```

- **Completion.** The given half (`*_partial.pt`), the encoded input (`*_gt.pt`) and every completion
  (`*_completion_*.pt`) carry categories; those of `*_gt.pt` are the model's labels for the existing
  scene, i.e. semantic understanding without generation. `prompt_mode=spatial_quarter_x` gives the model
  a quarter instead of a half, `decode_scenes=gt_only` skips decoding the completions, and
  `feature_temperature` / `feature_top_k` / `feature_top_p` sample feature tokens with their own settings.
- **Large scenes.** `generate_scene.py` and `decode_scene.py` work as in GaussianGPT; tiled scenes are
  decoded without categories.
- **Export.** `scripts/convert_pt_to_ply.py` converts a payload to an INRIA-style `.ply`.

## Citation

```bibtex
@article{xie2026unigaussiangpt,
  title   = {UniGaussianGPT: Unified Autoregressive Understanding and Generation of Composable 3D Gaussian Scenes},
  author  = {Xie, Yuchen and Wang, Weijie and Gao, Zihui and Cao, Qihang and
             Guo, Jinghao and Chen, Donny Y. and Bian, Jia-Wang},
  journal = {arXiv preprint arXiv:2612.07585},
  year    = {2026}
}
```

## Acknowledgements

UniGaussianGPT builds on [GaussianGPT](https://github.com/nicolasvonluetzow/GaussianGPT), together with
[gsplat](https://github.com/nerfstudio-project/gsplat),
[MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine),
[Flash-Attention](https://github.com/Dao-AILab/flash-attention),
[vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch),
[nanochat](https://github.com/karpathy/nanochat),
[BlenderProc](https://github.com/DLR-RM/BlenderProc) and
[PUP 3D-GS](https://github.com/andyhtet/gaussian-splatting-pup), and on the
[3D-FRONT and 3D-FUTURE](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset) datasets.
We thank the authors for releasing their work.

## License

This project is released under the [MIT License](LICENSE), as is GaussianGPT. The PUP 3D-GS patches in
`data_construction/pup/` modify a code base with its own license, and 3D-FRONT / 3D-FUTURE have their own
terms of use.
