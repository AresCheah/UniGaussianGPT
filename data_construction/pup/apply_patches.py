"""Apply our three changes to a checkout of PUP 3D-GS.

    git clone https://github.com/andyhtet/gaussian-splatting-pup.git
    cd gaussian-splatting-pup && git checkout aacf01604481422fe4830e03b27a61c50b88255d
    python data_construction/pup/apply_patches.py --pup-dir <path to the checkout>

1. scene/gaussian_model.py, prune_gaussians: voxel-stratified pruning (active when the
   environment variable PRUNE_VOXEL_M > 0). Gaussians are ranked within their voxel and
   survivors are taken from every voxel in turn, instead of by a global score, which would
   concentrate survivors on silhouettes and hollow out flat regions.
2. prune_finetune.py: after every optimiser step, scales are clamped to SCALE_CAP_M (the
   tokenizer's 5 cm limit) when that variable is set.
3. scene/gaussian_model.py, load_ply / prune_points / save_ply: every surviving Gaussian keeps
   the row index of its source Gaussian, written as src_idx.npy beside each saved ply.
4. prune_finetune.py: a --first_iter option overriding the start iteration parsed from the
   --start_pointcloud path, so the second round (started from an iteration_35000 ply) runs
   the same 30,001-35,000 prune + fine-tune schedule as the first.

Each edit is anchored on the upstream source text and asserted, so a different PUP revision
fails loudly instead of being patched silently. Re-running on a patched checkout is a no-op.
"""
import argparse
import os

MARK = "UniGaussianGPT patch"

PRUNE_OLD = """    def prune_gaussians(self, percent, import_score: list):
        sorted_tensor, _ = torch.sort(import_score, dim=0)
        index_nth_percentile = int(percent * (sorted_tensor.shape[0] - 1))
        value_nth_percentile = sorted_tensor[index_nth_percentile]
        prune_mask = (import_score <= value_nth_percentile).squeeze()
        self.prune_points(prune_mask)"""
PRUNE_NEW = """    def prune_gaussians(self, percent, import_score: list):
        vox = float(os.environ.get("PRUNE_VOXEL_M", "0") or 0)
        if vox > 0:
            # (UniGaussianGPT patch) voxel-stratified pruning: rank within each voxel and
            # take rank 0 everywhere first, so survivors stay spread over the lattice.
            score = import_score.squeeze().float()
            keep_n = int(round((1.0 - percent) * score.shape[0]))
            keep_n = max(keep_n, 1)
            key = torch.floor(self.get_xyz.detach() / vox).long()
            key = key - key.min(dim=0).values
            span = key.max(dim=0).values + 1
            flat = (key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2]
            order = torch.argsort(score, descending=True)
            fs = flat[order]
            srt = torch.argsort(fs, stable=True)
            grouped = order[srt]                      # by voxel, best first inside each voxel
            gf = fs[srt]
            first = torch.ones_like(gf, dtype=torch.bool)
            first[1:] = gf[1:] != gf[:-1]
            start = torch.cumsum(first.long(), 0) - 1
            pos = torch.arange(gf.shape[0], device=gf.device)
            rank = pos - torch.zeros_like(pos).scatter_reduce(
                0, start, pos, reduce="amin", include_self=False)[start]
            pick = torch.argsort(rank * (2 ** 20) - score[grouped].argsort().argsort())
            keep_idx = grouped[pick[:keep_n]]
            prune_mask = torch.ones_like(score, dtype=torch.bool)
            prune_mask[keep_idx] = False
            self.prune_points(prune_mask)
            return
        sorted_tensor, _ = torch.sort(import_score, dim=0)
        index_nth_percentile = int(percent * (sorted_tensor.shape[0] - 1))
        value_nth_percentile = sorted_tensor[index_nth_percentile]
        prune_mask = (import_score <= value_nth_percentile).squeeze()
        self.prune_points(prune_mask)"""

LOAD_ANCHOR = "        self.active_sh_degree = self.max_sh_degree\n"
LOAD_ADD = """
        # (UniGaussianGPT patch) source-row mapping, restored from a previous round if present
        side = os.path.join(os.path.dirname(path), "src_idx.npy")
        if os.path.exists(side):
            self._src_idx = torch.tensor(np.load(side), dtype=torch.long, device="cuda")
        else:
            self._src_idx = torch.arange(xyz.shape[0], dtype=torch.long, device="cuda")
"""
PRUNE_ANCHOR = "        self.max_radii2D = self.max_radii2D[valid_points_mask]\n"
PRUNE_ADD = """
        if getattr(self, "_src_idx", None) is not None:  # (UniGaussianGPT patch)
            self._src_idx = self._src_idx[valid_points_mask]
"""
SAVE_ANCHOR = "        PlyData([el]).write(path)\n"
SAVE_ADD = """
        if getattr(self, "_src_idx", None) is not None:  # (UniGaussianGPT patch)
            np.save(os.path.join(os.path.dirname(path), "src_idx.npy"),
                    self._src_idx.detach().cpu().numpy().astype(np.int64))
"""

STEP_OLD = """            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)"""
STEP_NEW = """            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                # (UniGaussianGPT patch) keep every Gaussian inside the tokenizer's format:
                # scale = 2 * voxel * sigmoid(.) tops out at 5 cm.
                _cap = float(os.environ.get("SCALE_CAP_M", "0") or 0)
                if _cap > 0:
                    with torch.no_grad():
                        gaussians._scaling.clamp_(max=math.log(_cap))"""

ARG_ANCHOR = '    parser.add_argument("--start_pointcloud", type=str, default=None)\n'
ARG_ADD = ('    parser.add_argument("--first_iter", type=int, default=None)'
           '  # (UniGaussianGPT patch)\n')
ITER_ANCHOR = "        first_iter = int(args.start_pointcloud.split('/')[-2].split('_')[-1]) \n"
ITER_ADD = """        if args.first_iter is not None:  # (UniGaussianGPT patch)
            first_iter = args.first_iter
"""


def _replace_once(s, old, new, what):
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"anchor for {what} found {n} times (expected 1): wrong PUP revision?")
    return s.replace(old, new, 1)


def patch_gaussian_model(path):
    s = open(path).read()
    if MARK in s:
        print(f"already patched: {path}")
        return
    for imp in ("import os\n", "import numpy as np\n"):
        if imp not in s:
            raise SystemExit(f"{path}: expected '{imp.strip()}'")
    s = _replace_once(s, PRUNE_OLD, PRUNE_NEW, "prune_gaussians")
    s = _replace_once(s, LOAD_ANCHOR, LOAD_ANCHOR + LOAD_ADD, "load_ply")
    s = _replace_once(s, PRUNE_ANCHOR, PRUNE_ANCHOR + PRUNE_ADD, "prune_points")
    s = _replace_once(s, SAVE_ANCHOR, SAVE_ANCHOR + SAVE_ADD, "save_ply")
    open(path, "w").write(s)
    print(f"patched: {path}")


def patch_prune_finetune(path):
    s = open(path).read()
    if MARK in s:
        print(f"already patched: {path}")
        return
    s = _replace_once(s, STEP_OLD, STEP_NEW, "optimizer step")
    s = _replace_once(s, ARG_ANCHOR, ARG_ANCHOR + ARG_ADD, "--start_pointcloud argument")
    s = _replace_once(s, ITER_ANCHOR, ITER_ANCHOR + ITER_ADD, "start iteration")
    if "\nimport math\n" not in s:
        s = _replace_once(s, "\nimport os\n", "\nimport os\nimport math\n", "import os")
    open(path, "w").write(s)
    print(f"patched: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pup-dir", required=True, help="checkout of gaussian-splatting-pup")
    args = ap.parse_args()
    patch_gaussian_model(os.path.join(args.pup_dir, "scene", "gaussian_model.py"))
    patch_prune_finetune(os.path.join(args.pup_dir, "prune_finetune.py"))


if __name__ == "__main__":
    main()
