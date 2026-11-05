"""Lit version of a converted furniture asset, the input to pruning.

PUP's Fisher scores are computed from renders and depend on colour, so an asset is pruned
in a lit version: the baked colours of its placed instance of median brightness
(bake_furniture.py output of every house that uses the jid), mapped back onto all rows of
the converted asset. Rows the bake dropped take albedo x the lit/albedo ratio of their
nearest baked neighbour.

  python -m data_construction.pup.make_lit_asset --jid <jid> --assets <converted> \\
      --baked-root <baked> --out <lit>/<jid>.npz
"""
import argparse
import glob
import os

import numpy as np

LUMW = np.array([0.299, 0.587, 0.114], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jid", required=True)
    ap.add_argument("--assets", required=True, help="dir of converted <jid>.npz")
    ap.add_argument("--baked-root", required=True,
                    help="root of per-house bakes: <root>/<house>/<jid>__<key>.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stats = []
    for p in sorted(glob.glob(os.path.join(args.baked_root, "*", f"{args.jid}__*.npz"))):
        z = np.load(p)
        stats.append((float((z["rgb"] @ LUMW).mean()), int(z["pos"].shape[0]), p))
    if not stats:
        raise SystemExit(f"no baked instance of {args.jid} under {args.baked_root}")

    A = np.load(os.path.join(args.assets, f"{args.jid}.npz"))
    med = float(np.median([s[0] for s in stats]))
    lum, _, best = min(stats, key=lambda s: (abs(s[0] - med), -s[1]))
    F = np.load(best)

    # baked rows are a subset of the asset rows with identical positions
    key_a = {p.tobytes(): i for i, p in enumerate(np.ascontiguousarray(A["pos"], np.float32))}
    rows, fidx = [], []
    for j, p in enumerate(np.ascontiguousarray(F["pos"], np.float32)):
        i = key_a.get(p.tobytes())
        if i is not None:
            rows.append(i)
            fidx.append(j)
    rows, fidx = np.asarray(rows, np.int64), np.asarray(fidx, np.int64)
    if not len(rows):
        raise SystemExit(f"{best} shares no rows with {args.jid}.npz")
    lit = A["rgb"].copy()
    lit[rows] = F["rgb"][fidx]
    known = np.zeros(A["pos"].shape[0], bool)
    known[rows] = True
    if (~known).any():
        from scipy.spatial import cKDTree
        _, nn = cKDTree(A["pos"][rows]).query(A["pos"][~known], k=1)
        ratio = F["rgb"][fidx[nn]] / np.maximum(A["rgb"][rows[nn]], 1e-3)
        lit[~known] = A["rgb"][~known] * np.clip(ratio, 0.0, 4.0)
    out = dict(pos=A["pos"], quat=A["quat"], scale=A["scale"], opacity=A["opacity"],
               rgb=np.clip(lit, 0.0, 1.0).astype(np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, args.out)
    print(f"LIT_ASSET {args.jid} instances={len(stats)} median_lum={med:.3f} "
          f"chosen={lum:.3f} filled={(~known).mean():.2%}")


if __name__ == "__main__":
    main()
