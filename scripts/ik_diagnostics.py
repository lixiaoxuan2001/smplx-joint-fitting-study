"""检查默认 IK 的全局位置残差，按原口径算运动和投影指标。"""

from pathlib import Path

import numpy as np
from aggregate_ik import datasets, dump, root, scopes, stages
from weight_sweep.fisheye import project_np


def diagnostics(method, name):
    with np.load(f"inputs/{name}.npz") as inputs:
        y = inputs["x"][:, 1:14].astype(float)
    parts = []
    for file in sorted((root / method).glob(f"{name}_[0-9]*.npz")):
        with np.load(file) as z:
            parts.append((z["pred"], z["trans"], z["betas"]))
    p, t, b = map(np.concatenate, zip(*parts))
    assert len(p) == len(y)
    with np.load(Path("shared_temporal") / f"{name}_index.npz") as index:
        c = index["center"]
        perm = index["perm"]
    with np.load(Path("weight_sweep/targets") / f"{name}.npz") as targets:
        uv, mask, side = (targets[k] for k in ("uv", "valid", "side"))
    q, fov = project_np(name, p, side)
    pixels = np.linalg.norm(q[mask] - uv[mask], axis=1)
    err = p - y
    ordered = err[perm]
    acc = (ordered[c - 1] - 2 * ordered[c] + ordered[c + 1]) * 1000
    return dict(
        rows=len(y),
        points=len(pixels),
        triplets=len(c),
        outside=int((mask & ~fov).sum()),
        pixel_px=pixels.mean(),
        acc_error=np.linalg.norm(acc, axis=2).mean(),
        centroid_mm=np.linalg.norm(err.mean(1), axis=1).mean() * 1000,
        centered_mm=np.linalg.norm(err - err.mean(1, keepdims=True), axis=2).mean()
        * 1000,
        max_abs_trans_mm=float(abs(t).max()) * 1000,
        max_abs_beta=float(abs(b).max()),
    )


def main():
    rows = []
    for method in stages:
        info = {n: diagnostics(method, n) for n in datasets}
        for key, ns in scopes.items():
            r = dict(method=method, dataset=key)
            for col in info[ns[0]]:
                values = [info[n][col] for n in ns]
                if col in ("rows", "points", "triplets", "outside"):
                    r[col] = sum(values)
                elif col.startswith("max_"):
                    r[col] = max(values)
                else:
                    w = {"pixel_px": "points", "acc_error": "triplets"}.get(col, "rows")
                    r[col] = np.average(values, weights=[info[n][w] for n in ns])
                assert np.isfinite(r[col])
            rows.append(r)
        print(rows[-1], flush=True)
    dump(root / "diagnostics.csv", rows)


if __name__ == "__main__":
    main()
