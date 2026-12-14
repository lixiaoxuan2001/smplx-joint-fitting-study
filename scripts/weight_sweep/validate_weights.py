import sys
from pathlib import Path

import numpy as np
from baseline import loadmodel, metrics
from grouping import names, out
from validate import forward, rigid_align

root = Path("weight_sweep")


def evaluate(name, method, model):
    folder = root / method
    dest = folder / (name + "_scores.npz")
    if dest.exists():
        return
    meta = np.load(out / (name + "_index.npz"))
    perm = meta["perm"]
    c = meta["center"]
    pid = meta["pid"]
    z = np.load(folder / (name + ".npz"))
    assert z["steps"] == 300 and z["lam"] == int(method[1:3]) / 100
    if "uv" in method:
        assert z["uv_weight"] == int(method.split("uv")[1]) / 100
    par = {k: z[k] for k in ("root_orient", "trans", "pose_body", "betas")}
    assert np.array_equal(par["betas"], z["shared_beta"][pid])
    p = forward(par, model)
    high = float(np.abs(p - z["pred"]).max() * 1000)
    assert high < 0.005
    x = np.load("inputs/" + name + ".npz")["x"][:, 1:14].astype(float)
    assert x.shape == p.shape
    score = np.concatenate(
        [metrics(p[i : i + 8192], x[i : i + 8192]) for i in range(0, len(p), 8192)]
    )
    diff = max(
        abs(
            np.linalg.norm(rigid_align(p[k].astype(float), x[k]) - x[k], axis=1).mean()
            * 1000
            - score[k, 2]
        )
        for k in np.linspace(0, len(p) - 1, 50, dtype=int)
    )
    assert np.isfinite(score).all() and diff < 1e-7

    def acc(q):
        a = q[perm].astype(float)
        return (a[c - 1] - 2 * a[c] + a[c + 1]) * 1000

    def length(a):
        return np.linalg.norm(a, axis=2).mean(1)

    a = acc(p)
    motion = np.stack(
        [
            length(a),
            length(a - acc(x)),
            length(p[perm[c + 1]].astype(float) - p[perm[c - 1]]) * 500,
        ],
        1,
    )
    tmp = folder / (name + "_scores.tmp.npz")
    np.savez(tmp, scores=score, motion=motion, high_mm=high, pa_mm=diff, pred=p)
    tmp.replace(dest)
    print(method, name, len(p), score.mean(0), motion.mean(0), high, flush=True)


if __name__ == "__main__":
    m = loadmodel()
    for method in sys.argv[1:]:
        for name in names:
            evaluate(name, method, m)
