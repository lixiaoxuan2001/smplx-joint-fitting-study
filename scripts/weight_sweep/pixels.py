import sys
import time
from pathlib import Path

import numpy as np
from fisheye import folder, project_np
from grouping import names, out


def get(name, m):
    prev = np.load(out / "temporal" / (name + "_scores.npz"))
    if m == "train":
        return (
            prev["train"],
            prev["train_motion"],
            np.load("inputs/" + name + ".npz")["pred"][:, 1:14],
        )
    if m == "free":
        p = np.concatenate(
            [np.load(f)["pred"] for f in sorted(Path("fits").glob(name + "_*.npz"))]
        )
        return prev["free"], prev["free_motion"], p
    if m in ["t00", "t20"]:
        base = out / ("temporal" if m == "t20" else "shared")
        a = np.load(base / (name + "_scores.npz"))
        return a["scores"], a["motion"], np.load(base / (name + ".npz"))["pred"]
    file = folder / m / (name + "_scores.npz")
    start = time.monotonic()
    while not file.exists():
        if time.monotonic() - start > 420:
            raise TimeoutError(str(file))
        time.sleep(2)
    z = np.load(file)
    return z["scores"], z["motion"], z["pred"]


def process(name, m):
    dest = folder / "eval" / (m + "_" + name + ".npz")
    if dest.exists():
        return
    s, mo, p = get(name, m)
    d = np.load(folder / "targets" / (name + ".npz"))
    v = d["valid"]
    side = d["side"]
    uv = d["uv"]
    assert len(s) == len(p) == len(uv) and p.shape[1:] == (13, 3)
    # Score in float64 using the independent non-differentiable camera audit functions.
    q, fov = project_np(name, p, side)
    e = np.linalg.norm(q - uv, axis=2)
    assert np.isfinite(e[v]).all()
    sums = (e * v).sum(1)
    counts = v.sum(1)
    assert np.all(counts > 0)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        s=s,
        mo=mo,
        px_sum=sums,
        px_count=counts,
        pred_out_fov=int((v & ~fov).sum()),
    )
    tmp.replace(dest)
    print(
        m,
        name,
        s.mean(0).round(4),
        mo.mean(0).round(3),
        round(sums.sum() / counts.sum(), 4),
        flush=True,
    )


if __name__ == "__main__":
    (folder / "eval").mkdir(exist_ok=True)
    for m in sys.argv[1:]:
        for name in names:
            process(name, m)
