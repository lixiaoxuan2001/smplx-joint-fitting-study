import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from baseline import ids, loadmodel, metrics, names
from repo_alignment import rigid_align


def verify(name, m):
    data = np.load("inputs/" + name + ".npz")
    target = data["x"]
    ref = data["pred"]
    mask = data["mask"]
    n = len(ref)
    native = np.r_[1, 2, np.setdiff1d(np.where(mask[0] > 0)[0], [1, 2])]
    stats = []
    high = 0
    pa_diff = 0
    for i in range(0, n, 32768):
        path = Path("fits") / f"{name}_{i:06d}.npz"
        start = time.time()
        while not path.exists() or not zipfile.is_zipfile(path):
            assert time.time() - start < 400
            time.sleep(1)
        with np.load(path) as archive:
            f = {
                key: archive[key]
                for key in (
                    "steps",
                    "pred",
                    "root_orient",
                    "pose_body",
                    "betas",
                    "trans",
                )
            }
        assert f["steps"] == 300
        b = len(f["pred"])
        assert b == min(n - i, 32768)
        x = target[i : i + b]
        old = ref[i : i + b]
        new = []
        with torch.inference_mode():
            for j in range(0, b, 512):
                kw = {
                    dst: torch.as_tensor(f[src][j : j + 512], device="cuda")
                    for dst, src in [
                        ("global_orient", "root_orient"),
                        ("body_pose", "pose_body"),
                        ("betas", "betas"),
                        ("transl", "trans"),
                    ]
                }
                z = kw["transl"].new_zeros(len(kw["transl"]), 3)
                y = m(
                    **kw,
                    expression=z.new_zeros(len(z), 10),
                    left_hand_pose=z.new_zeros(len(z), 45),
                    right_hand_pose=z.new_zeros(len(z), 45),
                    jaw_pose=z,
                    leye_pose=z,
                    reye_pose=z,
                    return_verts=False,
                )
                new.append(y.joints[:, ids])
        new = torch.cat(new).cpu().numpy()
        high = max(high, np.abs(new[:, 1:14] - f["pred"]).max().item())
        assert high < 5e-6

        def compare(a, b, j):
            return np.concatenate(
                [
                    metrics(a[t : t + 4096, j], b[t : t + 4096, j])
                    for t in range(0, len(a), 4096)
                ]
            )

        row = []
        for subset in (slice(1, 14), native):
            for a, b2 in [(old, x), (new, x), (new, old)]:
                vals = compare(a, b2, subset)
                row.append(vals)
                for k in np.linspace(0, b - 1, 7, dtype=int):
                    p = a[k, subset].astype(float)
                    q = b2[k, subset].astype(float)
                    pa = np.linalg.norm(rigid_align(p, q) - q, axis=1).mean() * 1000
                    pa_diff = max(pa_diff, abs(pa - vals[k, 2]))
        assert pa_diff < 1e-7
        stats.append(np.hstack(row))
        print(name, i, high, pa_diff, flush=True)
    s = np.vstack(stats)
    assert len(s) == n and np.isfinite(s).all()
    np.savez("scores/" + name + ".npz", s=s, high=high, pa_diff=pa_diff, native=native)


if __name__ == "__main__":
    Path("scores").mkdir(exist_ok=True)
    m = loadmodel()
    for name in sys.argv[1:] or names:
        verify(name, m)
