import time
from pathlib import Path

import numpy as np
import torch
from baseline import ids, loadmodel, metrics
from grouping import names, out
from repo_alignment import rigid_align


def forward(par, model):
    vals = []
    with torch.no_grad():
        for i in range(0, len(par["betas"]), 768):
            kw = {
                k: torch.as_tensor(par[k][i : i + 768], device="cuda")
                for k in ["root_orient", "pose_body", "betas", "trans"]
            }
            z = torch.zeros(len(kw["trans"]), 3, device="cuda")
            hands = z.new_zeros(len(z), 45)
            m = model(
                global_orient=kw["root_orient"],
                body_pose=kw["pose_body"],
                betas=kw["betas"],
                transl=kw["trans"],
                jaw_pose=z,
                leye_pose=z,
                reye_pose=z,
                left_hand_pose=hands,
                right_hand_pose=hands,
                expression=z.new_zeros(len(z), 10),
                return_verts=False,
            )
            vals.append(m.joints[:, ids[1:14]].cpu().numpy())
    return np.concatenate(vals)


def check(name, method, model):
    path = out / method / (name + ".npz")
    target = out / method / (name + "_scores.npz")
    if target.exists():
        return
    start = time.time()
    while not path.exists():
        if time.time() - start > 480:
            raise RuntimeError(str(path))
        time.sleep(2)
    q = np.load(out / (name + "_index.npz"))
    perm = q["perm"]
    c = q["center"]
    pid = q["pid"]
    d = np.load("inputs/" + name + ".npz")
    y = d["x"][:, 1:14].astype(float)
    assert (d["mask"][:, 1:14] > 0).all()
    if method == "temporal":
        old = d["pred"][:, 1:14]
        oldscores = np.load("scores/" + name + ".npz")["s"][:, :6]
        f = [np.load(x) for x in sorted(Path("fits").glob(name + "_*.npz"))]
        free = np.concatenate([z["pred"] for z in f])
        assert len(free) == len(old) == len(y)
    f = np.load(path)
    assert f["steps"] == 300 and f["lam"] == (0.2 if method == "temporal" else 0.0)
    par = {k: f[k] for k in ("root_orient", "trans", "pose_body", "betas")}
    assert np.array_equal(par["betas"], f["shared_beta"][pid])
    assert np.isfinite(f["shared_beta"]).all()
    pred = forward(par, model)
    high = float(np.abs(pred - f["pred"]).max() * 1000)
    assert high < 0.005, high

    def run(p):
        scores = np.concatenate(
            [metrics(p[i : i + 8192], y[i : i + 8192]) for i in range(0, len(y), 8192)]
        )
        assert np.isfinite(scores).all()
        return scores

    scores = run(pred)
    check_pa = max(
        abs(
            np.linalg.norm(
                rigid_align(pred[k].astype(float), y[k]) - y[k], axis=1
            ).mean()
            * 1000
            - scores[k, 2]
        )
        for k in np.linspace(0, len(pred) - 1, 80, dtype=int)
    )
    assert check_pa < 1.0e-7

    def acc(p):
        a = p[perm].astype(float)
        return (a[c - 1] - 2 * a[c] + a[c + 1]) * 1000

    ay = acc(y)

    def measure(a):
        return np.linalg.norm(a, axis=2).mean(1)

    def temporal(p):
        a = acc(p)
        v = p[perm[c + 1]].astype(float) - p[perm[c - 1]].astype(float)
        return np.stack([measure(a), measure(a - ay), measure(v) * 500], axis=1)

    extra = {}
    if method == "temporal":
        assert np.max(np.abs(run(old) - oldscores[:, :3])) < 1e-5
        assert np.max(np.abs(run(free) - oldscores[:, 3:6])) < 0.005
        extra = dict(
            train=oldscores[:, :3],
            free=oldscores[:, 3:6],
            train_motion=temporal(old),
            free_motion=temporal(free),
            label_motion=temporal(y),
        )
    temp = out / method / (name + "_scores.tmp.npz")
    np.savez(
        temp,
        scores=scores,
        motion=temporal(pred),
        high_mm=high,
        pa_mm=check_pa,
        **extra,
    )
    temp.replace(target)
    print(method, name, len(scores), scores.mean(0), high, flush=True)


if __name__ == "__main__":
    m = loadmodel()
    for method in ["temporal", "shared"]:
        for name in names:
            check(name, method, m)
