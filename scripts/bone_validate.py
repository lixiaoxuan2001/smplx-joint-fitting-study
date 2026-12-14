"""用完整 SMPL-X 模型逐帧核验姿态、形状、关节和运动残差。"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from baseline import loadmodel, metrics, names
from bone_ik import lengths
from repo_alignment import rigid_align
from shared_temporal.validate import forward


def motion(p, x, meta):
    order = meta["perm"]
    c = meta["center"]

    def acc(y):
        a = y[order].astype(float)
        return (a[c - 1] - 2 * a[c] + a[c + 1]) * 1000

    a = acc(p)
    return np.column_stack([np.linalg.norm(z, axis=2).mean(1) for z in (a, a - acc(x))])


def validate(folder, name, model):
    file = folder / f"{name}.npz"
    dest = folder / f"{name}_scores.npz"
    if dest.exists():
        return
    start = time.time()
    while not file.exists():
        if time.time() - start > 300:
            raise FileNotFoundError(file)
        time.sleep(1)
    with np.load(file) as z:
        pred = z["pred"]
        beta = z["shared_beta"]
        delta = z["rot_delta"]
        par = {k: z[k] for k in ("root_orient", "pose_body", "betas", "trans")}
        med = z["target_lengths_mm"]
    with np.load("inputs/" + name + ".npz") as f:
        x = f["x"][:, 1:14].copy()
    meta = np.load(f"shared_temporal/{name}_index.npz")
    pid = meta["pid"]
    assert len(pid) == len(x) == len(pred)
    assert np.isfinite(beta).all() and np.array_equal(beta[pid], par["betas"])
    if folder.name != "no_bone":
        assert abs(beta).max() <= 3.000001
        assert (
            np.linalg.norm(beta, axis=1).max()
            <= (4 if folder.name == "tight" else 5) + 1e-5
        )
    p = forward(par, model)
    fk_mm = float(np.max(np.abs(pred - p)) * 1000)
    assert fk_mm < 0.005, fk_mm
    s = np.concatenate(
        [metrics(p[i : i + 4096], x[i : i + 4096]) for i in range(0, len(x), 4096)]
    )
    pa_diff = max(
        abs(
            1000
            * np.linalg.norm(
                rigid_align(p[k].astype(float), x[k].astype(float)) - x[k], axis=1
            ).mean()
            - s[k, 2]
        )
        for k in np.linspace(0, len(x) - 1, 100, dtype=int)
    )
    assert np.isfinite(s).all() and pa_diff < 1e-7
    mo = motion(p, x, meta)
    n = len(beta)
    bone = lengths(p.astype(float)) * 1000
    per_bone_err = np.abs(bone - med[pid]).mean(1)
    record = dict(
        rows=len(x),
        groups=n,
        max_fk_mm=fk_mm,
        max_pa_mm=float(pa_diff),
        max_abs_beta=float(abs(beta).max()),
        max_norm_beta=float(np.linalg.norm(beta, axis=1).max()),
        max_beta_range=float(
            max(np.ptp(par["betas"][pid == i], axis=0).max() for i in range(n))
        ),
        max_bone_range_mm=float(
            max(np.ptp(bone[pid == i], axis=0).max() for i in range(n))
        ),
        p95_angle_deg=float(np.degrees(np.percentile(delta, 95))),
        angle_over_60_pct=float(100 * np.mean(delta > np.pi / 3)),
        rows_angle_over_60_pct=float(100 * np.mean(delta.max(1) > np.pi / 3)),
    )
    assert record["max_beta_range"] == 0 and record["max_bone_range_mm"] < 0.005
    assert np.isfinite(mo).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, s=s, mo=mo, bone_err=per_bone_err, checks=json.dumps(record))
    tmp.replace(dest)
    print(folder, name, s.mean(0), mo.mean(0), record, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("methods", nargs="+")
    m = loadmodel()
    for method in a.parse_args().methods:
        for name in names:
            validate(Path(method), name, m)
