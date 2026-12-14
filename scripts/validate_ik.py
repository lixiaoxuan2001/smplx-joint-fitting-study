"""对全部新拟合参数做完整 SMPL-X 前向，按原行序评价。"""

import argparse
import time

import numpy as np
from baseline import metrics, names, smplx
from compare_ik import BATCH, OUT, STAGES
from repo_alignment import rigid_align
from shared_temporal.validate import forward


def validate(stage, name, model, wait):
    file = OUT / stage / f"{name}_scores.npz"
    if file.exists():
        return
    x = np.load(f"inputs/{name}.npz")["x"][:, 1:14].copy()
    rows = []
    steps = []
    max_fk = max_pa = 0.0
    for start in range(0, len(x), BATCH):
        path = file.parent / f"{name}_{start:06d}.npz"
        t = time.monotonic()
        while not path.exists():
            if time.monotonic() - t > wait:
                raise FileNotFoundError(path)
            time.sleep(2)
        y = x[start : start + BATCH]
        with np.load(path) as z:
            par = {k: z[k] for k in ("root_orient", "pose_body", "betas", "trans")}
            assert par["betas"].shape == (len(y), model.num_betas)
            steps.append(int(z["steps"]))
            pred = forward(par, model)
            assert pred.shape == y.shape
            max_fk = max(max_fk, float(abs(pred - z["pred"]).max()) * 1000)
            assert max_fk < 0.005
        s = np.concatenate(
            [
                metrics(pred[i : i + 4096], y[i : i + 4096])
                for i in range(0, len(y), 4096)
            ]
        )
        assert np.isfinite(s).all()
        for i in np.linspace(0, len(y) - 1, 7, dtype=int):
            a, b = pred[i].astype(float), y[i].astype(float)
            pa = np.linalg.norm(rigid_align(a, b) - b, axis=1).mean() * 1000
            max_pa = max(max_pa, abs(pa - s[i, 2]))
        assert max_pa < 1e-7
        rows.append(s)
    s = np.vstack(rows)
    temp = file.with_suffix(".tmp.npz")
    np.savez(temp, s=s, steps=steps, fk_mm=max_fk, pa_mm=max_pa)
    temp.replace(file)
    print(
        stage,
        name,
        len(s),
        min(steps),
        max(steps),
        s.mean(0).round(5),
        max_fk,
        max_pa,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=0, help="等待并行拟合输出的秒数")
    args = p.parse_args()
    for stage in STAGES:
        m = (
            smplx.SMPLX(
                "SMPLX_NEUTRAL.npz",
                use_pca=False,
                gender="neutral",
                num_betas=16 if stage == "A16" else 10,
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        for n in names:
            validate(stage, n, m, args.wait)
