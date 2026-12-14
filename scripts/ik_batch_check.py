"""在同一批抽样记录上直接调用默认 IK_Engine，测试损失对批大小的敏感性。"""

import csv
from pathlib import Path

import numpy as np
import torch
from baseline import metrics, names
from compare_ik import BATCH, OUT, build, run
from shared_temporal.validate import forward


def main():
    torch.manual_seed(20261214)
    rng = np.random.default_rng(20261214)
    fk, engine = build("A16")
    rows = []
    for name in names:
        x = np.load(f"inputs/{name}.npz")["x"][:, 1:14].copy()
        idx = rng.choice(len(x), 512, replace=False)
        count = 5
        sample = x[idx[:count]]
        for n in [1, 32, 512, BATCH]:
            if n == BATCH:
                # 保留完整实验的自然尾批大小。
                pars = {k: [] for k in ("root_orient", "trans", "pose_body", "betas")}
                calls = []
                for i in idx[:count]:
                    f = OUT / "A16" / f"{name}_{i // BATCH * BATCH:06d}.npz"
                    with np.load(f) as archive:
                        for k in pars:
                            pars[k].append(archive[k][i % BATCH])
                        calls.append(int(archive["steps"]))
                pred = forward({k: np.stack(a) for k, a in pars.items()}, fk.m)
            else:
                calls = []
                parts = []
                for start in range(0, count, n):
                    _, par, steps = run("A16", x[idx[start : start + n]], fk, engine)
                    parts.append(forward(par, fk.m))
                    calls.append(steps)
                pred = np.concatenate(parts)[:count]
            scores = metrics(pred, sample)
            assert np.isfinite(scores).all()
            rows.append([name, n, count, min(calls), max(calls), *scores.mean(0)])
            print(rows[-1], flush=True)
    with Path("ik/batch_check.csv").open("w", encoding="utf-8", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "dataset",
                "batch_limit",
                "rows_scored",
                "min_steps",
                "max_steps",
                "camera_mm",
                "hip_mm",
                "PA_mm",
            ]
        )
        w.writerows(rows)


if __name__ == "__main__":
    main()
