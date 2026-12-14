import csv
import json
from pathlib import Path

import numpy as np

names = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
inputs = {}
summary = {}
all_set = {}
centers = {}
for name in names:
    f = np.load("scores/" + name + ".npz")
    s = f["s"].reshape(-1, 2, 3, 3)
    assert np.isfinite(s).all() and (s >= 0).all()
    inputs[name] = {
        "n": len(s),
        "native": f["native"].tolist(),
        "max_fk_abs_diff_mm": 1000 * float(f["high"]),
        "max_pa_abs_diff_mm": float(f["pa_diff"]),
        **json.loads(Path("inputs/" + name + ".json").read_text()),
    }
    src = np.load("inputs/" + name + ".npz")
    assert np.allclose(s[:, 0, 0], src["base"], atol=1e-6)
    d = src["pred"][:, 1:14].astype(float) - src["x"][:, 1:14]
    dc = d.mean(axis=1, keepdims=True)
    centers[name] = [
        np.linalg.norm(dc, axis=2).mean() * 1000,
        np.linalg.norm(d - dc, axis=2).mean() * 1000,
    ]
    all_set[name] = s
all_set["全量"] = np.concatenate(list(all_set.values()))
assert len(all_set["全量"]) == 522248
with open("summary.csv", "w", encoding="utf-8-sig", newline="") as stream:
    w = csv.writer(stream)
    w.writerow(
        [
            "dataset",
            "n",
            "joints",
            "metric_mm",
            "train_vs_3d",
            "refit_vs_3d",
            "delta_refit_minus_train",
            "refit_vs_train",
            "train_median",
            "refit_median",
            "train_p95",
            "refit_p95",
            "refit_lower_pct",
        ]
    )
    for name, s in all_set.items():
        for j, scope in enumerate(["common13", "native"]):
            if name == "全量" and j == 1:
                continue
            for k, metric in enumerate(
                ["MPJPE_camera", "MPJPE_hip_midpoint", "PA_MPJPE"]
            ):
                t, f, p = s[:, j, :, k].T
                w.writerow(
                    [
                        name,
                        len(t),
                        scope,
                        metric,
                        *[
                            round(a, 6)
                            for a in [
                                t.mean(),
                                f.mean(),
                                (f - t).mean(),
                                p.mean(),
                                np.median(t),
                                np.median(f),
                                np.percentile(t, 95),
                                np.percentile(f, 95),
                                100 * (f < t).mean(),
                            ]
                        ],
                    ]
                )
Path("verification.json").write_text(json.dumps(inputs, indent=2))
