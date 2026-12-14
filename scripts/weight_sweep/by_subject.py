import csv
import sys
from pathlib import Path

import numpy as np
from grouping import out

names = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
folder = Path("weight_sweep")
tests = [
    ("t02", "t00"),
    ("t05", "t00"),
    ("t05", "t02"),
    ("t05uv05", "t05"),
    ("t05uv20", "t05"),
    ("t02uv05", "t02"),
]


def values(m, n):
    s = np.load(folder / "eval" / f"{m}_{n}.npz")
    return np.column_stack([s["s"], s["px_sum"] / s["px_count"]])


rows = []
for m, b in tests:
    if not all((folder / "eval" / f"{m}_{n}.npz").exists() for n in names):
        continue
    grouped = []
    for n in names:
        d = values(m, n) - values(b, n)
        q = np.load(out / (n + "_index.npz"))
        pid = q["pid"]
        for p in np.unique(pid):
            v = d[pid == p].mean(0)
            if n != "EgoFishBody":
                grouped.append(v)
            rows.append([m, b, n, int(p), int((pid == p).sum()), *v])
    print(
        m,
        "vs",
        b,
        "avg by person",
        len(grouped),
        np.round(np.mean(grouped, 0), 4),
        "# improved",
        (np.array(grouped) < 0).sum(0),
    )
if len(sys.argv) == 1:
    assert len(rows) == 24 * len(tests)
    with open(folder / "by_subject.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "reference",
                "set",
                "group_id",
                "n",
                "delta_camera_mm",
                "delta_hip_mm",
                "delta_PA_mm",
                "delta_px_frame_mean",
            ]
        )
        w.writerows(rows)
