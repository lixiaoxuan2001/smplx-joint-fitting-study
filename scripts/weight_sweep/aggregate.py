import csv
import json
import sys
from pathlib import Path

import numpy as np
from grouping import out

folder = Path("weight_sweep")
names = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
sets = {k: [k] for k in names}
sets.update({"四套有身份分组": names[:4], "五套全量": names})
methods = [
    "train",
    "free",
    "t00",
    "t02",
    "t05",
    "t10",
    "t20",
    "t05uv05",
    "t05uv20",
    "t02uv05",
]
if len(sys.argv) > 1:
    methods = sys.argv[1:]


def gather(m, n):
    d = np.load(folder / "eval" / f"{m}_{n}.npz")
    return d["s"], d["mo"], d["px_sum"], d["px_count"]


def allrows(m, ns):
    return tuple(np.concatenate(q) for q in zip(*(gather(m, n) for n in ns)))


def calc(arr):
    s, mo, sums, cnt = arr
    return np.array([*s.mean(0), sums.sum() / cnt.sum(), *mo.mean(0)])


def high(n):
    v = np.load(out / "temporal" / (n + "_scores.npz"))["label_motion"][:, 0]
    return v, v >= np.quantile(v, 0.9)


highs = {n: high(n) for n in names}
index = {n: np.load(out / (n + "_index.npz"))["pid"] for n in names}
headers = ["camera_mm", "hip_mm", "PA_mm", "pixel_px", "acc_norm", "acc_err", "speed"]
results = {}
delta = {}
detail = {}
checks = {}
for m in methods:
    results[m] = {}
    delta[m] = {}
    detail[m] = {}
    checks[m] = {}
    if m not in ["train", "free", "t00", "t20"]:
        for n in names:
            z = np.load(folder / m / (n + "_scores.npz"))
            checks[m][n] = dict(fk_mm=float(z["high_mm"]), pa_mm=float(z["pa_mm"]))
    base = "t" + m[1:3] if "uv" in m else "t00"
    if base not in methods:
        base = methods[0]
    for name, ns in sets.items():
        a = allrows(m, ns)
        s, mo, sums, cnt = a
        vals = calc(a)
        results[m][name] = vals.tolist()
        b = allrows(base, ns)
        assert np.array_equal(b[3], cnt)
        assert np.isfinite(vals).all()
        diff = s - b[0]
        pixel_diff = (sums - b[2]) / cnt
        orig, flag = [np.concatenate(q) for q in zip(*(highs[n] for n in ns))]
        assert len(mo) == len(flag)
        detail[m][name] = [
            len(s),
            int(cnt.sum()),
            len(mo),
            *np.percentile(s[:, [0, 2]], [50, 95], axis=0).ravel().tolist(),
            orig[flag].mean(),
            mo[flag, 0].mean(),
            mo[flag, 1].mean(),
        ]
        delta[m][name] = [
            base,
            *(vals - calc(b)).tolist(),
            *100 * (diff < 0).mean(0),
            100 * (pixel_diff < 0).mean(),
        ]
    print(
        m,
        "all",
        np.array(results[m]["五套全量"]).round(5),
        "4",
        np.array(results[m]["四套有身份分组"]).round(5),
        flush=True,
    )
if len(sys.argv) > 1:
    sys.exit()


def write(name, head, content):
    with (folder / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "dataset"] + head)
        for k, row in content.items():
            for n, v in row.items():
                w.writerow([k, n] + [round(q, 7) if type(q) != str else q for q in v])


write("summary.csv", headers, results)
write(
    "diagnostics.csv",
    [
        "rows",
        "valid_2D",
        "triplets",
        "median_camera_mm",
        "median_PA_mm",
        "p95_camera_mm",
        "p95_PA_mm",
        "high_label_acc",
        "high_pred_acc",
        "high_acc_err",
    ],
    detail,
)
write(
    "paired_deltas.csv",
    ["reference"]
    + headers
    + ["lower_camera_pct", "lower_hip_pct", "lower_PA_pct", "lower_pixel_pct"],
    delta,
)
(folder / "checks.json").write_text(json.dumps(checks, indent=2))
for n in sets:
    print(
        n,
        "uv05 & uv20 minus t05",
        np.round(delta["t05uv05"][n][1:5], 4),
        np.round(delta["t05uv20"][n][1:5], 4),
    )
