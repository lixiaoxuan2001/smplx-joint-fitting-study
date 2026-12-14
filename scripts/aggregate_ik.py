"""从逐行回算得分合并，沿用原训练参数和逐帧 E 的完整模型分数。"""

import csv
import json
from pathlib import Path

import numpy as np

root = Path("ik")
datasets = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
stages = ["A16", "A10", "B", "C", "D"]
scopes = {n: [n] for n in datasets}
scopes.update({"四套有身份分组": datasets[:4], "五套全量": datasets})
labels = ["camera_mm", "hip_mm", "PA_mm"]


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    a = {}
    checks = {}
    for name in datasets:
        with np.load(f"scores/{name}.npz") as old:
            s = old["s"]
            a["train", name] = s[:, :3]
            a["E", name] = s[:, 3:6]
        for method in stages:
            with np.load(root / method / f"{name}_scores.npz") as z:
                scores = z["s"]
                assert scores.shape == s[:, :3].shape and np.isfinite(scores).all()
                a[method, name] = scores
                checks.setdefault(method, {})[name] = dict(
                    steps=z["steps"].tolist(),
                    max_fk_mm=float(z["fk_mm"]),
                    max_PA_diff_mm=float(z["pa_mm"]),
                )
    rows = []
    paired = []
    for group, ns in scopes.items():
        prev = ref = None
        for method in ["train", *stages, "E"]:
            v = np.concatenate([a[method, n] for n in ns])
            if group == "五套全量":
                assert len(v) == 522248
            row = dict(method=method, dataset=group, rows=len(v))
            for prefix, vec in [
                ("", v.mean(0)),
                ("median_", np.median(v, 0)),
                ("p95_", np.percentile(v, 95, axis=0)),
            ]:
                row.update(
                    {prefix + k: round(value, 8) for k, value in zip(labels, vec)}
                )
            rows.append(row)
            if prev is not None:
                delta = v - prev
                d = dict(method=method, reference=ref, dataset=group, rows=len(v))
                for j, k in enumerate(labels):
                    d["delta_" + k] = round(delta[:, j].mean(), 8)
                    d["lower_pct_" + k.removesuffix("_mm")] = round(
                        100 * (delta[:, j] < 0).mean(), 6
                    )
                paired.append(d)
            if method != "train":
                prev, ref = v, method
    dump(root / "summary.csv", rows)
    dump(root / "paired.csv", paired)
    (root / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    for row in rows:
        if row["dataset"] == "五套全量":
            print(row["method"], *[row[k] for k in labels])


if __name__ == "__main__":
    main()
