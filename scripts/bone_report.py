"""汇总骨长与分层 IK 实验，仅写入公开级统计。原始数据保留在实验目录。"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

names = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
stages = ["bone", "no_bone", "flat", "tight", "guard"]
sets = {n: [n] for n in names}
sets.update({"identified": names[:4], "all": names})


def write(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def summarize(methods, folder):
    folder.mkdir(exist_ok=True)
    stats = {}
    motion = {}
    checks = {}
    groups = []
    pid = {}
    for n in names:
        pid[n] = np.load(f"shared_temporal/{n}_index.npz")["pid"]
        ref = np.load(f"scores/{n}.npz")["s"][:, 3:6]
        stats["free", n] = ref
        a = np.load(f"shared_temporal/temporal/{n}_scores.npz")
        motion["free", n] = a["free_motion"][:, 1]
        assert np.max(abs(a["free"] - ref)) < 0.005
        a = np.load(f"shared_temporal/shared/{n}_scores.npz")
        stats["shared", n] = a["scores"]
        motion["shared", n] = a["motion"][:, 1]
        for m in methods:
            with np.load(f"{m}/{n}_scores.npz") as z:
                s = z["s"]
                mo = z["mo"][:, 1]
                item = json.loads(str(z["checks"]))
                item["mean_abs_length_residual_mm"] = float(z["bone_err"].mean())
            assert s.shape == ref.shape and mo.shape == motion["free", n].shape
            assert item["max_beta_range"] == 0 and item["max_fk_mm"] < 0.005
            stats[m, n] = s
            motion[m, n] = mo
            with np.load(f"{m}/{n}.npz") as param:
                b = param["shared_beta"]
                dr = np.degrees(param["rot_delta"])
                assert np.array_equal(param["betas"], b[pid[n]])
                assert np.isfinite(dr).all()
                if m == "guard":
                    assert dr.max() < 30.01
                item["max_local_angle_deg"] = float(dr.max())
                item["frames_over_60"] = int((dr.max(1) > 60).sum())
                item["rows"] = len(s)
                item["norm_at_limit"] = int(
                    np.sum(
                        abs(np.linalg.norm(b, axis=1) - float(param["limit"])) < 1e-5
                    )
                )
                if m == "flat":
                    with np.load(f"bone/{n}.npz") as other:
                        assert np.array_equal(b, other["shared_beta"])
                if m == "no_bone":
                    with np.load(f"shared_temporal/shared/{n}.npz") as other:
                        assert np.array_equal(b, other["shared_beta"])
                for group in range(len(b)):
                    mask = pid[n] == group
                    diff = s[mask] - ref[mask]
                    groups.append(
                        dict(
                            method=m,
                            dataset=n,
                            group=int(group),
                            rows=int(mask.sum()),
                            beta_norm=float(np.linalg.norm(b[group])),
                            delta_camera_mm=diff[:, 0].mean(),
                            delta_PA_mm=diff[:, 2].mean(),
                        )
                    )
            checks.setdefault(m, {})[n] = item
    rows = []
    for scope, subset in sets.items():
        ref = np.vstack([stats["free", n] for n in subset])
        if scope == "identified":
            assert len(ref) == 417526
        if scope == "all":
            assert len(ref) == 522248
        for m in ["free", "shared", *methods]:
            a = np.vstack([stats[m, n] for n in subset])
            mo = np.concatenate([motion[m, n] for n in subset])
            diff = a - ref
            row = dict(
                dataset=scope,
                method=m,
                rows=len(a),
                camera_mm=a[:, 0].mean(),
                PA_mm=a[:, 2].mean(),
                hip_mm=a[:, 1].mean(),
                p95_camera_mm=np.percentile(a[:, 0], 95),
                p95_PA_mm=np.percentile(a[:, 2], 95),
                triplets=len(mo),
                acc_error_mm_frame2=mo.mean(),
                delta_camera_mm=diff[:, 0].mean(),
                delta_PA_mm=diff[:, 2].mean(),
                lower_camera_pct=100 * (diff[:, 0] < 0).mean(),
                lower_PA_pct=100 * (diff[:, 2] < 0).mean(),
                both_lower_pct=100 * ((diff[:, 0] < 0) & (diff[:, 2] < 0)).mean(),
            )
            rows.append(row)
            if scope in ("identified", "all"):
                print(
                    scope,
                    m,
                    *(
                        round(row[k], 5)
                        for k in [
                            "PA_mm",
                            "camera_mm",
                            "both_lower_pct",
                            "acc_error_mm_frame2",
                        ]
                    ),
                )
    write(folder / "summary.csv", rows)
    write(folder / "groups.csv", groups)
    (folder / "checks.json").write_text(
        json.dumps(checks, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="*", default=stages)
    p.add_argument("--out", default="report")
    args = p.parse_args()
    summarize(args.methods, Path(args.out))
