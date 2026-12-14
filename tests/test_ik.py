"""复算各数据集加权均值、相邻配置配对差和表格里引用的值。"""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IK = ROOT / "results/ik"
NAMES = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
STAGES = ["A16", "A10", "B", "C", "D"]
METRICS = ["camera_mm", "hip_mm", "PA_mm"]


def read(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def index(path):
    return {(r["method"], r["dataset"]): r for r in read(path)}


class IKTest(unittest.TestCase):
    def test_references(self):
        a = index(IK / "summary.csv")
        prior = index(ROOT / "results/weight_sweep/summary.csv")
        self.assertEqual(len(a), 49)
        for k, v in a.items():
            m, n = k
            if m in ("train", "E"):
                for col in METRICS:
                    self.assertAlmostEqual(
                        float(v[col]),
                        float(prior["free" if m == "E" else "train", n][col]),
                        delta=1e-6,
                    )
        paired = read(IK / "paired.csv")
        self.assertEqual(len(paired), 35)
        steps = STAGES + ["E"]
        for r in paired:
            m, n = r["method"], r["dataset"]
            ref = r["reference"]
            self.assertEqual(ref, steps[steps.index(m) - 1])
            for key in METRICS:
                self.assertAlmostEqual(
                    float(a[m, n][key]) - float(a[ref, n][key]),
                    float(r["delta_" + key]),
                    delta=2e-8,
                )

    def test_rollups(self):
        for filename, keys in [
            ("summary.csv", dict.fromkeys(METRICS, "rows")),
            (
                "diagnostics.csv",
                {
                    "acc_error": "triplets",
                    "pixel_px": "points",
                    "centroid_mm": "rows",
                    "centered_mm": "rows",
                },
            ),
        ]:
            a = index(IK / filename)
            for (m, scope), r in a.items():
                if scope in NAMES:
                    continue
                names = NAMES if scope == "五套全量" else NAMES[:4]
                self.assertEqual(int(r["rows"]), 522248 if len(names) == 5 else 417526)
                for key, w in keys.items():
                    parts = [a[m, n] for n in names]
                    den = sum(int(p[w]) for p in parts)
                    self.assertEqual(den, int(r[w]))
                    self.assertAlmostEqual(
                        float(r[key]),
                        sum(float(p[key]) * int(p[w]) for p in parts) / den,
                        delta=2e-8,
                    )

    def test_documented_values(self):
        a = index(IK / "summary.csv")
        d = index(IK / "diagnostics.csv")
        readme = (ROOT / "README.md").read_text()
        detail = (ROOT / "docs/ik.md").read_text()
        for m in ["train", *STAGES, "E"]:
            r = a[m, "五套全量"]
            values = "|".join(
                f"{float(r[k]):.3f}" for k in ("PA_mm", "camera_mm", "hip_mm")
            )
            for doc in [readme, detail]:
                self.assertIn("|" + values + "|", doc)
        u = d["A16", "五套全量"]
        self.assertIn(
            f"|{float(u['pixel_px']):.3f}|{float(u['acc_error']):.3f}|", readme
        )
        self.assertNotIn("undefined", detail)
        self.assertNotIn("@TOTAL@", detail)

    def test_checks(self):
        checks = json.loads((IK / "checks.json").read_text())
        self.assertEqual(set(checks), set(STAGES))
        for methods in checks.values():
            self.assertEqual(set(methods), set(NAMES))
            for entry in methods.values():
                self.assertLess(entry["max_fk_mm"], 0.005)
                self.assertLess(entry["max_PA_diff_mm"], 1e-7)
                self.assertTrue(all(1 <= s <= 100 for s in entry["steps"]))
        b = read(IK / "batch_check.csv")
        for n in (1, 32, 512, 32768):
            self.assertEqual(
                sum(int(r["rows_scored"]) for r in b if int(r["batch_limit"]) == n), 25
            )
