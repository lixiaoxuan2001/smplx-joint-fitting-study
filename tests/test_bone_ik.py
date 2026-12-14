"""从公开的逐数据集与逐组统计核对分层 IK 首页、图表和复现脚本。"""

import csv
import hashlib
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BONE = RESULTS / "bone_ik"
SETS = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
METHODS = ["bone", "no_bone", "flat", "tight", "guard"]
KEYS = ["PA_mm", "camera_mm"]


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summary(folder):
    return {
        (r["method"], r["dataset"]): r for r in read(RESULTS / folder / "summary.csv")
    }


class BoneReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = summary("bone_ik")
        cls.page = (ROOT / "README.md").read_text()

    def test_published_scripts(self):
        matches = 0
        for row in read(ROOT / "provenance/bone_ik_files.csv"):
            rel = row["absolute_path"].split("/bone_hier_20261215/")[1]
            if rel.endswith((".py", ".sh")):
                contents = (ROOT / rel).read_bytes()
                self.assertEqual(len(contents), int(row["bytes"]))
                self.assertEqual(
                    hashlib.sha256(contents).hexdigest(), row["sha256"], rel
                )
                matches += 1
        self.assertEqual(matches, 9)

    def test_rollups(self):
        data = self.data
        self.assertEqual(len(data), 49)
        for m in ["free", "shared", *METHODS]:
            for scope, names in [("all", SETS), ("identified", SETS[:4])]:
                total = data[m, scope]
                parts = [data[m, n] for n in names]
                for key in [
                    *KEYS,
                    "hip_mm",
                    "delta_camera_mm",
                    "delta_PA_mm",
                    "lower_PA_pct",
                    "lower_camera_pct",
                    "both_lower_pct",
                    "acc_error_mm_frame2",
                ]:
                    w = "triplets" if key == "acc_error_mm_frame2" else "rows"
                    count = sum(int(x[w]) for x in parts)
                    self.assertEqual(count, int(total[w]))
                    avg = sum(int(x[w]) * float(x[key]) for x in parts) / count
                    self.assertAlmostEqual(avg, float(total[key]), delta=1e-8)
                for key in KEYS:
                    diff = float(total[key]) - float(data["free", scope][key])
                    self.assertAlmostEqual(diff, float(total["delta_" + key]))
        old = summary("weight_sweep")
        for m, previous in [("free", "free"), ("shared", "t00")]:
            for n in SETS:
                for key in [*KEYS, "hip_mm"]:
                    self.assertAlmostEqual(
                        float(data[m, n][key]), float(old[previous, n][key]), delta=1e-6
                    )

    def test_groups_and_constraints(self):
        checks = json.loads((BONE / "checks.json").read_text())
        groups = read(BONE / "groups.csv")
        self.assertEqual(set(checks), set(METHODS))
        self.assertEqual(len(groups), 24 * len(METHODS))
        for m, items in checks.items():
            self.assertEqual(set(items), set(SETS))
            for name, entry in items.items():
                part = [r for r in groups if r["dataset"] == name and r["method"] == m]
                total = self.data[m, name]
                self.assertEqual(entry["rows"], int(total["rows"]))
                self.assertEqual(entry["groups"], len(part))
                self.assertEqual(entry["rows"], sum(int(g["rows"]) for g in part))
                for key in ("delta_PA_mm", "delta_camera_mm"):
                    diff = sum(int(g["rows"]) * float(g[key]) for g in part)
                    self.assertAlmostEqual(diff / entry["rows"], float(total[key]))
                self.assertEqual(entry["max_beta_range"], 0)
                self.assertLess(entry["max_bone_range_mm"], 0.005)
                self.assertLess(entry["max_fk_mm"], 0.005)
                self.assertLess(entry["max_pa_mm"], 1e-7)
                if m != "no_bone":
                    limit = 4 if m in ("tight", "guard") else 5
                    self.assertLessEqual(entry["max_norm_beta"], limit + 1e-5)
                    self.assertLessEqual(entry["max_abs_beta"], 3.000001)
                if m == "guard":
                    self.assertLess(entry["max_local_angle_deg"], 30.01)
        ids = [g for g in groups if g["method"] == "bone" and g["dataset"] in SETS[:4]]
        self.assertEqual(len({(g["dataset"], g["group"]) for g in ids}), 23)
        self.assertEqual(sum(int(g["rows"]) for g in ids), 417526)
        self.assertEqual(sum(abs(float(g["beta_norm"]) - 5) < 1e-5 for g in ids), 22)
        self.assertTrue(all(float(g["delta_" + k]) < 0 for g in ids for k in KEYS))
        self.assertEqual(
            sum(g["frames_over_60"] for g in checks["bone"].values()), 5544
        )

    def test_home_and_figures(self):
        first, rest = self.page.split("## 2.", 1)
        second = rest.split("## 3.", 1)[0]
        self.assertIn("figures/results_comparison.png", first)
        self.assertIn("figures/pipeline_comparison.png", second)
        a = self.data["free", "all"]
        b = self.data["bone", "all"]
        self.assertIn(f"{int(b['rows']):,}", first)
        self.assertIn(f"{float(b['both_lower_pct']):.2f}%", first)
        for key in KEYS:
            self.assertIn(f"{1 - float(b[key]) / float(a[key]):.2%}", first)
        labels = {}
        for name in (
            "pipeline_comparison",
            "results_comparison",
            "dataset_comparison",
            "ablation",
        ):
            path = ROOT / "figures" / name
            labels[name] = " ".join(
                ET.parse(path.with_suffix(".svg")).getroot().itertext()
            )
            self.assertTrue(
                path.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            )
            self.assertTrue(path.with_suffix(".pdf").read_bytes().startswith(b"%PDF-"))
        ik = summary("ik")
        for row in [ik["train", "五套全量"], ik["A16", "五套全量"], a, b]:
            values = " | ".join(f"{float(row[k]):.3f}" for k in [*KEYS, "hip_mm"])
            self.assertIn(values, first.replace("**", ""))
            if row["method"] != "train":
                for k in KEYS:
                    self.assertIn(
                        f"{float(row[k]):.3f} mm", labels["pipeline_comparison"]
                    )
        for k in KEYS:
            for m in ["free", "shared", *METHODS]:
                value = f"{float(self.data[m, 'all'][k]):.3f}"
                self.assertIn(value, labels["ablation"])
                if m in ("free", "bone"):
                    self.assertIn(value, labels["results_comparison"])
                    for name in SETS:
                        v = f"{float(self.data[m, name][k]):.3f}"
                        self.assertIn(v, labels["dataset_comparison"])
                        self.assertIn(v, self.page)
