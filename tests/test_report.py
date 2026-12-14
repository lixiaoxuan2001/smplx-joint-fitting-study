"""仅依赖 Python 标准库，检查公开记录的内部一致性。"""

import csv
import hashlib
import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(name):
    return {
        (d["method"], d["dataset"]): d for d in rows(RESULTS / "weight_sweep" / name)
    }


class ReportTest(unittest.TestCase):
    def test_averages(self):
        info = table("diagnostics.csv")
        metrics = table("summary.csv")
        paired = table("paired_deltas.csv")
        datasets = ["EgoPW", "SceneEgo", "EgoWholeBody", "UnrealEgo-RW", "EgoFishBody"]
        self.assertEqual(len(metrics), 70)
        self.assertEqual(metrics.keys(), paired.keys())
        self.assertEqual(metrics.keys(), info.keys())
        for (method, group), row in metrics.items():
            diff = paired[method, group]
            for key in [
                "PA_mm",
                "camera_mm",
                "hip_mm",
                "pixel_px",
                "acc_norm",
                "acc_err",
                "speed",
            ]:
                a = float(row[key])
                self.assertAlmostEqual(
                    a - float(metrics[diff["reference"], group][key]),
                    float(diff[key]),
                    delta=2e-7,
                )
                if group in datasets:
                    continue
                names = datasets if group == "五套全量" else datasets[:4]
                weight = (
                    "valid_2D"
                    if key == "pixel_px"
                    else "rows"
                    if key.endswith("_mm")
                    else "triplets"
                )
                values = [
                    (float(metrics[method, n][key]), int(info[method, n][weight]))
                    for n in names
                ]
                total = sum(w for _, w in values)
                self.assertEqual(total, int(info[method, group][weight]))
                self.assertAlmostEqual(
                    a, sum(v * w for v, w in values) / total, delta=2e-7
                )
        self.assertEqual(
            [
                int(info["train", "五套全量"][k])
                for k in ["rows", "triplets", "valid_2D"]
            ],
            [522248, 514484, 6784039],
        )
        for row in rows(RESULTS / "summary.csv"):
            if row["joints"] != "common13":
                continue
            group = "五套全量" if row["dataset"] == "全量" else row["dataset"]
            key = {
                "MPJPE_camera": "camera_mm",
                "MPJPE_hip_midpoint": "hip_mm",
                "PA_MPJPE": "PA_mm",
            }[row["metric_mm"]]
            for m, k in [("train", "train_vs_3d"), ("free", "refit_vs_3d")]:
                self.assertAlmostEqual(
                    float(row[k]), float(metrics[m, group][key]), delta=1e-6
                )

    def test_manifest(self):
        entries = rows(ROOT / "provenance/files.csv")
        self.assertEqual(len(entries), 262)
        additions = rows(ROOT / "provenance/ik_files.csv")
        self.assertEqual(len(additions), 160)
        entries.extend(additions)
        bone = rows(ROOT / "provenance/bone_ik_files.csv")
        self.assertEqual(len(bone), 71)
        entries.extend(bone)
        self.assertEqual(len(entries), 493)
        mapping = {r["absolute_path"]: r for r in entries}
        self.assertEqual(len(mapping), len(entries))
        for r in entries:
            self.assertTrue(Path(r["absolute_path"]).is_absolute())
            self.assertRegex(r["sha256"], r"^[a-f0-9]{64}$")
        for p in [*RESULTS.rglob("*"), *(ROOT / "configs").rglob("*")]:
            if not p.is_file():
                continue
            if p.suffix == ".json":
                json.loads(p.read_text())
            if p.name == "controls.json":
                continue
            rel = (
                "camera_audit_20261214/" + p.name
                if p.parent.name == "camera"
                else "fit_audit_20261214/" + str(p.relative_to(RESULTS))
            )
            if p.parent.name == "ik":
                rel = "ik_comparison_20261214/ik/" + p.name
            if p.parent.name == "bone_ik":
                rel = "bone_hier_20261215/report/" + p.name
            match = [v for k, v in mapping.items() if k.endswith("/" + rel)]
            self.assertEqual(len(match), 1, rel)
            self.assertEqual(
                hashlib.sha256(p.read_bytes()).hexdigest(), match[0]["sha256"], rel
            )

    def test_links(self):
        for p in [
            ROOT / "README.md",
            *(ROOT / "docs").glob("*.md"),
            *(ROOT / "experiments").rglob("*.md"),
        ]:
            for ref in re.findall(r"\]\(([^)]+)\)", p.read_text()):
                if not ref.startswith("https://"):
                    target, _, anchor = ref.partition("#")
                    file = p.parent / target
                    self.assertTrue(file.exists(), ref)
                    if anchor.startswith("L"):
                        self.assertRegex(anchor, r"^L[0-9]+(-L[0-9]+)?$")
                        lines = list(map(int, re.findall(r"[0-9]+", anchor)))
                        self.assertTrue(
                            1
                            <= lines[0]
                            <= lines[-1]
                            <= len(file.read_text().splitlines()),
                            ref,
                        )
        for chart in (ROOT / "figures").glob("*.svg"):
            ET.parse(chart)


if __name__ == "__main__":
    unittest.main()
