"""从已发布 CSV 生成纯 SVG，无需数据或模型。"""

import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = root / "results/weight_sweep"


def read(file):
    with (folder / file).open(encoding="utf-8-sig") as f:
        return {(r["method"], r["dataset"]): r for r in csv.DictReader(f)}


data = read("summary.csv")
delta = read("paired_deltas.csv")
ink, muted, blue, teal, orange = "#112b46", "#465f76", "#2553b8", "#00796b", "#be4819"
items = []


def label(x, y, s, sz=17, color=ink, bold=False, align="start"):
    items.append(
        f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{align}">{s}</text>'
    )


def line(x, y, u, v, c="#d9e3eb", w=1):
    items.append(
        f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
    )


def start(height, title, subtitle):
    items.clear()
    items.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>{title}</title><rect width="1080" height="{height}" fill="#f7fafc" rx="18"/>'
    )
    label(36, 48, title, 27, ink, True)
    label(36, 81, subtitle, 18, muted)


def save(name):
    (root / "figures").mkdir(exist_ok=True)
    (root / "figures" / name).write_text(
        "\n".join(items + ["</svg>"]) + "\n", encoding="utf-8"
    )


start(
    466,
    "共享体型后，时序权重如何影响误差？",
    "五套数据 · 522,248 条记录 · 仅 3D 约束 · 各列独立刻度，数值越低越好",
)
methods = ["t00", "t02", "t05", "t10", "t20"]
label(38, 136, "时序权重", 18, muted, True)
for i, m in enumerate(methods):
    y = 186 + i * 50
    label(42, y, f"{int(m[1:]) / 100:.2f}", 20, ink, True)
    line(35, y + 16, 1045, y + 16)
for j, (metric, title, lo, hi) in enumerate(
    [
        ("camera_mm", "相机 MPJPE · mm", 17.4, 18.35),
        ("PA_mm", "PA-MPJPE · mm", 17.45, 18.03),
        ("acc_err", "二阶误差 · mm/帧²", 6, 10),
    ]
):
    x = 180 + j * 299
    label(x, 136, title, 18, muted, True)
    values = [float(data[m, "五套全量"][metric]) for m in methods]
    for i, v in enumerate(values):
        y = 179 + i * 50
        color = teal if v == min(values) else blue
        line(x, y, x + 157, y, "#cedce8", 3)
        u = x + 157 * (v - lo) / (hi - lo)
        items.append(f'<circle cx="{u}" cy="{y}" r="7" fill="{color}"/>')
        label(x + 256, y + 7, f"{v:.3f}", 20, color, True, "end")
label(
    36,
    439,
    "绿色标出每列最低值。权重 0.02 和 0.05 的 PA-MPJPE 仅相差约 0.011 mm。",
    18,
    teal,
    True,
)
save("temporal.svg")

start(
    535,
    "加入 2D 约束后，哪些数据集受益？",
    "时序权重固定为 0.02 · 2D 权重从 0 增至 0.05 · 左侧表示下降，右侧表示上升",
)
names = [
    "EgoPW",
    "SceneEgo",
    "EgoWholeBody",
    "UnrealEgo-RW",
    "EgoFishBody",
    "四套有身份分组",
    "五套全量",
]
for i, name in enumerate(names):
    label(36, 184 + 46 * i, name, 18, ink, i >= 5)
line(35, 392, 1040, 392)
for j, (key, title, scale) in enumerate(
    [
        ("camera_mm", "Δ 相机 MPJPE · mm", 300),
        ("PA_mm", "Δ PA-MPJPE · mm", 300),
        ("pixel_px", "Δ 重投影 · px", 120),
    ]
):
    x = 300 + 295 * j
    label(x + 24, 134, title, 18, muted, True, "middle")
    line(x, 146, x, 476, "#b1c6d5", 2)
    for i, name in enumerate(names):
        v = float(delta["t02uv05", name][key])
        y = 178 + i * 46
        c = teal if v < 0 else orange
        line(x, y, x + v * scale, y, c, 9)
        label(x + 162, y + 6, f"{v:+.4f}", 17, c, True, "end")
label(
    36,
    511,
    "各数据集的像素误差均下降。EgoFishBody 的 3D 误差上升，改变了五套数据的合计结果。",
    18,
    muted,
)
save("projection.svg")
