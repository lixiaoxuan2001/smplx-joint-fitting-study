"""从原始 CSV 重画研究报告。默认生成 SVG，--export 另存印刷版 PDF 和 2 倍 PNG。"""

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
WIDTH = 1200
NAVY = "#122942"
INK = "#1a3248"
MUTED = "#4d6378"
LINE = "#d3dfe7"
BLUE = "#2759b2"
GREEN = "#00755b"
ORANGE = "#a94712"
PALE = "#e6f6ef"
ICE = "#edf4ff"
GRAY = "#f1f5f8"
PAPER = "#ffffff"
FONT = "Heiti SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif"
LATIN = "Arial, Liberation Sans, sans-serif"
KEYS = ("PA_mm", "camera_mm")
TITLES = ("PA-MPJPE", "相机 MPJPE")


def load():
    data = {}
    for group in ("bone_ik", "ik"):
        with (ROOT / "results" / group / "summary.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                label = row["method"]
                if group == "ik" and label != "A16":
                    continue
                scope = {"五套全量": "all"}.get(row["dataset"], row["dataset"])
                data[scope, label] = row
    return data


def value(method, key, scope="all"):
    return float(DATA[scope, method][key])


class Figure:
    def __init__(self, height, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img"><title>{escape(title)}</title>'
        ]
        self.box(0, 0, WIDTH, height, PAPER)

    def box(self, x, y, w, h, c, r=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def text(self, x, y, s, size=21, c=INK, anchor="start", bold=False, latin=False):
        font = LATIN if latin else FONT
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" font-family="{font}" fill="{c}">{escape(str(s))}</text>'
        )

    def line(self, x, y, x1, y1, c=LINE, w=2):
        self.parts.append(
            f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, r, c):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def arrow(self, x, y, y1):
        self.line(x, y, x, y1, MUTED, 2)
        self.line(x - 6, y1 - 6, x, y1, MUTED, 2)
        self.line(x + 6, y1 - 6, x, y1, MUTED, 2)

    def save(self, name, export):
        svg = "\n".join([*self.parts, "</svg>"]) + "\n"
        base = FIG / name
        base.with_suffix(".svg").write_text(svg, encoding="utf-8")
        if export:
            import cairosvg

            cairosvg.svg2png(
                bytestring=svg.encode(), scale=2, write_to=str(base.with_suffix(".png"))
            )
            cairosvg.svg2pdf(
                bytestring=svg.encode(), write_to=str(base.with_suffix(".pdf"))
            )


def results(export):
    f = Figure(282, "逐帧 E 与分层 IK 的两项关节误差，全量记录，单位毫米")
    f.line(600, 30, 600, 254)
    for j, key in enumerate(KEYS):
        x = 40 + 600 * j
        before, after = (value(m, key) for m in ("free", "bone"))
        f.text(x, 52, TITLES[j] + "  (mm)", 27, NAVY, bold=True)
        f.text(
            x + 511,
            52,
            f"下降 {(1 - after / before) * 100:.2f}%",
            25,
            GREEN,
            "end",
            True,
        )
        for tick in (0, 5, 10, 15, 20):
            u = x + 119 + tick * 19.2
            f.line(u, 80, u, 214, LINE, 1.2)
            f.text(u, 246, tick, 19, MUTED, "middle", latin=True)
        for i, (v, lab, c) in enumerate(
            [(before, "逐帧 E", BLUE), (after, "分层 IK", GREEN)]
        ):
            y = 113 + 68 * i
            f.text(x, y + 8, lab, 23, c, bold=True)
            w = v * 19.2
            f.box(x + 119, y - 16, w, 32, c, 3)
            f.text(x + 130 + w, y + 8, f"{v:.3f}", 23, c, bold=True, latin=True)
    f.save("results_comparison", export)


def skeleton(f, x, y, style):
    # 示意图只画本实验可见的 13 个关节。
    points = [
        (0, 0),
        (-24, 9),
        (24, 9),
        (-39, 36),
        (39, 36),
        (-54, 58),
        (54, 58),
        (-15, 52),
        (15, 52),
        (-17, 88),
        (17, 88),
        (-21, 125),
        (21, 125),
    ]
    edges = [
        (0, 1),
        (0, 2),
        (1, 7),
        (2, 8),
        (1, 3),
        (2, 4),
        (3, 5),
        (4, 6),
        (7, 8),
        (7, 9),
        (8, 10),
        (9, 11),
        (10, 12),
    ]
    palette = [MUTED, BLUE, GREEN]
    for i, (a, b) in enumerate(edges):
        c = (
            palette[style]
            if (style == 0 or (style == 1 and i < 4) or (style == 2 and i >= 4))
            else "#b7c5cf"
        )
        x1, y1 = points[a]
        x2, y2 = points[b]
        f.line(x + x1, y + y1, x + x2, y + y2, c, 4)
    for i, (dx, dy) in enumerate(points):
        c = palette[style]
        if style == 1 and i not in (0, 1, 2, 7, 8):
            c = "#94a6b8"
        if style == 2 and i == 0:
            c = "#94a6b8"
        f.dot(x + dx, y + dy, 5.5, c)
        f.dot(x + dx, y + dy, 2, PAPER)


def pipeline(export):
    f = Figure(1138, "A16 默认 IK、E 逐帧拟合和分层 IK 的输入、变量、更新和回算")
    f.box(28, 18, 1144, 72, NAVY, 12)
    f.text(
        600,
        63,
        "相机坐标系下的 13 个 3D 关节  ·  SMPL-X Neutral  ·  每条记录独立评分",
        26,
        PAPER,
        "middle",
        True,
    )
    cols = [
        (
            "A16",
            "默认 IK",
            "A16",
            MUTED,
            GRAY,
            ["单帧输入", "朝向、平移为零", "16 维 β 从零开始"],
            [
                ("联合优化", "全局朝向、平移、β", "32 维 VPoser 姿态编码"),
                ("米制 Smooth L1", "转折点 1 m，整批取均值", "姿态与体型先验按批求和"),
                ("Adam · 统一学习率", "所有参数均为 0.001", "本次各批均跑满 100 步"),
            ],
        ),
        (
            "E",
            "逐帧独立拟合",
            "free",
            BLUE,
            ICE,
            ["单帧输入", "躯干 SVD 定朝向", "双髋中点定平移"],
            [
                ("联合优化", "全局朝向、平移、10 维 β", "32 维 VPoser 姿态编码"),
                (
                    "毫米制 Smooth L1",
                    "转折点 30 mm，逐帧取均值",
                    "跨帧求和，保留两项先验",
                ),
                (
                    "Adam · 分参数学习率",
                    "朝向 0.04，平移 0.015",
                    "β 0.05，姿态 0.08，共 300 步",
                ),
            ],
        ),
        (
            "Ours",
            "骨长约束与分层 IK",
            "bone",
            GREEN,
            PALE,
            ["同人多帧输入", "从共享拟合 T00 启动", "取 9 个长度的中位数"],
            [
                (
                    "先拟合体型，再冻结 β",
                    "骨长残差、躯干跨度和先验",
                    "每组只保留一套 10 维 β",
                ),
                (
                    "直接优化关节旋转",
                    "局部旋转以 T00 为软约束",
                    "每帧更新全局朝向和平移",
                ),
                (
                    "解析雅可比 · 阻尼最小二乘",
                    "躯干与锁骨 4 步，四肢 4 步",
                    "最后全身联合更新 10 步",
                ),
            ],
        ),
    ]
    for i, (tag, title, m, color, tint, init, blocks) in enumerate(cols):
        x = 28 + 386 * i
        mid = x + 186
        f.arrow(mid, 92, 117)
        f.box(x, 124, 372, 62, color, 10)
        f.text(mid, 163, tag + "   " + title, 24, PAPER, "middle", True)
        f.box(x, 198, 372, 166, tint, 10)
        skeleton(f, x + 82, 218, i)
        for k, lab in enumerate(init):
            f.text(
                x + 148, 249 + k * 36, lab, 22 if k == 0 else 19, INK, "start", k == 0
            )
        for k, (heading, first, second) in enumerate(blocks):
            y = 397 + k * 157
            f.arrow(mid, y - 29, y - 6)
            f.box(x, y, 372, 124, tint, 10)
            f.text(mid, y + 35, heading, 23, color, "middle", True)
            f.text(mid, y + 72, first, 21, INK, "middle")
            f.text(mid, y + 103, second, 21, INK, "middle")
        f.arrow(mid, 839, 865)
    f.box(28, 872, 1144, 67, GRAY, 10)
    f.text(
        600,
        914,
        "输出体型、姿态、朝向和平移   →   完整 SMPL-X 回算   →   对同一组 13 点计算残差",
        23,
        NAVY,
        "middle",
        True,
    )
    for i, (_, _, m, color, tint, _, _) in enumerate(cols):
        x = 28 + i * 386
        f.arrow(x + 186, 941, 965)
        f.box(x, 972, 372, 116, tint, 10)
        for j, key in enumerate(KEYS):
            y = 1016 + j * 45
            f.text(x + 18, y, TITLES[j], 21, INK)
            f.text(x + 354, y, f"{value(m, key):.3f} mm", 25, color, "end", True, True)
    f.text(
        600,
        1122,
        "橙色标出优化变量的改变。三列是独立对照，T00 为无时序损失的共享体型初始解。",
        19,
        MUTED,
        "middle",
    )
    f.box(800, 398, 6, 122, ORANGE, 3)
    f.box(800, 555, 6, 122, ORANGE, 3)
    f.save("pipeline_comparison", export)


def comparisons(export, ablation):
    rows = (
        [
            ("free", "逐帧 E"),
            ("shared", "共享 T00"),
            ("no_bone", "沿用旧体型"),
            ("bone", "分层 IK"),
            ("flat", "全身联合 IK"),
            ("tight", "收紧体型"),
            ("guard", "再限旋转"),
        ]
        if ablation
        else [
            (n, n)
            for n in [
                "EgoPW",
                "SceneEgo",
                "EgoWholeBody",
                "UnrealEgo-RW",
                "EgoFishBody",
            ]
        ]
    )
    height = 148 + len(rows) * 58
    f = Figure(height, "同一组 13 关节的平均误差，越小越好")
    f.text(30, 43, "消融与约束" if ablation else "分数据集误差", 25, NAVY, bold=True)
    if not ablation:
        f.dot(831, 35, 8, BLUE)
        f.text(852, 43, "逐帧 E", 21, BLUE)
        f.dot(999, 35, 8, GREEN)
        f.text(1020, 43, "分层 IK", 21, GREEN)
    else:
        f.text(1162, 43, "绿色为主方案  ·  两列均从 0 开始", 20, MUTED, "end")
    for k, title in enumerate(TITLES):
        f.text(215 + 488 * k, 90, title + "  (mm)", 22, INK, bold=True)
    f.line(30, 105, 1168, 105)
    for i, (model, label) in enumerate(rows):
        y = 140 + i * 58
        selected = ablation and model == "bone"
        if selected:
            f.box(20, y - 27, 1160, 54, PALE, 6)
        f.text(30, y + 7, label, 21, GREEN if selected else INK, bold=selected)
        for k, key in enumerate(KEYS):
            x = 215 + k * 488
            if ablation:
                v = value(model, key)
                c = GREEN if selected else BLUE if model == "free" else MUTED
                f.box(x, y - 10, v * 19, 20, c, 3)
                f.text(
                    x + v * 19 + 12, y + 7, f"{v:.3f}", 21, c, bold=selected, latin=True
                )
            else:
                v1 = value("free", key, model)
                v2 = value("bone", key, model)
                f.line(x, y, x + 284, y, LINE, 1.5)
                f.line(x + v2 * 8.75, y, x + v1 * 8.75, y, "#95acb8", 4)
                f.dot(x + v1 * 8.75, y, 8, BLUE)
                f.dot(x + v2 * 8.75, y, 8, GREEN)
                f.text(x + 371, y + 7, f"{v1:.3f}", 20, BLUE, "end", True, True)
                f.text(x + 455, y + 7, f"{v2:.3f}", 20, GREEN, "end", True, True)
    if not ablation:
        f.text(
            30,
            height - 9,
            "每行左侧绿点为分层 IK，右侧蓝点为逐帧 E。两列共用 0 至 32.5 mm 的线性刻度。",
            18,
            MUTED,
        )
    f.save("ablation" if ablation else "dataset_comparison", export)


DATA = load()
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--export", action="store_true", help="使用 CairoSVG 输出 PNG 和 PDF"
    )
    args = p.parse_args()
    FIG.mkdir(exist_ok=True)
    results(args.export)
    pipeline(args.export)
    comparisons(args.export, False)
    comparisons(args.export, True)
