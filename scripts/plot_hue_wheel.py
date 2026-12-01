"""画「HSV 色相环」示意图，说明红色落在色相环两端。

用法（Windows 本机）：
    python scripts/plot_hue_wheel.py

产物（默认写到 report/2_Methods/FIGs）：
    fig2_HueWheel.pdf / .png

说明：
    OpenCV 的 H 通道取 0–180（一个单位 = 2°），等价于标准色相 0°–360°，
    因此整张色相环正好覆盖 H = 0 → 180，且 H = 0 与 H = 180 在环上首尾相接。
    本项目 _segment_red 取的正是接缝两侧的两段：H ∈ [0, 12] 与 H ∈ [160, 180]。
"""
import argparse
import colorsys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "report" / "2_Methods" / "FIGs"

FONT_CANDIDATES = [r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\msyh.ttc"]
RED = "#B00000"
R_IN, R_OUT = 0.58, 0.86


def chinese_font(size=9):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return font_manager.FontProperties(fname=candidate, size=size)
    return font_manager.FontProperties(size=size)


def hue_to_rgb(h):
    """OpenCV H（0–180）→ RGB；S、V 取满值以便印刷。"""
    return colorsys.hsv_to_rgb(h / 180.0, 1.0, 1.0)


def build(out_dir):
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["mathtext.fontset"] = "stix"

    fig = plt.figure(figsize=(4.9, 3.6))
    ax = fig.add_axes([0.05, 0.06, 0.54, 0.88], projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_axis_off()
    ax.set_ylim(0, 1.02)

    n = 360
    theta = np.deg2rad(np.arange(n))
    hues = np.arange(n) * (180.0 / n)
    bar_w = np.deg2rad(360.0 / n) * 1.2  # 轻微重叠，去掉抗锯齿缝隙
    ax.bar(theta, R_OUT - R_IN, width=bar_w, bottom=R_IN,
           color=[hue_to_rgb(h) for h in hues], linewidth=0, align="edge")

    ring = np.linspace(0, 2 * np.pi, 400)
    ax.plot(ring, np.full_like(ring, R_IN), color="0.45", lw=0.5)
    ax.plot(ring, np.full_like(ring, R_OUT), color="0.45", lw=0.5)

    # 两段红色区间：环外加粗弧
    for h0, h1 in ((0.0, 12.0), (160.0, 180.0)):
        arc = np.linspace(np.deg2rad(h0 * 2.0), np.deg2rad(h1 * 2.0), 80)
        ax.plot(arc, np.full_like(arc, R_OUT + 0.014), color=RED, lw=2.8,
                solid_capstyle="butt")

    # 刻度（0 与 180 在环上同一点，只标 0）
    for h in (0, 30, 60, 90, 120, 150):
        a = np.deg2rad(h * 2.0)
        ax.plot([a, a], [R_OUT + 0.004, R_OUT + 0.018], color="0.45", lw=0.5)
        ax.text(a, R_OUT + 0.095, str(h), ha="center", va="center",
                fontsize=7, color="0.35")

    # 圆心只留 Hue
    ax.text(0, 0, "Hue", ha="center", va="center", fontsize=12, color="0.15")

    # 引线 + 右侧标签（figure 坐标，避免被坐标轴裁剪）
    def ring_point(h_deg, r):
        disp = ax.transData.transform((np.deg2rad(h_deg * 2.0), r))
        return fig.transFigure.inverted().transform(disp)

    for h_mid, (tx, ty), label in (
        (6.0, (0.66, 0.80), r"$H\in[0,\,12]$"),
        (170.0, (0.66, 0.20), r"$H\in[160,\,180]$"),
    ):
        p = ring_point(h_mid, R_OUT + 0.045)
        fig.text(tx, ty, label, ha="left", va="center",
                 fontsize=10, color=RED)
        fig.add_artist(Line2D([p[0], tx - 0.004], [p[1], ty],
                              transform=fig.transFigure, color=RED, lw=0.7))

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "fig2_HueWheel"
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight", pad_inches=0.07)
    fig.savefig(str(stem) + ".png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print("saved:", str(stem) + ".pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    build(Path(args.out_dir))


if __name__ == "__main__":
    main()

