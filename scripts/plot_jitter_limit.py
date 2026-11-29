#!/usr/bin/env python
"""用已有 trajectory.csv 画「指令抖动」与「限速」两类曲线。

用法（Windows 本机）：
    python scripts/plot_jitter_limit.py
    python scripts/plot_jitter_limit.py --lambdas 1.0,2.0,3.0 --damping 1e-4
    python scripts/plot_jitter_limit.py --only jitter          # 只画抖动图

产物（默认写到 report/3_Results/FIGs）：
    fig3_CommandJitter.pdf/.png   λ 三档：上排六轴指令、下排单步跳变 |Δq̇|∞
    fig3_RateLimit.pdf/.png       五场景：指令峰值包络 + 0.5 rad/s 限速线 + 贴限速帧数

数据来源：
    <root>/lam{λ}_dam{μ}/trajectory.csv，或 <root>/lam{λ}_dam{μ}_*/{scenario}/trajectory.csv
    说明：限幅在 visual_servo_module.py 的 velocity *= min(1, vmax/max|v|) 内完成，
          轨迹里只存了限幅后的 command，因此这里只能判断「是否贴线」，无法给出被削掉的幅值。
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_RE = re.compile(r"^lam(?P<lam>[0-9.]+)_dam(?P<dam>[0-9.eE+-]+)(?P<suffix>_[A-Za-z0-9]+)?$")

# Tableau 10 柔和版，白底印刷友好
PALETTE = ["#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1", "#9C755F"]
STEP_COLOR = "#333333"
FONT_CANDIDATES = [r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\msyh.ttc"]


def chinese_font():
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return font_manager.FontProperties(fname=candidate)
    return font_manager.FontProperties()


def parse_list(text):
    return [float(x) for x in text.replace(" ", "").split(",") if x]


def find_run(root, lam, dam, scenario=None):
    """定位某组结果目录；兼容 <root>/lam*_dam*_xxx/<scenario> 布局。"""
    for path in sorted(root.iterdir()):
        match = RUN_RE.match(path.name)
        if not match:
            continue
        if abs(float(match.group("lam")) - lam) > 1e-9 or abs(float(match.group("dam")) - dam) > 1e-12:
            continue
        if scenario is not None and (path / scenario / "summary.json").exists():
            return path / scenario
        if (path / "summary.json").exists():
            return path
    return None


def load(path):
    with (path / "trajectory.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    times = [float(r["time_s"]) for r in rows]
    commands = [[float(r[f"command{i}_rad_s"]) for i in range(1, 7)] for r in rows]
    return times, commands


def step_envelope(commands):
    return [0.0] + [max(abs(commands[i][j] - commands[i - 1][j]) for j in range(6))
                    for i in range(1, len(commands))]


def peak_envelope(commands):
    return [max(abs(v) for v in command) for command in commands]


def style_axis(ax):
    ax.grid(True, color="0.90", linewidth=0.5)
    ax.tick_params(direction="in", length=2.5, width=0.6, labelsize=8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def plot_jitter(root, lambdas, damping, out_dir, window, font, scenario="translation"):
    runs = []
    for lam in lambdas:
        path = find_run(root, lam, damping, scenario=scenario)
        if path is None:
            print(f"[skip] no run for lambda={lam:g}, damping={damping:g}")
            continue
        runs.append((lam, path))
    if not runs:
        sys.exit("no trajectory for jitter figure")

    fig, axes = plt.subplots(2, len(runs), figsize=(2.3 * len(runs) + 0.9, 3.6),
                            sharex=True, sharey="row", squeeze=False)
    for col, (lam, path) in enumerate(runs):
        times, commands = load(path)
        ax_cmd, ax_step = axes[0, col], axes[1, col]
        for axis in range(6):
            ax_cmd.plot(times, [c[axis] for c in commands], color=PALETTE[axis],
                        linewidth=0.85, label=f"$\\dot{{q}}_{axis + 1}$")
        ax_cmd.axhline(0, color="0.82", linewidth=0.5)
        ax_cmd.set_title(f"$\\lambda$ = {lam:g}", fontsize=9)
        ax_step.plot(times, step_envelope(commands), color=STEP_COLOR, linewidth=0.9)
        for ax in (ax_cmd, ax_step):
            style_axis(ax)
            ax.set_xlim(0, window)
        ax_step.set_xlabel("时间 / s", fontproperties=font)
    axes[0, 0].set_ylabel("指令 / (rad/s)", fontproperties=font)
    axes[1, 0].set_ylabel(r"$|\Delta\dot{q}|_\infty$ / (rad/s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.01), handlelength=1.8, columnspacing=1.6)
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_CommandJitter.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'fig3_CommandJitter.pdf'} (+png)")


def plot_limit(root, lam, damping, out_dir, window, vmax, scenarios, font):
    saturated, series = {}, []
    for scen, color in zip(scenarios, PALETTE):
        path = find_run(root, lam, damping, scenario=scen)
        if path is None:
            print(f"[skip] no trajectory for scenario={scen}")
            continue
        times, commands = load(path)
        env = peak_envelope(commands)
        series.append((scen, color, times, env))
        saturated[scen] = sum(1 for v in env if v > vmax - 5e-4)
    if not series:
        sys.exit("no trajectory for rate-limit figure")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.0, 2.9),
                                     gridspec_kw={"width_ratios": [1.7, 1]})
    for scen, color, times, env in series:
        ax_l.plot(times, env, color=color, linewidth=1.0, label=scen)
    ax_l.axhline(vmax, color="0.35", linestyle="--", linewidth=0.9)
    ax_l.text(2.55, vmax + 0.012, "限速 %.1f" % vmax, fontproperties=font, fontsize=7.5, color="0.25")
    ax_l.set_xlim(0, window)
    ax_l.set_ylim(0, vmax * 1.12)
    ax_l.set_xlabel("时间 / s", fontproperties=font)
    ax_l.set_ylabel("指令峰值 / (rad/s)", fontproperties=font)
    ax_l.legend(frameon=False, fontsize=8, loc="center right")
    style_axis(ax_l)

    names = list(saturated)
    counts = [saturated[name] for name in names]
    colors = [dict((s, c) for s, c, _, _ in series)[name] for name in names]
    ax_r.barh(names[::-1], counts[::-1], color=colors[::-1], height=0.55)
    for i, (name, count) in enumerate(zip(names[::-1], counts[::-1])):
        ax_r.text(count + max(counts) * 0.02 + 0.3, i, str(count), va="center", fontsize=8)
    ax_r.set_xlim(0, max(counts + [1]) * 1.25)
    ax_r.set_xlabel("贴限速帧数", fontproperties=font)
    style_axis(ax_r)
    ax_r.yaxis.grid(False)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_RateLimit.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / 'fig3_RateLimit.pdf'} (+png)")
    print("saturated frames:", saturated)


def main():
    global ARGS
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "results", help="结果根目录")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "report" / "3_Results" / "FIGs")
    parser.add_argument("--lambdas", default="1.0,2.0,3.0", help="抖动图的增益档位")
    parser.add_argument("--dampings", default="1e-4", help="取哪一档阻尼，默认 1e-4")
    parser.add_argument("--lam-ref", type=float, default=2.0, help="限速图用的增益档位")
    parser.add_argument("--vmax", type=float, default=0.5, help="外层限速值 (rad/s)")
    parser.add_argument("--window", type=float, default=6.0, help="抖动图横轴上限 (s)")
    parser.add_argument("--limit-window", type=float, default=4.0, help="限速图横轴上限 (s)")
    parser.add_argument("--scenario", default="translation", help="抖动图用的场景")
    parser.add_argument("--scenarios", default="translation,depth,rotation,tilt,combined",
                        help="限速图的场景列表")
    parser.add_argument("--only", choices=["all", "jitter", "limit"], default="all")
    ARGS = parser.parse_args()

    root = ARGS.root.resolve()
    out_dir = ARGS.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dampings = parse_list(ARGS.dampings)
    scenarios = [s.strip() for s in ARGS.scenarios.split(",") if s.strip()]
    font = chinese_font()

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.5,
                         "axes.linewidth": 0.6, "mathtext.fontset": "stix",
                         "axes.unicode_minus": False})
    if ARGS.only in ("all", "jitter"):
        plot_jitter(root, parse_list(ARGS.lambdas), dampings[0], out_dir, ARGS.window, font, ARGS.scenario)
    if ARGS.only in ("all", "limit"):
        plot_limit(root, ARGS.lam_ref, dampings[0], out_dir, ARGS.limit_window,
                   ARGS.vmax, scenarios, font)


if __name__ == "__main__":
    main()
