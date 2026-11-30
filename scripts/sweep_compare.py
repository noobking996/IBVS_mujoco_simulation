"""lambda x damping 对比实验：批量跑 main.py，汇总指标并画误差曲线。

用法：
    python scripts/sweep_compare.py --python H:\\conda_envs\\ibvs-course\\python.exe
    python scripts/sweep_compare.py --reuse            # 只汇总 results/ 下已有结果，不重跑仿真

产物：
    <root>/sweep_summary.csv   每个 lambda x damping 一行
    <root>/sweep_curves.png    误差曲线（每个 lambda 一个子图，三条 mu 曲线叠放）

指标口径（均从各组 trajectory.csv / summary.json 现算）：
    settle_1px_s / settle_0.2px_s  首次低于阈值且此后不再回升的时刻
    steady_err_std_px              稳态段（duration_sim_s 往前 --steady-seconds 秒，默认后 10 s）误差的总体标准差
    max_command_rad_s              取自 summary.json，单轴峰值指令
    saturated_frames               任一轴 |command| > --vmax 的帧数
    cmd_total_variation            sum |d command| / (n-1)，即平均每帧的指令总变差
    max_cmd_step                   max |d command|，单轴单步最大跳变
"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN = REPO_ROOT / "mujoco_for_ur" / "main.py"
RUN_RE = re.compile(r"^lam(?P<lam>[0-9.]+)_dam(?P<dam>[0-9.eE+-]+)(?P<suffix>_[A-Za-z0-9]+)?$")

COLUMNS = [
    "run", "lambda", "damping", "initial_rms_px", "final_rms_px",
    "settle_1px_s", "settle_0.2px_s", "steady_err_std_px", "max_command_rad_s",
    "saturated_frames", "cmd_total_variation", "max_cmd_step",
    "feature_loss_frames", "position_err_mm", "orientation_err_deg", "passed",
]


def parse_list(text, cast=float):
    return [cast(x) for x in text.replace(" ", "").split(",") if x]


def run_dir_name(lam, dam):
    return f"lam{lam:g}_dam{dam:g}"


def discover(root, scenario):
    """扫描 root 下形如 lam1.0_dam5e-5 的目录，返回 (lambda, damping, path) 列表。

    兼容两类布局：目录本身是单组结果（含 summary.json），
    或目录下按场景分了子目录（含 <scenario>/summary.json）。
    同一对 (lambda, damping) 若有多个目录（如 lam2.0_dam1e-4_default 与 lam2.0_dam1e-4），
    优先取不带后缀的那个。
    """
    best = {}
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        match = RUN_RE.match(path.name)
        if not match:
            continue
        probe = path if (path / "summary.json").exists() else path / scenario
        if not (probe / "summary.json").exists():
            continue
        key = (float(match.group("lam")), float(match.group("dam")))
        suffix = match.group("suffix") or ""
        if key not in best or (best[key][0] and not suffix):
            best[key] = (suffix, probe)
    return [(lam, dam, path) for (lam, dam), (_, path) in sorted(best.items())]


def load_trajectory(run_path):
    with (run_path / "trajectory.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    times = [float(r["time_s"]) for r in rows]
    errors = [float(r["error_rms_px"]) for r in rows]
    commands = [[float(r[f"command{i}_rad_s"]) for i in range(1, 7)] for r in rows]
    return times, errors, commands


def settle_time(times, errors, threshold):
    """首次低于阈值、且此后不再回升的时刻；全程未达标返回 None。"""
    last_bad = max((i for i, v in enumerate(errors) if v >= threshold), default=-1)
    index = last_bad + 1
    return times[index] if index < len(times) else None


def metrics(run_path, vmax, steady_seconds):
    summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
    times, errors, commands = load_trajectory(run_path)
    n = len(commands)
    cutoff = summary["duration_sim_s"] - steady_seconds
    steady = [e for t, e in zip(times, errors) if t > cutoff] or errors[-1:]
    tv = sum(abs(commands[i][j] - commands[i - 1][j])
             for i in range(1, n) for j in range(6)) / (n - 1)
    step = max(abs(commands[i][j] - commands[i - 1][j])
               for i in range(1, n) for j in range(6))
    saturated = sum(any(abs(v) > vmax for v in row) for row in commands)
    return {
        "initial_rms_px": summary["initial_error_rms_px"],
        "final_rms_px": summary["final_error_rms_px"],
        "settle_1px_s": settle_time(times, errors, 1.0),
        "settle_0.2px_s": settle_time(times, errors, 0.2),
        "steady_err_std_px": statistics.pstdev(steady),
        "max_command_rad_s": summary["max_command_rad_s"],
        "saturated_frames": saturated,
        "cmd_total_variation": tv,
        "max_cmd_step": step,
        "feature_loss_frames": summary["feature_loss_frames"],
        "position_err_mm": summary["relative_position_error_m"] * 1e3,
        "orientation_err_deg": summary["relative_orientation_error_deg"],
        "passed": summary["passed"],
    }


def launch(python_exe, lam, dam, scenario, steps, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_exe, str(MAIN), "--headless", "--demo",
        "--scenario", scenario, "--steps", str(steps),
        "--lambda", f"{lam:g}", "--damping", f"{dam:g}",
        "--output", str(out_dir),
    ]
    print("run:", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(entries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lambdas = sorted({lam for lam, _, _ in entries})
    dampings = sorted({dam for _, dam, _ in entries})
    styles = ["-", "--", ":", "-."]
    shades = ["black", "0.35", "0.60", "0.80"]
    fig, axes = plt.subplots(1, len(lambdas), figsize=(4.2 * len(lambdas), 3.4), sharey=True)
    if len(lambdas) == 1:
        axes = [axes]
    for ax, lam in zip(axes, lambdas):
        for k, dam in enumerate(dampings):
            candidates = [p for l, d, p in entries if l == lam and d == dam]
            if not candidates:
                continue
            times, errors, _ = load_trajectory(candidates[0])
            ax.semilogy(times, errors, styles[k % len(styles)],
                        color=shades[k % len(shades)], linewidth=1.2,
                        label=f"$\\mu$ = {dam:.1e}")
        ax.axhline(1.0, color="0.5", linestyle="--", linewidth=0.8)
        ax.set_title(f"$\\lambda$ = {lam:g}")
        ax.set_xlabel("time / s")
        ax.grid(True, which="both", color="0.85", linewidth=0.6)
    axes[0].set_ylabel("pixel RMS error / px")
    handles, labels = axes[-1].get_legend_handles_labels()
    if labels:
        axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lambdas", default="1.0,2.0,3.0", help="增益网格，逗号分隔")
    parser.add_argument("--dampings", default="5e-5,1e-4,1.5e-4", help="阻尼网格，逗号分隔")
    parser.add_argument("--scenario", default="translation", help="场景名，默认 translation")
    parser.add_argument("--steps", type=int, default=600, help="每组控制帧数")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "results", help="结果根目录")
    parser.add_argument("--python", default=sys.executable, help="跑仿真用的解释器")
    parser.add_argument("--vmax", type=float, default=0.5, help="外层限幅，用于统计饱和帧 (rad/s)")
    parser.add_argument("--steady-seconds", type=float, default=10.0,
                        help="稳态统计窗口长度（秒，从 duration_sim_s 往前算）")
    parser.add_argument("--reuse", action="store_true", help="只汇总已有结果，不重跑仿真")
    parser.add_argument("--force", action="store_true", help="已有 summary.json 也重跑")
    parser.add_argument("--csv", type=Path, default=None, help="汇总表输出路径，默认 <root>/sweep_summary.csv")
    parser.add_argument("--png", type=Path, default=None, help="曲线图输出路径，默认 <root>/sweep_curves.png")
    args = parser.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lambdas = parse_list(args.lambdas)
    dampings = parse_list(args.dampings)

    if args.reuse:
        found = discover(root, args.scenario)
        if not found:
            sys.exit(f"no lam*_dam* result directories under {root}")
    else:
        found = []
        for lam in lambdas:
            for dam in dampings:
                out_dir = root / run_dir_name(lam, dam)
                if args.force or not (out_dir / "summary.json").exists():
                    launch(args.python, lam, dam, args.scenario, args.steps, out_dir)
                found.append((lam, dam, out_dir))

    rows = []
    for lam, dam, path in found:
        label = path.parent.name if path.name == args.scenario else path.name
        row = {"run": label, "lambda": lam, "damping": dam}
        row.update(metrics(path, args.vmax, args.steady_seconds))
        rows.append(row)
        print(f"{path.name:>22}  t1px={row['settle_1px_s']}  peak={row['max_command_rad_s']:.4f}"
              f"  finalRMS={row['final_rms_px']:.3f}  passed={row['passed']}")

    write_csv(rows, args.csv or root / "sweep_summary.csv")
    plot_curves(found, args.png or root / "sweep_curves.png")
    print(f"wrote {args.csv or root / 'sweep_summary.csv'} and {args.png or root / 'sweep_curves.png'}")


if __name__ == "__main__":
    main()
