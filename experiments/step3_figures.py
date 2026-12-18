"""Figures for Step 3, saved in results/figs/step3/. Needs results/step3/calibration.csv.

    uv run python experiments/step3_figures.py
"""
import csv
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import step3_calibration as step3  # first: it makes src importable
from alignment import mid_field_drift
from baseline import NOMINAL, geometry
from calibration import Calibrator, calibration_dose
from digital_twin import execute
from pipeline import plan
from process_model import parameters
from reality import Reality
from step1_figures import BASE, CONTROL, INK, NEW, PRINT_MAP, RULE, SOFT

FIGS = step3.ROOT / "results" / "figs" / "step3"
GREEN = "#00a37f"


def read():
    with (step3.ROOT / "results" / "step3" / "calibration.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def rescue(rows):
    cases = list(dict.fromkeys(r["case"] for r in rows))
    value = {(r["case"], r["method"]): float(r["mean"]) for r in rows}
    y = np.arange(len(cases))[::-1]
    fig, ax = plt.subplots(figsize=(11, 8))
    for position, case in zip(y, cases):
        start, end = value[case, "No calibration"], value[case, "Full, designed pattern"]
        ax.plot([start, end], [position] * 2, color=RULE, lw=2, zorder=0)
        ax.text(value[case, "Full, designed pattern"], position + 0.28, f"{end:.2f}", ha="center", fontsize=9.5, color=INK)
    for method, color, label in (("No calibration", BASE, "No calibration, best margin"), ("Drift only", CONTROL, "Drift corrected only, best margin"), ("Full, designed pattern", NEW, "Full calibration, designed pattern")):
        ax.plot([value[c, method] for c in cases], y, "o", ms=10, color=color, label=label)
    jumps = [c for c in cases if "jumps" in c]
    ax.plot([value[c, "Full + mark"] for c in jumps], [y[cases.index(c)] for c in jumps], "o", ms=10, color=GREEN, label="Full calibration and an alignment mark")
    for c in jumps:
        ax.text(value[c, "Full + mark"], y[cases.index(c)] + 0.28, f"{value[c, 'Full + mark']:.2f}", ha="center", fontsize=9.5)
    ax.set(xlim=(0.3, 1.02), yticks=y, yticklabels=cases, xlabel="Mean IoU (32 unknown processes, 48 layouts each)")
    ax.grid(axis="x", color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.legend(loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(0.55, -0.06))
    ax.set_title("One calibration print rescues unknown processes", loc="left", fontsize=14, fontweight="bold", pad=12)
    return fig


def patterns(device):
    """Both patterns, a print, and fitted against true parameters under 5% noise."""
    processes = step3.unknown_processes(48, seed=7)
    real = [Reality(replace(p, noise=0.05)) for p in processes]
    designed = torch.from_numpy(np.load(step3.PATTERN))
    doses = {"Hand-made": execute(calibration_dose()).delivered, "Designed": designed}
    fits = {}
    for name, dose in doses.items():
        calibrator, generator = Calibrator(dose, device=device, extended=True), torch.Generator(device).manual_seed(0)
        fits[name] = calibrator.fit(torch.stack([r.develop(calibrator.dose, generator) for r in real])).best
    fig = plt.figure(figsize=(15, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    shown = real[0].develop(designed.to(device), torch.Generator(device).manual_seed(0)).cpu()
    for k, (title, image, style) in enumerate((("Hand-made pattern", doses["Hand-made"], dict(cmap="cividis", vmin=0, vmax=4)), ("Pattern designed by gradient descent", designed, dict(cmap="cividis", vmin=0, vmax=4)),
                                              ("Its print on an unknown process", shown, dict(cmap=ListedColormap(["#15140f", "#e9e6dc"]))))):
        ax = fig.add_subplot(grid[0, k])
        drawn = ax.imshow(image, origin="lower", **style)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        if k == 1:
            fig.colorbar(drawn, ax=ax, shrink=0.7, label="Dose")
    ax = fig.add_subplot(grid[0, 3])
    names = {"gain": ("Gain", "%", 100), "core": ("Blur", "%", 100 / NOMINAL.core), "dx": ("Drift x", "% of px", 100), "dy": ("Drift y", "% of px", 100)}
    for shift, name, color in ((-0.2, "Hand-made", BASE), (0.2, "Designed", NEW)):
        error = [np.sqrt(np.mean([(fits[name][k][i].item() - getattr(p, k)) ** 2 for i, p in enumerate(processes)])) * scale for k, (_, _, scale) in names.items()]
        bars = ax.bar(np.arange(4) + shift, error, width=0.36, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", fontsize=9.5, padding=2)
    ax.set(xticks=range(4), xticklabels=[f"{a}\n({b})" for a, b, _ in names.values()], ylabel="Typical error")
    ax.set_title("Fit error, 5% noise", loc="left", fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False)
    for k, (key, (title, _, _)) in enumerate(names.items()):
        ax = fig.add_subplot(grid[1, k])
        true = np.array([getattr(p, key) for p in processes])
        ax.plot([true.min(), true.max()], [true.min(), true.max()], color=SOFT, lw=1, ls=(0, (4, 3)))
        ax.plot(true, fits["Designed"][key].cpu(), "o", ms=6, color=NEW, mec="white")
        ax.axhline(getattr(NOMINAL, key), color=CONTROL, lw=1.5)
        ax.set(xlabel=f"True {title.lower()}", ylabel="Fitted" if k == 0 else "")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        ax.grid(color=RULE, lw=0.6)
    fig.suptitle("What one print reveals about 48 unknown processes (yellow line: the assumed nominal value)", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


def prints(device):
    case = "All of these, mild"
    # The process whose drift is the median distance from the nominal drift, so the example is typical.
    processes = sorted(step3.unknown_processes(32, seed=100), key=lambda p: np.hypot(p.dx - NOMINAL.dx, p.dy - NOMINAL.dy))
    process = replace(processes[16], **step3.CASES[case])
    real = Reality(process)
    targets = torch.as_tensor(np.stack([geometry(*c) for c in (("lines", 1003), ("dots", 1003), ("rings", 1003), ("bowtie", 5))]), device=device)
    calibrator = Calibrator(torch.from_numpy(np.load(step3.PATTERN)), device=device, extended=True)
    fit = calibrator.fit(real.develop(calibrator.dose, torch.Generator(device).manual_seed(0))[None])
    fitted, nominal = calibrator.process(fit.mean), {k: v[None] for k, v in parameters(NOMINAL, device).items()}
    drift = nominal | mid_field_drift(fitted)
    doses = {"No calibration": step3.with_margin(nominal, targets, 0.2, 4), "Drift corrected only": step3.with_margin(drift, targets, 0.2, 4), "Full calibration": plan(fitted, targets, noise=fit.best["noise"])}
    fig, axes = plt.subplots(len(targets), 6, figsize=(15, 2.6 * len(targets)), layout="constrained")
    for i, target in enumerate(targets):
        axes[i, 0].imshow(target.cpu(), cmap=ListedColormap(["#15140f", "#e9e6dc"]), origin="lower")
        for k, name in enumerate(("No calibration", "Full calibration")):
            image = axes[i, 1 + k].imshow(execute(doses[name][i]).delivered.cpu(), cmap="cividis", vmin=0, vmax=4, origin="lower")
        for k, dose in enumerate(doses.values()):
            printed, wanted = real.develop(execute(dose[i]).delivered, torch.Generator(device).manual_seed(3 + i)), target > 0
            axes[i, 3 + k].imshow(torch.where(wanted, torch.where(printed, 1, 2), torch.where(printed, 3, 0)).cpu(), cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
            axes[i, 3 + k].set_xlabel(f"IoU {step3.iou(printed, target).item():.2f}", color=INK)
    for ax, title in zip(axes[0], ("Target", "No calibration: dose", "Full calibration: dose", *(f"{n}: print" for n in ("No calibration", "Drift only", "Full calibration")))):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.4, label="Delivered dose")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))], loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("One unknown process with noise, heavier blur tails, astigmatism, wrong backscatter and creeping drift", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


def late_drift(rows):
    value = {(r["case"], r["method"]): float(r["mean"]) for r in rows}
    cases = {0.0: "Noise 5%"} | {j: f"Drift jumps {j} px after calibration" for j in step3.JUMPS}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ends = []
    for method, color, label, style in (("Drift only", CONTROL, "Drift corrected only", "-"), ("Full, designed pattern", NEW, "Full calibration", "-"), ("Full + mark", GREEN, "Full calibration + mark", "-"),
                                        ("Full + mark, mark counted as error", GREEN, "Same, mark counted as error", (0, (3, 2)))):
        values = [value[c, method] for c in cases.values()]
        ax.plot(list(cases), values, color=color, marker="o", lw=2, ls=style)
        ends.append((values[-1], label, color))
    height = -1.0
    for v, label, color in sorted(ends):
        height = max(v, height + 0.05)
        ax.plot([2.02, 2.07], [v, height], color=color, lw=1, clip_on=False)
        ax.text(2.09, height, label, va="center", fontsize=10.5)
    ax.set(xlim=(0, 2), ylim=(0, 1), xticks=list(cases), xlabel="Drift between calibration and writing (pixels)", ylabel="Mean IoU, 5% noise")
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_title("Drift after the calibration needs an alignment mark", loc="left", fontsize=14, fontweight="bold")
    return fig


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = read()
    FIGS.mkdir(parents=True, exist_ok=True)
    for name, fig in (("1_rescue_by_case.png", rescue(rows)), ("2_patterns_and_fit.png", patterns(device)), ("3_prints_unknown_process.png", prints(device)), ("4_drift_after_calibration.png", late_drift(rows))):
        fig.savefig(FIGS / name, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        print(f"saved {FIGS / name}")


if __name__ == "__main__":
    main()
