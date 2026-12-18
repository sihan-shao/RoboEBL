"""Figures comparing Step 1 with the official baselines, saved in results/figs/step1/.

    uv run python experiments/step1_figures.py

Needs the results of all three stages of step1_compare_losses.py.
"""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import step1_compare_losses as step1
from baseline import NOMINAL, SHIFTED, physics_inverse
from forward_model import ForwardModel

FIGS = step1.ROOT / "results" / "figs" / "step1"
INK, SOFT, RULE, BASE, CONTROL, NEW = "#191919", "#666666", "#dddddd", "#a5a297", "#e0b94a", "#257de0"
LINE_COLORS = dict(zip(step1.LOSSES, ("#f2a600", "#00b894", "#ee7fac", "#f47230", "#257de0")))
PRINT_MAP = ListedColormap(["#15140f", "#e9e6dc", "#3987e5", "#d95926"])  # empty, correct, missed, extra
HINGE = "Squared hinge | nominal | 35"
BCE = "Development BCE | nominal | 35"
PROPOSED = "Squared hinge | as proposed | 35"
RESCALED = "Physics 35, rescaled"
BASELINE_LABELS = {"Uniform": "Uniform", "Physics 35": "Physics-35", "ML": "Ridge regression", "ML + refine 5": "ML + refinement", RESCALED: "Physics-35, rescaled (control)"}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": RULE, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def read(name):
    with (step1.OUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, facecolor="white")
    plt.close(fig)
    print(f"saved {FIGS / name}")


def scores_by_split(rows):
    """Baselines as one dot, each loss as two: tuned for the normal process and tuned for variation."""
    splits = list(dict.fromkeys(r["split"] for r in rows))
    mean = lambda split, method: np.mean([float(r["IoU"]) for r in rows if r["split"] == split and r["method"] == method])
    names = [*BASELINE_LABELS.values(), *step1.LOSSES, "Hinge, as proposed"]
    y = dict(zip(names, np.arange(len(names))[::-1]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True)
    for ax, split in zip(axes, splits):
        for method, name in BASELINE_LABELS.items():
            value = mean(split, method)
            ax.plot(value, y[name], "o", ms=10, color=CONTROL if method == RESCALED else BASE)
            ax.text(value + 0.035, y[name], f"{value:.2f}", va="center", fontsize=10)
        value = mean(split, PROPOSED)
        ax.plot(value, y["Hinge, as proposed"], "o", ms=10, color=INK)
        ax.text(value + 0.035, y["Hinge, as proposed"], f"{value:.2f}", va="center", fontsize=10)
        for loss in step1.LOSSES:
            normal, varied = (mean(split, f"{loss} | {kind} | 35") for kind in ("nominal", "robust"))
            ax.plot([normal, varied], [y[loss]] * 2, color=NEW, lw=1.5, alpha=0.5)
            ax.plot(varied, y[loss], "o", ms=10, color="white", mec=NEW, mew=2)
            ax.plot(normal, y[loss], "o", ms=10, color=NEW)
            low, high = sorted((normal, varied))
            ax.text(high + 0.035, y[loss], f"{high:.2f}", va="center", fontsize=10)
            if high - low > 0.005:
                ax.text(low - 0.035, y[loss], f"{low:.2f}", va="center", ha="right", fontsize=10)
        ax.set(xlim=(-0.05, 1.15), xticks=(0, 0.5, 1), yticks=list(y.values()), yticklabels=list(y))
        ax.set_title(split, loc="left", fontsize=12, fontweight="bold")
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    axes[0].set_xlabel("Mean IoU")
    dot = lambda label, **style: plt.Line2D([], [], ls="", marker="o", ms=9, label=label, **style)
    fig.legend(handles=[dot("Official baselines", color=BASE), dot("Simple control", color=CONTROL), dot("Loss, tuned for the normal process", color=NEW),
                        dot("Loss, tuned for variation", mfc="white", mec=NEW, mew=2), dot("Plan's first settings", color=INK)],
               loc="lower center", ncols=5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Official test splits: every Step 1 loss after 35 steps, against the baselines", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.0)
    save(fig, "1_scores_by_split.png")


def compare_maps(settings, shifted):
    """Doses and prints on one layout per family."""
    planner = ForwardModel(NOMINAL)
    evaluator = ForwardModel(SHIFTED) if shifted else planner
    cases = [("lines", 101), ("dots", 101), ("rings", 101), ("bowtie", 205)][: 3 if shifted else 4]
    targets = step1.load(cases, "cpu")
    tuned = lambda name: step1.dose_for(planner, targets, **settings[name])
    doses = {"Physics-35": physics_inverse(planner, targets), "Rescaled": step1.rescaled_physics(planner, targets), "BCE": tuned(BCE), "Hinge": tuned(HINGE)}
    columns = [("Physics-35", "dose"), ("Hinge", "dose"), *((name, "print") for name in doses)]
    fig, axes = plt.subplots(len(cases), 7, figsize=(17, 2.6 * len(cases)), layout="constrained")
    for row, ((family, _), target) in enumerate(zip(cases, targets)):
        axes[row, 0].imshow(target, cmap=ListedColormap(["#15140f", "#e9e6dc"]), origin="lower")
        axes[row, 0].set_ylabel(family.capitalize(), fontsize=12, color=INK)
        for ax, (name, kind) in zip(axes[row, 1:], columns):
            dose, wanted = doses[name][row], target > 0
            if kind == "dose":
                image = ax.imshow(dose, cmap="cividis", vmin=0, vmax=4, origin="lower")
                continue
            printed = evaluator(dose) >= 1
            error = torch.where(wanted, torch.where(printed, 1, 2), torch.where(printed, 3, 0))
            ax.imshow(error, cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
            ax.set_xlabel(f"IoU {step1.iou(evaluator, dose, target).item():.2f}", color=INK, fontsize=11)
    for ax, title in zip(axes[0], ("Target", *(f"{name}: {kind}" for name, kind in columns))):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.35, label="Dose", pad=0.01)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))],
               loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Process shift: the same doses, printed with lower gain, more blur and different drift" if shifted
                 else "Normal process: all methods after 35 steps", x=0.01, ha="left", fontsize=14, fontweight="bold")
    save(fig, "3_prints_process_shift.png" if shifted else "2_prints_normal_process.png")


def exposure_profile(settings):
    planner = ForwardModel(NOMINAL)
    target = step1.load([("dots", 101)], "cpu")
    row = int(target[0].sum(1).argmax())
    x = (np.arange(80) + 0.5) * NOMINAL.pitch
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.fill_between(x, 0, 2, where=target[0, row] > 0, step="mid", color="#ffe98a", lw=0)
    for name, dose, color in (("Physics-35", physics_inverse(planner, target), "#8c887a"), ("Hinge, tuned", step1.dose_for(planner, target, **settings[HINGE]), NEW)):
        ax.plot(x, planner(dose)[0, row], color=color, lw=2, label=name)
    ax.axhline(1, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.text(40.4, 1, "Print\nthreshold", color=SOFT, fontsize=10.5, va="center")
    ax.set(xlim=(0, 40), ylim=(0, 2), xlabel="Position (nm)", ylabel="Exposure", yticks=(0, 1, 2))
    ax.legend(frameon=False, loc="lower right", ncols=2, bbox_to_anchor=(1.01, 0.99))
    ax.set_title("Exposure through a row of dots (target in yellow)", loc="left", fontsize=14, fontweight="bold", pad=30)
    save(fig, "4_exposure_profile.png")


def convergence(settings):
    """Nominal IoU after each step, at the settings tuned for 35 steps. Validation layouts."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    planner, targets = ForwardModel(NOMINAL).to(device), step1.load(step1.VALIDATION, device)
    steps = np.arange(1, 36)
    curves = {}
    physics = []
    for loss in step1.LOSSES:
        seen = []
        step1.dose_for(planner, targets, **settings[f"{loss} | nominal | 35"], callback=lambda _, d, s=seen: s.append(step1.iou(planner, d, targets).mean().item()))
        curves[loss] = seen
    for n in steps:
        physics.append(step1.iou(planner, physics_inverse(planner, targets, steps=int(n)), targets).mean().item())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, physics, color=BASE, lw=2)
    ends = {"Physics-35 (official)": (physics[-1], BASE)}
    for loss, seen in curves.items():
        ax.plot(steps, seen, color=LINE_COLORS[loss], lw=2)
        ends[loss] = seen[-1], LINE_COLORS[loss]
    height = -1.0
    for name, (value, color) in sorted(ends.items(), key=lambda item: item[1][0]):
        height = max(value, height + 0.045)  # keep the labels apart
        ax.plot([35.3, 36.2], [value, height], color=color, lw=1, clip_on=False)
        ax.text(36.5, height, f"{name}  {value:.2f}", va="center", fontsize=10.5)
    ax.set(xlim=(1, 35), ylim=(0, 1), xlabel="Solver steps (one forward and one adjoint call each)", ylabel="Mean IoU", xticks=(1, 5, 10, 15, 20, 25, 30, 35))
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_title("Print quality at each solver step (96 validation layouts)", loc="left", fontsize=14, fontweight="bold")
    save(fig, "5_convergence.png")


def trade_off():
    """Every converged candidate: normal process against process variation. Validation layouts."""
    rows = [r for r in read("validation.csv") if r["steps"] == "3000"]
    controls = {r["method"]: r for r in read("validation_extras.csv") if r["check"] == "control"}
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.9), sharex=True, sharey=True)
    for ax, loss in zip(axes, step1.LOSSES):
        ax.scatter([float(r["nominal"]) for r in rows if r["loss"] != loss], [float(r["varied"]) for r in rows if r["loss"] != loss], s=16, color="#dcdad1")
        ax.scatter([float(r["nominal"]) for r in rows if r["loss"] == loss], [float(r["varied"]) for r in rows if r["loss"] == loss], s=38, color=NEW, edgecolor="white", lw=0.8)
        ax.scatter(float(controls["Physics 35"]["nominal"]), float(controls["Physics 35"]["varied"]), s=60, color=INK, marker="X")
        ax.scatter(float(controls[RESCALED]["nominal"]), float(controls[RESCALED]["varied"]), s=46, color=CONTROL, edgecolor=INK, lw=0.8, marker="D")
        ax.set_title(loss, loc="left", fontsize=11.5, fontweight="bold")
        ax.set(xlim=(0, 1.03), ylim=(0, 0.95))
        ax.grid(color=RULE, lw=0.6)
        ax.set_axisbelow(True)
    proposed = next(r for r in rows if r["loss"] == "Squared hinge" and float(r["scale"]) == 0.2 and r["ratio"] == "balanced")
    axes[-1].annotate("as proposed", (float(proposed["nominal"]), float(proposed["varied"])), xytext=(0.25, 0.9), fontsize=10.5, arrowprops=dict(arrowstyle="-", color=SOFT))
    axes[0].annotate("Physics-35", (float(controls["Physics 35"]["nominal"]), float(controls["Physics 35"]["varied"])), xytext=(0.4, 0.33), fontsize=10.5, va="center")
    axes[0].annotate("rescaled", (float(controls[RESCALED]["nominal"]), float(controls[RESCALED]["varied"])), xytext=(0.82, 0.66), fontsize=10.5, arrowprops=dict(arrowstyle="-", color=SOFT))
    axes[0].set(xlabel="IoU, normal process", ylabel="IoU under our variations")
    fig.suptitle("Good normal prints against robustness, for every setting tried (blue: this loss, grey: the others)", x=0.07, ha="left", fontsize=14, fontweight="bold", y=1.04)
    save(fig, "6_trade_off.png")


def main():
    torch.set_num_threads(1)
    settings = json.loads((step1.OUT / "settings.json").read_text())
    scores_by_split(read("official.csv"))
    compare_maps(settings, shifted=False)
    compare_maps(settings, shifted=True)
    exposure_profile(settings)
    convergence(settings)
    trade_off()


if __name__ == "__main__":
    main()
