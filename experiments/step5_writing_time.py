"""Step 5: doses that the virtual instrument can write, quickly and without losing the print.

    uv run python experiments/step5_writing_time.py

Official v2.0 process and recipe, validation layouts (seeds 1000-1031). Writes
results/step5/ and results/figs/step5/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

import step1_compare_losses as step1  # first: it makes src importable
import baseline
from digital_twin import execute, forward_model, v2
from losses import SquaredHinge
from margin_solver import solve
from sparse_dose import checkerboard, lowest_dose, merge_pairs, snap_to_instrument, solve_sparse
from step1_figures import BASE, CONTROL, INK, NEW, PRINT_MAP, RULE, SOFT

OUT, FIGS = step1.ROOT / "results" / "step5", step1.ROOT / "results" / "figs" / "step5"
CASES = [(family, seed) for family in ("lines", "dots", "rings") for seed in range(1000, 1032)]
LOSS = SquaredHinge(0.05)
PENALTIES = (0.0, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
MINIMUM_DWELLS = (0.01, 0.03, 0.05, 0.07, 0.1, 0.12, 0.15, 0.2)
STEPS = 2400
ORANGE, GREEN = "#f47230", "#00a37f"


def evaluate(model, targets, dose, instrument, **labels):
    run = execute(dose.double(), instrument)
    planned, delivered = step1.iou(model, dose.double(), targets), step1.iou(model, run.delivered, targets)
    return [dict(**labels, minimum_dwell=instrument.min, family=f, seed=s, planned_iou=planned[i].item(), delivered_iou=delivered[i].item(), time_us=run.time_us[i].item(),
                 points=run.points[i].item(), skipped=run.skipped[i].item()) for i, (f, s) in enumerate(CASES)]


def mean(rows, field, **where):
    return float(np.mean([r[field] for r in rows if all(r[k] == v for k, v in where.items())]))


def trade_off(rows):
    """Writing time against delivered IoU, one point per penalty."""
    styles = {"Dose penalty": (ORANGE, "o"), "Penalty + merged pairs": (BASE, "s"), "Checkerboard + re-solved": ("#8c5bd6", "s"), "Reweighted penalty": (GREEN, "o"),
              "Dose penalty + re-solved": ("#ee7fac", "o"), "Reweighted + re-solved": (NEW, "o")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, dwell, title in zip(axes, (0.01, 0.1), ("Default instrument", "Long minimum dwell (0.1 µs)")):
        for method, (color, marker) in styles.items():
            points = [(mean(rows, "time_us", method=method, penalty=p, minimum_dwell=dwell), mean(rows, "delivered_iou", method=method, penalty=p, minimum_dwell=dwell)) for p in PENALTIES]
            ax.plot(*zip(*points), color=color, marker=marker, ms=7, lw=1.8, label=method)
        for method, name in (("Physics-35", "Physics-35"), ("Physics-35, rescaled", "Physics-35, rescaled")):
            ax.plot(mean(rows, "time_us", method=method, minimum_dwell=dwell), mean(rows, "delivered_iou", method=method, minimum_dwell=dwell), "X" if name == "Physics-35" else "D",
                    ms=10, color=INK if name == "Physics-35" else CONTROL, mec=INK, label=name, ls="")
        ax.set(xlabel="Writing time (µs)", ylim=(0, 1.02))
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.grid(color=RULE, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Delivered mean IoU")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Writing time against print quality, after the official recipe (96 validation layouts)", x=0.07, ha="left", fontsize=14, fontweight="bold", y=1.0)
    return fig


def dwell_sweep(rows):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    styles = {"Physics-35": BASE, "Physics-35, rescaled": CONTROL, "Hinge, rounded by the instrument": "#8c5bd6", "Dose penalty": ORANGE, "Checkerboard + re-solved": GREEN, "Reweighted + re-solved": NEW}
    ends = []
    for method, color in styles.items():
        values = [mean(rows, "delivered_iou", method=method, sweep=True, minimum_dwell=d) for d in MINIMUM_DWELLS]
        ax.plot(MINIMUM_DWELLS, values, color=color, marker="o", lw=2)
        ends.append([values[-1], method, color])
    height = -1.0
    for value, method, color in sorted(ends):
        height = max(value, height + 0.06)
        ax.plot([0.201, 0.206], [value, height], color=color, lw=1, clip_on=False)
        ax.text(0.208, height, method, va="center", fontsize=10.5)
    ax.set(xlim=(0, 0.2), ylim=(0, 1.02), xlabel="Shortest dwell the instrument can write (µs)", ylabel="Delivered mean IoU")
    ax.grid(axis="y", color=RULE, lw=0.8)
    top = ax.secondary_xaxis("top", functions=(lambda t: t / 0.075, lambda d: d * 0.075))
    top.set_xlabel("Lowest dose that can be written (the print threshold is 1)", color=SOFT)
    ax.set_title("Re-solving within the instrument's limits keeps the print", loc="left", fontsize=14, fontweight="bold", pad=14)
    return fig


def example(model, targets, doses):
    i, instrument = CASES.index(("rings", 1003)), v2.Instrument(min=0.1)
    fig, axes = plt.subplots(len(doses), 4, figsize=(11, 2.7 * len(doses)), layout="constrained")
    for row, (name, dose) in zip(axes, doses.items()):
        run = execute(dose[i].double(), instrument)
        row[0].set_ylabel(name, color=INK, fontsize=10.5)
        for ax, values in ((row[0], dose[i]), (row[2], run.delivered)):
            image = ax.imshow(values.cpu(), cmap="cividis", vmin=0, vmax=4, origin="lower")
        for ax, values in ((row[1], dose[i].double()), (row[3], run.delivered)):
            printed, wanted = model(values) >= 1, targets[i] > 0
            ax.imshow(torch.where(wanted, torch.where(printed, 1, 2), torch.where(printed, 3, 0)).cpu(), cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
            ax.set_xlabel(f"IoU {step1.iou(model, values, targets[i]).item():.2f}", color=INK)
        row[2].set_xlabel(f"{run.time_us.item():.0f} µs, {run.skipped.item()} points skipped", color=INK)
    for ax, title in zip(axes[0], ("Planned dose", "Planned print", "Delivered dose", "Delivered print")):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.4, label="Dose")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))], loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("One layout on an instrument with a 0.1 µs minimum dwell", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = torch.as_tensor(np.stack([v2.layout(*c) for c in CASES]), device=device)
    fast, model, wanted = forward_model(dtype=torch.float32).to(device), forward_model().to(device), targets.float()
    controls = {"Physics-35": baseline.physics_inverse(fast, wanted), "Physics-35, rescaled": step1.rescaled_physics(fast, wanted)}
    linear = {p: solve(fast, wanted, LOSS, STEPS, dose_weight=p) for p in PENALTIES}
    reweighted = {p: solve_sparse(fast, wanted, LOSS, p, rounds=6, steps=STEPS // 6) for p in PENALTIES}
    resolve = lambda p, instrument: snap_to_instrument(fast, wanted, LOSS, reweighted[p], instrument)

    rows = []
    for instrument in (v2.Instrument(), v2.Instrument(min=0.1)):
        for name, dose in controls.items():
            rows += evaluate(model, targets, dose, instrument, method=name, penalty="", sweep=False)
        for p in PENALTIES:
            for name, dose in (("Dose penalty", linear[p]), ("Penalty + merged pairs", merge_pairs(linear[p])), ("Reweighted penalty", reweighted[p]), ("Reweighted + re-solved", resolve(p, instrument)),
                               ("Dose penalty + re-solved", snap_to_instrument(fast, wanted, LOSS, linear[p], instrument)),
                               ("Checkerboard + re-solved", checkerboard(fast, wanted, LOSS, instrument, steps=STEPS, penalty=p))):
                rows += evaluate(model, targets, dose, instrument, method=name, penalty=p, sweep=False)
    best = 3e-4  # fixed for the sweep: the largest penalty that costs under 0.002 IoU on the default instrument
    for dwell in MINIMUM_DWELLS:
        instrument = v2.Instrument(min=dwell)
        for name, dose in {**controls, "Hinge, rounded by the instrument": linear[0.0], "Dose penalty": linear[best], "Checkerboard + re-solved": checkerboard(fast, wanted, LOSS, instrument, steps=STEPS, penalty=best),
                           "Dose penalty + re-solved": snap_to_instrument(fast, wanted, LOSS, linear[best], instrument), "Reweighted + re-solved": resolve(best, instrument)}.items():
            rows += evaluate(model, targets, dose, instrument, method=name, penalty=best, sweep=True)

    for folder in (OUT, FIGS):
        folder.mkdir(parents=True, exist_ok=True)
    step1.write(rows, OUT / "writing_time.csv")
    long = v2.Instrument(min=0.1)
    maps = {"Physics-35, rescaled": controls["Physics-35, rescaled"], "Hinge": linear[0.0], "Dose penalty": linear[best], "Reweighted\n+ re-solved": resolve(best, long)}
    swept = [r for r in rows if r["sweep"]]
    for name, fig in (("1_time_against_quality.png", trade_off([r for r in rows if not r["sweep"]])), ("2_minimum_dwell_sweep.png", dwell_sweep(swept)), ("3_example_prints.png", example(model, targets, maps))):
        fig.savefig(FIGS / name, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    print(f"{'lowest dwell':>14s}{'lowest dose':>13s}" + "".join(f"{m[:22]:>24s}" for m in dict.fromkeys(r["method"] for r in swept)))
    for dwell in MINIMUM_DWELLS:
        print(f"{dwell:14.2f}{lowest_dose(v2.Instrument(min=dwell)):13.2f}" + "".join(f"{mean(swept, 'delivered_iou', method=m, minimum_dwell=dwell):16.3f} {mean(swept, 'time_us', method=m, minimum_dwell=dwell):4.0f} us" for m in dict.fromkeys(r["method"] for r in swept)))


if __name__ == "__main__":
    main()
