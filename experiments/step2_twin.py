"""Step 2: what happens to each method's dose on the official v2.0 virtual instrument.

    uv run python experiments/step2_twin.py

Uses the settings frozen in Step 1, v2.0 validation layouts and the v2.0
process. Writes results/step2/, results/figs/step2/ and an example recipe in
results/recipes/.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

import step1_compare_losses as step1  # first: it makes src importable
import baseline
from digital_twin import execute, export, forward_model, v2
from step1_figures import BASE, CONTROL, INK, NEW, PRINT_MAP, RULE, SOFT

OUT, FIGS = step1.ROOT / "results" / "step2", step1.ROOT / "results" / "figs" / "step2"
CASES = [(family, seed) for family in ("lines", "dots", "rings") for seed in range(1000, 1032)]
INSTRUMENTS = {
    "Default instrument": v2.Instrument(),
    "Coarse dwell steps (0.1 µs)": v2.Instrument(tick=0.1),
    "Long minimum dwell (0.1 µs)": v2.Instrument(min=0.1),
}
BASELINES = ("Uniform", "Ridge regression", "ML + refinement", "Physics-35")


def methods(model, settings):
    weights = baseline.fit_ridge(model)
    ridge = lambda t: baseline.ridge_dose(t, model, weights)
    tuned = lambda name: lambda t: step1.dose_for(model, t, **settings[name])
    return {
        "Uniform": baseline.uniform_dose,
        "Ridge regression": ridge,
        "ML + refinement": lambda t: baseline.physics_inverse(model, t, steps=5, initial=ridge(t)),
        "Physics-35": lambda t: baseline.physics_inverse(model, t),
        "Physics-35, rescaled": lambda t: step1.rescaled_physics(model, t),
        "BCE, 35 steps": tuned("Development BCE | nominal | 35"),
        "Hinge, 35 steps": tuned("Squared hinge | nominal | 35"),
        "Hinge, 3000 steps": tuned("Squared hinge | nominal | 3000"),
    }


def evaluate(model, targets, doses):
    rows = []
    for name, dose in doses.items():
        planned = step1.iou(model, dose, targets)
        for label, instrument in INSTRUMENTS.items():
            run = execute(dose, instrument)
            delivered = step1.iou(model, run.delivered, targets)
            for i, (family, seed) in enumerate(CASES):
                rows.append(dict(family=family, seed=seed, method=name, instrument=label, planned_iou=planned[i].item(), delivered_iou=delivered[i].item(),
                                 time_us=run.time_us[i].item(), points=run.points[i].item(), skipped=run.skipped[i].item(), mean_dose=dose[i].mean().item()))
    return rows


def mean(rows, field, **where):
    return float(np.mean([r[field] for r in rows if all(r[k] == v for k, v in where.items())]))


def color(name):
    return BASE if name in BASELINES else CONTROL if "rescaled" in name else NEW


def scores(rows, names):
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), sharey=True)
    for ax, label in zip(axes, INSTRUMENTS):
        for position, name in zip(y, names):
            planned, delivered = (mean(rows, k, method=name, instrument=label) for k in ("planned_iou", "delivered_iou"))
            ax.plot([planned, delivered], [position] * 2, color=color(name), lw=1.5, alpha=0.5)
            ax.plot(planned, position, "o", ms=10, color="white", mec=color(name), mew=2)
            ax.plot(delivered, position, "o", ms=10, color=color(name))
            ax.text(max(planned, delivered) + 0.04, position, f"{delivered:.2f}", va="center", fontsize=10)
        ax.set(xlim=(0, 1.18), xticks=(0, 0.5, 1), xlabel="Mean IoU", yticks=y, yticklabels=names)
        ax.set_title(label, loc="left", fontsize=11.5, fontweight="bold")
    times = [mean(rows, "time_us", method=n, instrument="Default instrument") for n in names]
    axes[3].barh(y, times, height=0.6, color=[color(n) for n in names])
    for position, value in zip(y, times):
        axes[3].text(value + 8, position, f"{value:.0f}", va="center", fontsize=10)
    axes[3].set(xlabel="Writing time (µs)", xlim=(0, 1.15 * max(times)))
    axes[3].set_title("Writing time, default instrument", loc="left", fontsize=11.5, fontweight="bold")
    for ax in axes:
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    dot = lambda label, **style: plt.Line2D([], [], ls="", marker="o", ms=9, label=label, **style)
    fig.legend(handles=[dot("Planned dose", mfc="white", mec=SOFT, mew=2), dot("Delivered dose (number shown)", color=SOFT), Patch(color=BASE, label="Official baselines"),
                        Patch(color=CONTROL, label="Simple control"), Patch(color=NEW, label="Step 1 losses")], loc="lower center", ncols=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Official v2.0 twin: what each method plans and what the instrument delivers (96 validation layouts)", x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.02)
    return fig


def example(model, targets, doses):
    """One layout on the instrument with a long minimum dwell."""
    i = CASES.index(("rings", 1003))
    instrument = INSTRUMENTS["Long minimum dwell (0.1 µs)"]
    names = ("Physics-35", "Physics-35, rescaled", "Hinge, 3000 steps")
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), layout="constrained")
    for row, name in zip(axes, names):
        dose = doses[name][i]
        delivered = execute(dose, instrument).delivered
        row[0].set_ylabel(name, color=INK, fontsize=11.5)
        for ax, values in ((row[0], dose), (row[2], delivered)):
            image = ax.imshow(values.cpu(), cmap="cividis", vmin=0, vmax=4, origin="lower")
        for ax, values in ((row[1], dose), (row[3], delivered)):
            printed, wanted = model(values) >= 1, targets[i] > 0
            ax.imshow(torch.where(wanted, torch.where(printed, 1, 2), torch.where(printed, 3, 0)).cpu(), cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
            ax.set_xlabel(f"IoU {step1.iou(model, values, targets[i]).item():.2f}", color=INK)
    for ax, title in zip(axes[0], ("Planned dose", "Planned print", "Delivered dose", "Delivered print")):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.4, label="Dose")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))], loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("A minimum dwell of 0.1 µs drops every dose below 1.27", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    settings = json.loads((step1.OUT / "settings.json").read_text())
    targets = torch.as_tensor(np.stack([v2.layout(*c) for c in CASES]), device=device)
    model = forward_model().to(device)
    plans = {name: plan(targets) for name, plan in methods(model, settings).items()}
    rows = evaluate(model, targets, plans)
    for folder in (OUT, FIGS):
        folder.mkdir(parents=True, exist_ok=True)
    step1.write(rows, OUT / "execution.csv")
    for name, fig in (("1_planned_and_delivered.png", scores(rows, list(plans))), ("2_minimum_dwell_example.png", example(model, targets, plans))):
        fig.savefig(FIGS / name, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    i = CASES.index(("rings", 1003))
    result = export(step1.ROOT / "results" / "recipes" / "rings_1003_hinge", targets[i].cpu().numpy(), plans["Hinge, 3000 steps"][i].cpu().numpy())
    print("official recipe for the example:", {k: result["recipe"][k] for k in ("estimated_us", "skipped", "clipped")}, "developed IoU", result["metrics"] if "metrics" in result else "")
    for label in INSTRUMENTS:
        print(label)
        for name in plans:
            print(f"   {name:24s} planned {mean(rows, 'planned_iou', method=name, instrument=label):.3f}  delivered {mean(rows, 'delivered_iou', method=name, instrument=label):.3f}  time {mean(rows, 'time_us', method=name, instrument=label):.0f} us")


if __name__ == "__main__":
    main()
