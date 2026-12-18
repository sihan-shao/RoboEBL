"""Supporting numbers and the recipe figure for the report.

    uv run python experiments/step7_extras.py

Validation layouts only. Writes results/step7/precision.csv (32-bit against
64-bit planning), results/step7/marks.csv (how well a mark reveals late drift)
and results/figs/step7/5_recipe.png (the exported recipe of the demo).
"""
import json
from dataclasses import replace
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import step1_compare_losses as step1  # first: it makes src importable
import step3_calibration as step3
from alignment import marks, read_shift
from baseline import NOMINAL
from calibration import Calibrator
from digital_twin import execute
from losses import DevelopmentBCE, SquaredHinge
from margin_solver import solve
from process_model import ProcessModel, parameters
from reality import Reality
from step1_figures import INK, PRINT_MAP

OUT, FIGS = step1.ROOT / "results" / "step7", step1.ROOT / "results" / "figs" / "step7"


def precision(device):
    """The same solve in 64-bit and 32-bit, scored in 64-bit."""
    targets, rows = step1.load(step1.VALIDATION, device), []
    exact = ProcessModel(**parameters(NOMINAL, device))
    for loss in (SquaredHinge(0.1), SquaredHinge(0.05), DevelopmentBCE(24)):
        for steps in (35, 200, 3000):
            found = {}
            for dtype in (torch.float64, torch.float32):
                model = ProcessModel(**parameters(NOMINAL, device, dtype))
                solve(model, targets.to(dtype), loss, 5)
                if device == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                dose = solve(model, targets.to(dtype), loss, steps)
                if device == "cuda":
                    torch.cuda.synchronize()
                found[dtype] = step1.iou(exact, dose.double(), targets), perf_counter() - start
            (a, slow), (b, fast) = found[torch.float64], found[torch.float32]
            rows.append(dict(device=torch.cuda.get_device_name() if device == "cuda" else "cpu", loss=repr(loss), steps=steps, layouts=len(targets), layouts_with_another_iou=int((a != b).sum()), largest_iou_change=(a - b).abs().max().item(), seconds_64_bit=slow, seconds_32_bit=fast))
            print(rows[-1], flush=True)
    step1.write(rows, OUT / "precision.csv")


def mark_accuracy(device):
    """Error of the drift read from one mark, for late jumps of random size and direction."""
    targets = step1.load([(f, s) for f in step1.FAMILIES for s in range(1000, 1016)], device).float()
    processes, rows = step3.unknown_processes(32, seed=100), []
    for noise in (0.02, 0.05, 0.10):
        before = [Reality(replace(p, noise=noise)) for p in processes]
        jump = np.random.default_rng(0).uniform(-1, 1, (32, 2))
        after = [Reality(replace(r.settings, dx=r.settings.dx + x, dy=r.settings.dy + y)) for r, (x, y) in zip(before, jump)]
        calibrator = Calibrator(torch.from_numpy(np.load(step3.PATTERN)), device=device, extended=True)
        random = torch.Generator(device).manual_seed(0)
        fit = calibrator.fit(torch.stack([r.develop(calibrator.dose, random) for r in before]))
        known = step3.per_layout(calibrator.process(fit.mean))
        mark = execute(step3.in_chunks(lambda p: marks(p, targets), 32, known).double()).delivered
        seen = torch.stack([r.develop(m, random) for r, m in zip(after, mark)])
        error = (read_shift(seen, mark.float(), known, fit.best["noise"].float()) - torch.as_tensor(jump, device=device, dtype=torch.float32)[:, None]).norm(dim=-1)
        rows.append(dict(noise=noise, marks=error.numel(), median_error_px=error.median().item(), rms_error_px=error.square().mean().sqrt().item(), rms_jump_px=float(np.sqrt((jump**2).sum(1).mean())), printed_pixels=seen.sum((-2, -1)).double().mean().item()))
        print(rows[-1], flush=True)
    step1.write(rows, OUT / "marks.csv")


def recipe_figure():
    result = json.loads((step1.ROOT / "results" / "recipes" / "demo_rings.json").read_text())
    target, planned, delivered, printed = (np.array(result[k]) for k in ("target", "planned_dose", "delivered_dose", "developed"))
    recipe = result["recipe"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5), layout="constrained")
    binary = ListedColormap(["#15140f", "#e9e6dc"])
    axes[0].imshow(target, cmap=binary, origin="lower")
    for ax, dose in zip(axes[1:3], (planned, delivered)):
        image = ax.imshow(dose, cmap="cividis", vmin=0, vmax=4, origin="lower")
    axes[3].imshow(printed, cmap=binary, origin="lower")
    axes[4].imshow(np.where(target > 0, np.where(printed > 0, 1, 2), np.where(printed > 0, 3, 0)), cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
    for ax, title in zip(axes, ("Target", "Planned dose", "Delivered dose", "Developed pattern", "Error map")):
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    axes[4].set_xlabel(f"IoU {result['scores'][1][0]:.3f}", color=INK)
    axes[2].set_xlabel(f"{len(recipe['commands'])} points, {recipe['estimated_us']:.0f} µs, dose error {recipe['rmse']:.3f}", color=INK)
    fig.colorbar(image, ax=axes[2], shrink=0.8, label="Dose")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))], loc="outside lower right", ncols=3, frameon=False)
    fig.savefig(FIGS / "5_recipe.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recipe_figure()
    mark_accuracy(device)
    precision(device)


if __name__ == "__main__":
    main()
