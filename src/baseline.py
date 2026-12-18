"""Reproduce the four official TwinLitho baselines with the PyTorch model.

    uv run python src/baseline.py                  # CPU, as in the official notebook
    uv run python src/baseline.py --device cuda

The test layouts and the scoring function are the official NumPy code, so only
the dose calculation and the forward model are new. Results are checked against
TwinLitho/reference-results/benchmark.csv row by row.
"""
import argparse
import csv
import math
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TwinLitho"))
from twinlitho import PRESETS, geometry, metrics  # noqa: E402

from forward_model import ForwardModel  # noqa: E402

SEED = 2026
NOMINAL = replace(PRESETS["SEM", "PMMA/Si"], dx=2, dy=-1)
SHIFTED = replace(NOMINAL, dx=4, dy=0, gain=0.87, core=1.35)  # for scoring only, never for planning

TRAIN = [(family, seed) for family in ("lines", "dots", "rings") for seed in range(12)]
HELD_OUT = [(family, seed) for family in ("lines", "dots", "rings") for seed in range(100, 104)]
BOWTIES = [("bowtie", seed) for seed in range(200, 208)]

METHODS = ("Uniform", "Physics 35", "ML", "ML + refine 5")
SPLITS = ("Held-out layouts", "Unseen bowties", "Process shift")
FIELDS = ("split", "family", "seed", "method", "ms", "mean_dose", "IoU", "Dice", "edge_nm")
TOLERANCE = {"IoU": 1e-12, "Dice": 1e-12, "edge_nm": 1e-12, "mean_dose": 1e-10}


def uniform_dose(target):
    return 1.6 * target


@torch.no_grad()
def physics_inverse(model, target, steps=35, initial=None, penalty=0.008):
    """Projected gradient descent on exposure error plus a dose penalty."""
    cap = model.process.cap
    rate = 0.95 / model.process.gain**2
    dose = (uniform_dose(target) if initial is None else initial).clamp(0, cap)
    for _ in range(steps):
        residual = model(dose) - 1.4 * target
        dose = (dose - rate * (model.adjoint(residual) + penalty)).clamp(0, cap)
    return dose


def features(target, model):
    """Six features per pixel, shape (..., height, width, 6)."""
    full = model.adjoint(target)
    return torch.stack([torch.ones_like(target), target, full, model.blur_core(target),
                        full**2, target * full], dim=-1)


def notebook_rng():
    """The notebook's generator, advanced to where it samples training pixels.

    One generator is shared by the whole notebook. Two earlier cells draw from
    it, and the ridge weights only match if those draws are repeated.
    """
    rng = np.random.default_rng(SEED)
    rng.normal(size=(2, 80, 80))  # adjoint check
    rng.normal(0, 0.04, 140)      # noise on the synthetic PSF measurement
    return rng


def fit_ridge(model, cases=TRAIN, ridge=0.005, pixels=1800):
    """Fit the official ridge regression to 35-step physics doses."""
    rng = notebook_rng()
    device, dtype = model.core_rows.device, model.core_rows.dtype
    targets = torch.as_tensor(np.stack([geometry(*case) for case in cases]), device=device, dtype=dtype)
    picks = [rng.choice(targets[0].numel(), size=pixels, replace=False) for _ in cases]
    picks = torch.as_tensor(np.stack(picks), device=device)
    x = features(targets, model).flatten(1, 2)
    x = torch.cat([layout[ids] for layout, ids in zip(x, picks)])
    y = physics_inverse(model, targets).flatten(1).gather(1, picks).flatten()
    penalty = ridge * torch.diag(torch.tensor([0, 1, 1, 1, 1, 1], device=device, dtype=dtype))
    return torch.linalg.solve(x.T @ x / len(x) + penalty, x.T @ y / len(x))


def ridge_dose(target, model, weights):
    return (features(target, model) @ weights).clamp(0, model.process.cap)


def run_benchmark(device="cpu"):
    """Score all four methods on the three official splits, one layout at a time."""
    planner, shifted = ForwardModel(NOMINAL).to(device), ForwardModel(SHIFTED).to(device)
    weights = fit_ridge(planner)
    methods = {
        "Uniform": uniform_dose,
        "Physics 35": lambda t: physics_inverse(planner, t),
        "ML": lambda t: ridge_dose(t, planner, weights),
        "ML + refine 5": lambda t: physics_inverse(planner, t, steps=5, initial=ridge_dose(t, planner, weights)),
    }
    sync = torch.cuda.synchronize if torch.device(device).type == "cuda" else lambda: None
    for method in methods.values():  # leave one-time start-up costs out of the timings
        method(torch.ones(80, 80, device=device, dtype=torch.float64))

    rows = []
    for split, cases, evaluator in zip(SPLITS, (HELD_OUT, BOWTIES, HELD_OUT), (planner, planner, shifted)):
        for family, seed in cases:
            mask = geometry(family, seed)
            target = torch.as_tensor(mask, device=device)
            for name in METHODS:
                sync()
                start = perf_counter()
                dose = methods[name](target)
                sync()
                ms = 1e3 * (perf_counter() - start)
                printed = (evaluator(dose) >= 1).cpu().numpy()
                rows.append(dict(split=split, family=family, seed=seed, method=name, ms=ms,
                                 mean_dose=dose.mean().item(), **metrics(printed, mask, NOMINAL.pitch)))
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def max_difference(rows, reference):
    """Largest absolute difference per score. A contour missing on one side only counts as infinite."""
    def gap(a, b):
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return 0.0 if math.isnan(a) and math.isnan(b) else math.inf
        return abs(a - b)
    return {field: max(gap(r[field], q[field]) for r, q in zip(rows, reference, strict=True)) for field in TOLERANCE}


def summary(rows):
    lines = [f"{'Method':15s}" + "".join(f"{split:>18s}" for split in SPLITS) + f"{'ms per layout':>16s}"]
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        ious = [np.mean([r["IoU"] for r in mine if r["split"] == split]) for split in SPLITS]
        lines.append(f"{method:15s}" + "".join(f"{v:18.3f}" for v in ious) + f"{np.mean([r['ms'] for r in mine]):16.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "step0" / "pytorch" / "benchmark.csv")
    args = parser.parse_args()

    rows = run_benchmark(args.device)
    write_csv(rows, args.out)
    with (ROOT / "TwinLitho" / "reference-results" / "benchmark.csv").open(newline="") as handle:
        differences = max_difference(rows, list(csv.DictReader(handle)))

    print(f"Mean IoU, PyTorch on {args.device}\n{summary(rows)}\n\nLargest difference from the official reference, over {len(rows)} rows:")
    for field, value in differences.items():
        print(f"  {field:10s}{value:.1e}  {'ok' if value <= TOLERANCE[field] else 'MISMATCH'}")
    print(f"Saved {args.out}")
    return int(any(value > TOLERANCE[field] for field, value in differences.items()))


if __name__ == "__main__":
    sys.exit(main())
