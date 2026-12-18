"""Step 1: compare dose-optimisation losses.

    uv run python experiments/step1_compare_losses.py validate   # tune, then freeze the settings
    uv run python experiments/step1_compare_losses.py confirm    # new layouts, once
    uv run python experiments/step1_compare_losses.py official   # official splits, once

Results go to results/step1/. Tuning uses validation layouts only, and is
refused once the confirmation layouts have been scored. Round 1 is kept in
results/step1/round1/. It used seeds 2000-2031 for confirmation and scored the
official splits once, so this is their second scoring.
"""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import baseline  # noqa: E402
from baseline import BOWTIES, HELD_OUT, NOMINAL, SHIFTED, geometry, metrics  # noqa: E402
from forward_model import ForwardModel, shift  # noqa: E402
from losses import DevelopmentBCE, DevelopmentMSE, ExposureMSE, SquaredHinge, pixel_weights  # noqa: E402
from margin_solver import residual, solve, solve_staged  # noqa: E402
from stats import paired as paired_interval  # noqa: E402, F401  (resamples whole layout seeds: families of one seed share geometry)

OUT = ROOT / "results" / "step1"
FAMILIES = ("lines", "dots", "rings")
VALIDATION = [(family, seed) for family in FAMILIES for seed in range(1000, 1032)]
CONFIRMATION = [(family, seed) for family in FAMILIES for seed in range(3000, 3032)]

VARIATIONS = {
    "gain -10%": replace(NOMINAL, gain=0.9),
    "gain +10%": replace(NOMINAL, gain=1.1),
    "blur -15%": replace(NOMINAL, core=0.85 * NOMINAL.core),
    "blur +15%": replace(NOMINAL, core=1.15 * NOMINAL.core),
}
DRIFTS = [replace(NOMINAL, dx=NOMINAL.dx + dx, dy=NOMINAL.dy + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]

SHARPNESS = (3, 6, 12, 24, 48, 96, 192)
LOSSES = {
    "Exposure MSE": (ExposureMSE, (1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.2)),
    "Development MSE": (DevelopmentMSE, SHARPNESS),
    "Development MSE, staged": (None, SHARPNESS),
    "Development BCE": (DevelopmentBCE, SHARPNESS),
    "Squared hinge": (SquaredHinge, (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)),
}
RATIOS = (1, 2, 4, 8, 16, 32, "balanced")
SHORT = 35  # the official budget, where the step size matters and is tuned
BUDGETS = (SHORT, 3000)
STEP_FACTORS = (1, 2, 4, 8, 16)  # multiples of the always-safe step
TIE = 0.001
AS_PROPOSED = dict(loss="Squared hinge", scale=0.2, ratio="balanced", step_factor=1, accelerate=True)
KEYS = ("loss", "scale", "ratio", "step_factor", "accelerate", "steps")


def load(cases, device):
    return torch.as_tensor(np.stack([geometry(*case) for case in cases]), device=device)


def iou(model, dose, targets):
    printed, wanted = model(dose) >= 1, targets > 0
    overlap, union = (printed & wanted).sum((-2, -1)), (printed | wanted).sum((-2, -1))
    return torch.where(union == 0, 1.0, overlap / union.clamp(min=1))


def final_loss(loss, scale):
    kind = LOSSES[loss][0]
    return DevelopmentMSE(scale) if kind is None else kind(scale)


def dose_for(model, targets, loss, scale, ratio, steps, **options):
    weights = None if ratio == 1 else pixel_weights(targets, ratio)
    if LOSSES[loss][0] is None:
        return solve_staged(model, targets, scale, steps, weights=weights, **options)
    return solve(model, targets, final_loss(loss, scale), steps, weights=weights, **options)


def rescaled_physics(model, targets):
    """Physics-35 with the dose scale that prints best under the nominal process, per layout."""
    physics = baseline.physics_inverse(model, targets)
    scales = torch.linspace(1, 5, 81, device=targets.device, dtype=targets.dtype)
    options = torch.stack([(k * physics).clamp(max=model.process.cap) for k in scales])
    best = torch.stack([iou(model, option, targets) for option in options]).argmax(0)
    return options[best, torch.arange(len(targets), device=targets.device)]


def score(dose, targets, models):
    """Mean scores: nominal, varied (four variations), robust (all five) and drift."""
    nominal, variations, drifts = models
    varied = {name: iou(m, dose, targets).mean().item() for name, m in variations.items()}
    n = iou(nominal, dose, targets).mean().item()
    return dict(nominal=n, varied=float(np.mean(list(varied.values()))), robust=float(np.mean([n, *varied.values()])),
                drift=float(np.mean([iou(m, dose, targets).mean().item() for m in drifts])),
                **varied, mean_dose=dose.mean().item())


def choose(rows, setting):
    """Nominal: best nominal score, with near ties settled by the varied score. Robust: best robust score."""
    if setting == "robust":
        return max(rows, key=lambda r: r["robust"])
    best = max(r["nominal"] for r in rows)
    return max((r for r in rows if r["nominal"] >= best - TIE), key=lambda r: r["varied"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(settings, out):
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    (out / "settings.sha256").write_text(digest(out / "settings.json") + "\n")


def check_stage(stage, out):
    settings, confirmation, official = (out / name for name in ("settings.json", "confirmation.csv", "official.csv"))
    if stage in ("validate", "confirm") and confirmation.exists():
        sys.exit(f"{confirmation} already exists: the confirmation layouts have been scored, so nothing may be retuned or repeated.")
    if stage == "confirm" and not settings.exists():
        sys.exit("No frozen settings. Run the validate stage first.")
    if stage != "validate" and settings.exists() and digest(settings) != (out / "settings.sha256").read_text().strip():
        sys.exit(f"{settings} has changed since it was frozen.")
    if stage == "official" and not confirmation.exists():
        sys.exit("Run the confirm stage first.")
    if stage == "official" and official.exists():
        sys.exit(f"{official} already exists: the official splits have been scored.")


def write(rows, path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(out, device):
    nominal = ForwardModel(NOMINAL).to(device)
    models = nominal, {k: ForwardModel(p).to(device) for k, p in VARIATIONS.items()}, [ForwardModel(p).to(device) for p in DRIFTS]
    targets = load(VALIDATION, device)
    rows = []
    for loss, (_, scales) in LOSSES.items():
        for scale in scales:
            for ratio in RATIOS:
                weights = None if ratio == 1 else pixel_weights(targets, ratio)
                runs = [(SHORT, factor, accelerate) for factor in STEP_FACTORS for accelerate in (True, False)]
                runs += [(steps, 1, True) for steps in BUDGETS if steps != SHORT]
                for steps, factor, accelerate in runs:
                    chosen = dict(loss=loss, scale=scale, ratio=ratio, step_factor=factor, accelerate=accelerate, steps=steps)
                    dose = dose_for(nominal, targets, **chosen)
                    left = residual(nominal, targets, final_loss(loss, scale), dose, weights=weights).max().item()
                    rows.append(dict(**chosen, **score(dose, targets, models), residual=left))
        print(f"tuned {loss}", flush=True)
    write(rows, out / "validation.csv")

    settings = {}
    for steps in BUDGETS:
        for loss in LOSSES:
            mine = [r for r in rows if r["loss"] == loss and r["steps"] == steps and r["accelerate"]]
            for setting in ("nominal", "robust"):
                picked = choose(mine, setting)
                settings[f"{loss} | {setting} | {steps}"] = {k: picked[k] for k in KEYS}
            if steps == SHORT:
                picked = choose([r for r in rows if r["loss"] == loss and not r["accelerate"]], "nominal")
                settings[f"{loss} | plain descent | {steps}"] = {k: picked[k] for k in KEYS}
        settings[f"Squared hinge | as proposed | {steps}"] = dict(**AS_PROPOSED, steps=steps)
    freeze(settings, out)

    generator = torch.Generator(device).manual_seed(0)
    starts = {
        "1.6 T": None,
        "1.6 T, drift-corrected": shift(1.6 * targets, -NOMINAL.dx, -NOMINAL.dy),
        "zero": torch.zeros_like(targets),
        "random": 4 * torch.rand(targets.shape, generator=generator, device=device, dtype=targets.dtype),
    }
    extras = []
    for name, chosen in settings.items():
        if " | nominal | " not in name:
            continue
        for start, initial in starts.items():
            extras.append(dict(check="starting dose", method=name, value=start, **score(dose_for(nominal, targets, **chosen, initial=initial), targets, models)))
        for dose_weight in (0.0, 0.001, 0.008, 0.03):
            extras.append(dict(check="dose weight", method=name, value=dose_weight, **score(dose_for(nominal, targets, **chosen, dose_weight=dose_weight), targets, models)))
    for name, dose in (("Physics 35", baseline.physics_inverse(nominal, targets)), ("Physics 35, rescaled", rescaled_physics(nominal, targets))):
        extras.append(dict(check="control", method=name, value="", **score(dose, targets, models)))
    write(extras, out / "validation_extras.csv")


def planners(model, settings):
    out = {"Physics 35": lambda t: baseline.physics_inverse(model, t), "Physics 35, rescaled": lambda t: rescaled_physics(model, t)}
    for name, chosen in settings.items():
        out[name] = lambda t, chosen=chosen: dose_for(model, t, **chosen)
    return out


def confirm(out, device):
    settings = json.loads((out / "settings.json").read_text())
    nominal = ForwardModel(NOMINAL).to(device)
    conditions = {"nominal": nominal, **{k: ForwardModel(p).to(device) for k, p in VARIATIONS.items()}}
    targets = load(CONFIRMATION, device)
    rows = []
    for name, plan in planners(nominal, settings).items():
        dose = plan(targets)
        scores = {k: iou(m, dose, targets).tolist() for k, m in conditions.items()}
        for i, (family, seed) in enumerate(CONFIRMATION):
            rows.append(dict(family=family, seed=seed, method=name, mean_dose=dose[i].mean().item(), **{k: v[i] for k, v in scores.items()}))
    write(rows, out / "confirmation.csv")


def official(out):
    """Official protocol: one layout at a time on one CPU thread, planned with the nominal process."""
    torch.set_num_threads(1)
    settings = json.loads((out / "settings.json").read_text())
    nominal, shifted = ForwardModel(NOMINAL), ForwardModel(SHIFTED)
    weights = baseline.fit_ridge(nominal)
    methods = {
        "Uniform": baseline.uniform_dose,
        "ML": lambda t: baseline.ridge_dose(t, nominal, weights),
        "ML + refine 5": lambda t: baseline.physics_inverse(nominal, t, steps=5, initial=baseline.ridge_dose(t, nominal, weights)),
        **planners(nominal, settings),
    }
    for plan in methods.values():  # leave one-time start-up costs out of the timings
        plan(load([("lines", 0)], "cpu"))
    plans = {}
    for case in HELD_OUT + BOWTIES:
        target = load([case], "cpu")
        for name, plan in methods.items():
            start = perf_counter()
            dose = plan(target)
            plans[case, name] = dose, 1e3 * (perf_counter() - start)
    rows = []
    for split, cases, evaluator in (("Held-out layouts", HELD_OUT, nominal), ("Unseen bowties", BOWTIES, nominal), ("Process shift", HELD_OUT, shifted)):
        for family, seed in cases:
            mask = geometry(family, seed)
            for name in methods:
                dose, ms = plans[(family, seed), name]
                rows.append(dict(split=split, family=family, seed=seed, method=name, ms=ms, mean_dose=dose.mean().item(),
                                 **metrics((evaluator(dose)[0] >= 1).numpy(), mask, NOMINAL.pitch)))
    write(rows, out / "official.csv")


def run(stage, out, device):
    check_stage(stage, out)
    if stage == "official":
        official(out)
    else:
        {"validate": validate, "confirm": confirm}[stage](out, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("validate", "confirm", "official"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run(args.stage, OUT, args.device)
    print(f"{args.stage} finished, results in {OUT}")


if __name__ == "__main__":
    main()
