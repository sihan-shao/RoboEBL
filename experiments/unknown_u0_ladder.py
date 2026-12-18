"""U0: where does the score go under unknown processes? Tuning processes only (process seed 77), the full method, nothing trained.

    uv run python experiments/unknown_u0_ladder.py    # needs a CUDA GPU; writes results/unknown/u0/

Every rung plans with the full method and is scored on a noisy print, with the same random numbers:
  R0  the calibrated process (table C's procedure)
  R1  R0 with the alignment mark (scored away from the mark)
  R2  R0, told the jump that happened after calibration
  R2n R2, also told the true noise level
  R3  the true parameters of the model family (gain, core, halo, fraction, drift, astigmatism, creep) and the true noise
  R4  as R3, in a world without the effects outside the model (Gaussian blur, no tail, uncorrelated noise)
  R6  that same simpler world, calibrated from its own print, told the jump: estimation error when the model is right
"""
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import step7_benchmark as s7
from calibration import Calibrator
from digital_twin import execute
from pipeline import plan
from reality import Reality
from step3_calibration import iou, per_layout

OUT = ROOT / "results" / "unknown" / "u0"
OUT.mkdir(parents=True, exist_ok=True)
dev, SLOW = "cuda", s7.SLOW
trial = s7.Trial(s7.TUNING, dev)
T, N, L = trial.targets, trial.n, trial.targets.shape[1]
col = lambda values: torch.tensor([[float(v)] for v in values], device=dev, dtype=torch.float32)
true_noise = col(r.settings.noise for r in trial.after)
order = true_noise[:, 0].argsort()
crosses = torch.tensor([[f == "crosses" for f, _ in own] for own in trial.names], device=dev)
print(f"processes {N}, layouts per process {L} ({int(crosses[0].sum())} crosses)", flush=True)

# ---- how well the calibration finds each parameter (before the jump)
fitted = {k: v[:, 0].cpu().numpy() for k, v in trial.known.items()} | {"noise": trial.noise[:, 0].cpu().numpy()}
real = {k: np.array([getattr(r.settings, k) for r in trial.before]) for k in ("gain", "core", "halo", "fraction", "dx", "dy", "noise", "astigmatism")}
real |= {"creep_x": np.array([r.settings.creep[0] for r in trial.before]), "creep_y": np.array([r.settings.creep[1] for r in trial.before])}
print("calibration: fitted against true (the fit keeps the halo at its nominal width)")
for k in ("gain", "core", "halo", "fraction", "dx", "dy", "noise", "astigmatism", "creep_x", "creep_y"):
    f, t = fitted[k], real[k]
    r = float(np.corrcoef(f, t)[0, 1]) if f.std() > 0 else float("nan")
    print(f"  {k:12s} mean abs error {np.abs(f - t).mean():.4f}  bias {np.mean(f - t):+.4f}  correlation {r:+.3f}  true range {t.min():.3f} to {t.max():.3f}", flush=True)


def score(doses, realities, where=None):
    run = execute(doses.double(), SLOW)
    printed = torch.stack([r.develop(d, trial.random(3, i)) for i, (r, d) in enumerate(zip(realities, run.delivered))])
    return iou(printed, T, where), run


def say(name, doses, realities, where=None):
    s, run = score(doses, realities, where)
    thirds = " ".join(f"{x.mean().item():.3f}" for x in s.mean(1)[order].chunk(3))
    print(f"{name:66s} {s.mean().item():.4f}  by noise thirds {thirds}  official {s[~crosses].mean().item():.3f} crosses {s[crosses].mean().item():.3f}  writing {run.time_us.mean():.0f} us", flush=True)
    return s


full = lambda process, noise: trial.chunks(lambda p, t, e: plan(p, t, e, SLOW), process, T, noise)
jump = {k: col(getattr(a.settings, k) - getattr(b.settings, k) for a, b in zip(trial.after, trial.before)) for k in ("dx", "dy")}
print(f"jump after calibration: mean size {torch.hypot(jump['dx'], jump['dy']).mean().item():.3f} px, largest {torch.hypot(jump['dx'], jump['dy']).max().item():.3f}", flush=True)
told = trial.known | {k: trial.known[k] + jump[k] for k in jump}
truth = {k: col(getattr(r.settings, k) for r in trial.after) for k in ("gain", "core", "halo", "fraction", "dx", "dy", "astigmatism")}
truth |= {"creep_x": col(r.settings.creep[0] for r in trial.after), "creep_y": col(r.settings.creep[1] for r in trial.after)}

results = {}
results["R0"] = say("R0  calibrated (table C's procedure)", full(trial.known, trial.noise), trial.after)
marked, seen, away = trial.read_marks(trial.known, trial.noise)
results["R1"] = say("R1  calibrated + alignment mark (scored away from the mark)", full(marked, trial.noise), trial.after, where=away)
left = torch.hypot(marked["dx"] - told["dx"], marked["dy"] - told["dy"])
print(f"    the mark leaves a drift error of {left.mean().item():.3f} px on average (median {left.median().item():.3f}, 90th percentile {left.flatten().quantile(0.9).item():.3f})", flush=True)
results["R2"] = say("R2  calibrated, told the jump after calibration", full(told, trial.noise), trial.after)
results["R2n"] = say("R2n calibrated, told the jump and the true noise", full(told, true_noise), trial.after)
results["R3"] = say("R3  true parameters of the model family, true noise", full(truth, true_noise), trial.after)
simple = [Reality(replace(r.settings, shape=2.0, tail=0.0, noise_length=0.0)) for r in trial.after]
results["R4"] = say("R4  as R3, in a world without the effects outside the model", full(truth, true_noise), simple)

# the simpler world calibrated from its own print
calibrator = Calibrator(torch.from_numpy(np.load(s7.SLOW_PATTERN)), device=dev, extended=True)
before = [Reality(replace(r.settings, shape=2.0, tail=0.0, noise_length=0.0)) for r in trial.before]
fit = calibrator.fit(torch.stack([r.develop(calibrator.dose, trial.random(1, i)) for i, r in enumerate(before)]))
known, noise = per_layout(calibrator.process(fit.mean)), fit.best["noise"].float()[:, None]
results["R6"] = say("R6  the simpler world, calibrated from its own print, told the jump", full(known | {k: known[k] + jump[k] for k in jump}, noise), simple)
results["R6b"] = say("R6b the simpler world, calibrated from its own print, jump unknown", full(known, noise), simple)
np.savez_compressed(OUT / "ladder.npz", true_noise=true_noise.cpu().numpy(), crosses=crosses.cpu().numpy(), **{k: v.cpu().numpy() for k, v in results.items()})
