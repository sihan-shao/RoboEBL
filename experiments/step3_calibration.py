"""Step 3: does one calibration print rescue an unknown process, even one our model cannot describe?

    uv run python experiments/step3_calibration.py

Every case draws unknown processes, prints the calibration pattern once, fits
the process, plans the doses, rounds them as the default instrument does, and
prints them with the same unknown process. Validation layouts only.

The methods without full calibration get the best of six margins for each
case, picked afterwards on the scores themselves. That favours them. The full
method is the same everywhere and has nothing to pick.

Writes results/step3/calibration.csv and results/figs/step3/.
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alignment import add_shift, marks, mid_field_drift, read_shift  # noqa: E402
from baseline import NOMINAL, geometry  # noqa: E402
from calibration import Calibrator  # noqa: E402
from digital_twin import execute  # noqa: E402
from losses import SquaredHinge, pixel_weights  # noqa: E402
from margin_solver import solve  # noqa: E402
from pattern_design import PATTERN  # noqa: E402
from pipeline import plan  # noqa: E402
from process_model import ProcessModel, parameters  # noqa: E402
from reality import Reality, truth  # noqa: E402

CASES = {  # what the process does that our model may not know about
    "Model is right": {},
    "Noise 5%": dict(noise=0.05),
    "Noise 10%": dict(noise=0.10),
    "Noise 5%, correlated over 3 px": dict(noise=0.05, noise_length=3.0),
    "Noise 10%, correlated over 3 px": dict(noise=0.10, noise_length=3.0),
    "Heavy-tailed blur": dict(shape=1.4),
    "Flat-topped blur": dict(shape=3.0),
    "Extra mid-range tail, 10%": dict(tail=0.10),
    "Astigmatism 15%": dict(astigmatism=0.15),
    "Wrong backscatter": dict(halo=17.0, fraction=0.25),
    "Drift creeps 1 px while writing": dict(creep=(1.0, 0.5)),
    "Drift creeps 2 px while writing": dict(creep=(2.0, 1.0)),
    "All of these, mild": dict(noise=0.05, noise_length=2.0, shape=1.7, tail=0.05, astigmatism=0.08, halo=15.0, fraction=0.21, creep=(0.5, 0.3)),
    "All of these, strong": dict(noise=0.08, noise_length=3.0, shape=1.5, tail=0.10, astigmatism=0.15, halo=17.0, fraction=0.24, creep=(1.0, 0.6)),
}
JUMPS = (0.5, 1.0, 2.0)  # pixels of drift between calibration and writing, with 5% noise
MARGINS = {"0.1": (0.1, 1), "0.2": (0.2, 1), "0.2, foreground x4": (0.2, 4), "0.3": (0.3, 1), "0.3, foreground x4": (0.3, 4), "0.5, foreground x4": (0.5, 4)}


def unknown_processes(n, seed):
    u = np.random.default_rng(seed).random((n, 4))
    return [replace(truth(NOMINAL), gain=0.85 + 0.3 * a, core=0.85 + 0.55 * b, dx=4 * c, dy=-3 + 4 * d) for a, b, c, d in u]


def iou(printed, targets, where=None):
    wanted = targets > 0
    both, either = printed & wanted, printed | wanted
    if where is not None:
        both, either = both & where, either & where
    return both.sum((-2, -1)) / either.sum((-2, -1)).clamp(min=1)


def in_chunks(f, n, *arguments, size=8):
    """Run f on a few processes at a time, to limit memory."""
    cut = lambda a, i: {k: v[i : i + size] for k, v in a.items()} if isinstance(a, dict) else a[i : i + size]
    return torch.cat([f(*(cut(a, i) for a in arguments)) for i in range(0, n, size)])


def with_margin(process, targets, margin, ratio, steps=200):
    weights = None if ratio == 1 else pixel_weights(targets, ratio)
    return solve(ProcessModel(**process), targets, SquaredHinge(margin), steps, weights=weights)


def per_layout(process, dtype=torch.float32):
    return {k: v.to(dtype)[:, None] for k, v in process.items()}


def run_case(name, deviations, jump, targets, calibrators, processes, seed=0):
    device, n = targets.device, len(processes)
    real = [Reality(replace(p, **deviations)) for p in processes]
    angle = 2 * np.pi * np.random.default_rng(seed).random(n)
    later = [Reality(replace(r.settings, dx=r.settings.dx + jump * np.cos(a), dy=r.settings.dy + jump * np.sin(a))) for r, a in zip(real, angle)]
    wanted = targets.float().expand(n, *targets.shape)

    def score(doses, marked=None, where=None):
        out = []
        for i, (r, dose) in enumerate(zip(later, doses)):
            printed = r.develop(execute(dose.double()).delivered, torch.Generator(device).manual_seed(seed + 1 + i))
            out.append(iou(printed if marked is None else printed | marked[i], targets, None if where is None else where[i]))
        return torch.stack(out)

    nominal = {k: v.expand(n) for k, v in parameters(NOMINAL, device).items()}
    fits = {}
    for label, calibrator in calibrators.items():
        generator = torch.Generator(device).manual_seed(seed)
        fits[label] = calibrator.fit(torch.stack([r.develop(calibrator.dose, generator) for r in real]))
    process = {label: calibrators[label].process(fit.mean) for label, fit in fits.items()}
    scores, margins = {}, {}

    def best_margin(label, known):
        tried = {m: score(in_chunks(lambda p, t: with_margin(p, t, *setting), n, per_layout(known), wanted)) for m, setting in MARGINS.items()}
        scores[label] = max(tried.values(), key=lambda s: s.mean())
        margins.update({f"{label}, margin {m}": s for m, s in tried.items()})

    best_margin("No calibration", nominal)
    best_margin("Drift only", nominal | mid_field_drift(process["designed"]))
    best_margin("Simple fit", process["simple"])
    for label in ("hand-made", "designed"):
        noise = fits[label].best["noise"].float()[:, None]
        scores[f"Full, {label} pattern"] = score(in_chunks(plan, n, per_layout(process[label]), wanted, noise))

    known = per_layout(process["designed"])
    mark = execute(in_chunks(lambda p: marks(p, targets.float()), n, known).double()).delivered
    seen = torch.stack([r.develop(m, torch.Generator(device).manual_seed(seed + 100 + i)) for i, (r, m) in enumerate(zip(later, mark))])
    shift = read_shift(seen, mark.float(), known, noise)
    doses = in_chunks(plan, n, add_shift(known, shift), wanted, noise)
    zone = torch.nn.functional.max_pool2d((mark > 0).float(), 13, stride=1, padding=6) == 0
    scores["Full + mark"] = score(doses, where=zone)
    scores["Full + mark, mark counted as error"] = score(doses, marked=seen)

    exact = {k: torch.tensor([getattr(r.settings, k) for r in later], device=device, dtype=torch.float64) for k in nominal}
    exact |= {"astigmatism": torch.full_like(exact["gain"], real[0].settings.astigmatism), "creep_x": torch.full_like(exact["gain"], real[0].settings.creep[0]),
              "creep_y": torch.full_like(exact["gain"], real[0].settings.creep[1])}
    scores["Known process"] = score(in_chunks(plan, n, per_layout(exact), wanted, torch.full_like(noise, real[0].settings.noise)))
    return scores, margins


def main():
    import step3_figures

    device = "cuda" if torch.cuda.is_available() else "cpu"
    targets = torch.as_tensor(np.stack([geometry(f, s) for f in ("lines", "dots", "rings") for s in range(1000, 1016)]), device=device)
    designed = torch.from_numpy(np.load(PATTERN))
    calibrators = {"simple": Calibrator(device=device), "hand-made": Calibrator(device=device, extended=True), "designed": Calibrator(designed, device=device, extended=True)}
    processes = unknown_processes(32, seed=100)
    out = ROOT / "results" / "step3"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    runs = [(n, d, 0.0) for n, d in CASES.items()] + [(f"Drift jumps {j} px after calibration", dict(noise=0.05), j) for j in JUMPS]
    for name, deviations, jump in runs:
        start = perf_counter()
        scores, margins = run_case(name, deviations, jump, targets, calibrators, processes)
        if not rows:
            print(f"{'mean IoU':36s}" + "".join(f"{k[:20]:>22s}" for k in scores))
        rows += [{"case": name, "jump": jump, "method": k, "mean": s.mean().item(), "5th percentile": torch.quantile(s.flatten(), 0.05).item(), "worst process": s.mean(1).min().item()} for k, s in (scores | margins).items()]
        print(f"{name:36s}" + "".join(f"{s.mean().item():22.3f}" for s in scores.values()) + f"   {perf_counter() - start:.0f} s", flush=True)
    with (out / "calibration.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    step3_figures.main()


if __name__ == "__main__":
    main()
