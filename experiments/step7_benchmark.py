"""Step 7: the final benchmark, run once with frozen settings.

    uv run python experiments/step7_benchmark.py tune       # margins of the comparison methods in table C
    uv run python experiments/step7_benchmark.py freeze     # write configs/roboebl.json
    uv run python experiments/step7_benchmark.py official   # table A: official splits
    uv run python experiments/step7_benchmark.py twin       # table B: official v2.0 instrument
    uv run python experiments/step7_benchmark.py unknown    # table C: unknown processes
    uv run python experiments/step7_report.py               # summary and figures

The three tables answer different questions and are never mixed:

A. The original protocol. Planning may use only the nominal process.
B. Doses after the official recipe, on a fast and a slow instrument.
C. Unknown processes that break our model's assumptions, all effects at once,
   on the slow instrument. Full RoboEBL gets one calibration print first.

Each table has one main method and one main comparison, named in the settings.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

import step1_compare_losses as step1  # first: it makes src importable
import baseline
from alignment import add_shift, marks, mid_field_drift, read_shift
from baseline import BOWTIES, HELD_OUT, NOMINAL, SHIFTED, geometry, metrics
from calibration import Calibrator
from digital_twin import execute, forward_model, twin_process, v2
from forward_model import ForwardModel
from losses import SquaredHinge, pixel_weights
from margin_solver import solve
from network import DosePredictor, random_layouts
from pattern_design import PATTERN, SLOW_PATTERN
from pipeline import plan
from process_model import ProcessModel, parameters
from reality import Reality, truth
from sparse_dose import checkerboard, snap_to_instrument
from step3_calibration import in_chunks, iou, per_layout, with_margin

OUT = step1.ROOT / "results" / "step7"
CONFIG = step1.ROOT / "configs" / "roboebl.json"
FAST, SLOW = v2.Instrument(), v2.Instrument(min=0.1)
FILES = {"official": ("official.csv", "official_shift_calibrated.csv"), "twin": ("twin.csv",), "unknown": ("unknown.csv",)}
# v2.0 layouts with neighbouring seeds look alike, because its first random number is almost linear in the seed.
TWIN_SEEDS = [4000 + 1000003 * k for k in range(64)]
TUNING = dict(processes=64, process_seed=77, layout_seeds=[5000, 5256])
TUNED_MARGINS = [(margin, ratio) for margin in (0.1, 0.2, 0.3, 0.5, 0.8) for ratio in (1, 4, 8)]
CODE = ("src", "experiments/step7_benchmark.py", "experiments/step3_calibration.py", "experiments/step1_compare_losses.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*arguments):
    return subprocess.run(["git", "-C", str(step1.ROOT), *arguments], capture_output=True, text=True, check=True).stdout.strip()


def code_changed_since(commit):
    return bool(git("status", "--porcelain", "--", *CODE) or git("diff", "--name-only", commit, "--", *CODE))


def freeze(margins):
    """Everything that could be tuned, fixed before any final layout is scored."""
    if code_changed_since("HEAD"):
        sys.exit("Commit the code first, so that the settings can name the version they belong to.")
    solver = json.loads((step1.OUT / "settings.json").read_text())["Squared hinge | nominal | 35"]
    settings = dict(
        commit=git("rev-parse", "HEAD"),
        official=dict(comparisons=[["RoboEBL solver", "Physics 35, rescaled"]], metric="IoU", solver=solver),
        twin=dict(comparisons={"Slow instrument": ["RoboEBL", "Checkerboard, fitted to the instrument", "executed_IoU"], "Fast instrument": ["RoboEBL", "Converged dose with dose penalty", "time_us"]}, seeds=TWIN_SEEDS, noise=0.02),
        unknown=dict(comparisons=[["Full RoboEBL", "Drift corrected only"], ["Full RoboEBL + mark", "Drift corrected only + mark"]], metric="IoU",
                     processes=64, process_seed=4000, layout_seeds=[4000, 4256], baseline_margins=margins),
        files={str(p.relative_to(step1.ROOT)): digest(p) for p in (PATTERN, SLOW_PATTERN, step1.ROOT / "checkpoints" / "best_print.pt", step1.ROOT / "checkpoints" / "writable.pt")},
    )
    CONFIG.write_text(json.dumps(settings, indent=2) + "\n")
    CONFIG.with_suffix(".sha256").write_text(digest(CONFIG) + "\n")


def load_settings(stage, config=CONFIG, out=OUT):
    if not config.exists():
        sys.exit("No frozen settings. Run the freeze stage first.")
    if digest(config) != config.with_suffix(".sha256").read_text().strip():
        sys.exit(f"{config} has changed since it was frozen.")
    settings = json.loads(config.read_text())
    for name, value in settings["files"].items():
        if digest(step1.ROOT / name) != value:
            sys.exit(f"{name} has changed since the settings were frozen.")
    if code_changed_since(settings["commit"]):
        sys.exit("The code has changed since the settings were frozen.")
    for name in FILES[stage]:
        if (out / name).exists():
            sys.exit(f"{out / name} already exists: this table has been scored.")
    return settings


def network(name, device):
    net = DosePredictor().to(device)
    net.load_state_dict(torch.load(step1.ROOT / "checkpoints" / f"{name}.pt", weights_only=True, map_location=device)["model"])
    return net.eval()


@torch.no_grad()
def official(settings):
    """Table A. One layout at a time on one CPU thread. Same columns as the official reference."""
    torch.set_num_threads(1)
    planner, shifted = ForwardModel(NOMINAL), ForwardModel(SHIFTED)
    weights, net = baseline.fit_ridge(planner), network("best_print", "cpu")
    known = {k: v[None].float() for k, v in parameters(NOMINAL).items()}
    start = lambda t: net(t.float(), known).double()
    methods = {
        "Uniform": baseline.uniform_dose,
        "Physics 35": lambda t: baseline.physics_inverse(planner, t),
        "ML": lambda t: baseline.ridge_dose(t, planner, weights),
        "ML + refine 5": lambda t: baseline.physics_inverse(planner, t, steps=5, initial=baseline.ridge_dose(t, planner, weights)),
        "Physics 35, rescaled": lambda t: step1.rescaled_physics(planner, t),
        "RoboEBL solver": lambda t: step1.dose_for(planner, t, **settings["official"]["solver"]),
        "RoboEBL network": start,
        "RoboEBL network + refine 5": lambda t: solve(planner, t, SquaredHinge(0.05), 5, initial=start(t), step_factor=4.0),
    }
    for call in methods.values():
        call(step1.load([("lines", 0)], "cpu"))
    plans = {}
    for case in HELD_OUT + BOWTIES:
        target = step1.load([case], "cpu")
        for name, call in methods.items():
            began = perf_counter()
            plans[case, name] = call(target), 1e3 * (perf_counter() - began)
    rows = []
    for split, cases, evaluator in (("Held-out layouts", HELD_OUT, planner), ("Unseen bowties", BOWTIES, planner), ("Process shift", HELD_OUT, shifted)):
        for family, seed in cases:
            mask = geometry(family, seed)
            for name in methods:
                dose, ms = plans[(family, seed), name]
                rows.append(dict(split=split, family=family, seed=seed, method=name, ms=ms, mean_dose=dose.mean().item(), **metrics((evaluator(dose)[0] >= 1).numpy(), mask, NOMINAL.pitch)))

    # Not part of the official protocol: the official shift, after one calibration print of it.
    calibrator = Calibrator(torch.from_numpy(np.load(PATTERN)), extended=True)
    with torch.enable_grad():
        fit = calibrator.fit((shifted(calibrator.dose) >= 1)[None])
        targets = step1.load(HELD_OUT, "cpu")
        doses = plan(calibrator.process(fit.mean), targets, noise=fit.best["noise"])
    step1.write(rows, OUT / "official.csv")
    step1.write([dict(family=f, seed=s, method="RoboEBL after one calibration print", mean_dose=d.mean().item(), **metrics((shifted(d) >= 1).numpy(), geometry(f, s), NOMINAL.pitch))
                 for (f, s), d in zip(HELD_OUT, doses)], OUT / "official_shift_calibrated.csv")


def twin(settings, device):
    """Table B. Official v2.0 process, layouts and recipe."""
    cases = [(f, s) for f in ("lines", "dots", "rings", "bowtie") for s in settings["twin"]["seeds"]]
    targets = torch.as_tensor(np.stack([v2.layout(*c) for c in cases]), device=device)
    exact, fast, wanted = forward_model().to(device), forward_model(dtype=torch.float32).to(device), targets.float()
    process = {k: v.expand(len(cases)) for k, v in parameters(twin_process(), device, torch.float32).items()}
    weights, loss = baseline.fit_ridge(fast), SquaredHinge(0.05)
    ridge = baseline.ridge_dose(wanted, fast, weights)
    common = {
        "Uniform": baseline.uniform_dose(wanted), "Physics 35": baseline.physics_inverse(fast, wanted), "ML": ridge,
        "ML + refine 5": baseline.physics_inverse(fast, wanted, steps=5, initial=ridge), "Physics 35, rescaled": step1.rescaled_physics(fast, wanted),
        "Converged dose": solve(fast, wanted, loss, 2400), "Converged dose with dose penalty": solve(fast, wanted, loss, 2400, dose_weight=3e-4),
    }
    with torch.no_grad():
        start = network("writable", device)(wanted, process)
    rows = []
    for label, instrument in (("Fast instrument", FAST), ("Slow instrument", SLOW)):
        own = {"Checkerboard, fitted to the instrument": checkerboard(fast, wanted, loss, instrument, steps=2400, penalty=3e-4),
               "RoboEBL": plan(process, wanted, noise=settings["twin"]["noise"], instrument=instrument),
               "RoboEBL network + 35 steps": snap_to_instrument(ProcessModel(**process), wanted, loss, start, instrument, steps=35)}
        for name, dose in (common | own).items():
            run = execute(dose.double(), instrument)
            planned, delivered = iou(exact(dose.double()) >= 1, targets), iou(exact(run.delivered) >= 1, targets)
            rmse = (dose.double() - run.delivered).square().mean((1, 2)).sqrt()
            rows += [dict(instrument=label, family=f, seed=s, method=name, planned_IoU=planned[i].item(), executed_IoU=delivered[i].item(), time_us=run.time_us[i].item(), points=run.points[i].item(),
                          skipped=run.skipped[i].item(), clipped=run.clipped[i].item(), dose_rmse=rmse[i].item(), mean_dose=run.delivered[i].mean().item()) for i, (f, s) in enumerate(cases)]
    step1.write(rows, OUT / "twin.csv")


def unknown_realities(n, seed):
    """Processes with every effect at once, each at a random strength. Returns the process before and after the jump."""
    u = np.random.default_rng(seed).random((n, 16))
    at = lambda i, low, high: low + (high - low) * u[:, i]
    columns = dict(gain=at(0, 0.85, 1.15), core=at(1, 0.85, 1.4), halo=at(2, 10, 17), fraction=at(3, 0.13, 0.25), dx=at(4, 0, 4), dy=at(5, -3, 1), noise=at(6, 0.02, 0.10),
                   noise_length=np.where(u[:, 7] < 0.5, 0.0, 3.0), shape=at(8, 1.4, 3.0), tail=at(9, 0, 0.10), astigmatism=at(10, -0.15, 0.15))
    size, angle = at(11, 0, 1.0), at(12, 0, 2 * np.pi)
    before, after = [], []
    for i in range(n):
        process = truth(NOMINAL, creep=(at(13, -1.5, 1.5)[i], at(14, -1.5, 1.5)[i]))
        process = replace(process, **{k: float(v[i]) for k, v in columns.items()})
        before.append(Reality(process))
        after.append(Reality(replace(process, dx=process.dx + size[i] * np.cos(angle[i]), dy=process.dy + size[i] * np.sin(angle[i]))))
    return before, after


def unknown_layouts(settings, device):
    """Every process gets its own layouts: four seeds of each official family, and four crosses. (processes, 20, 80, 80)"""
    (first, last), n = settings["layout_seeds"], settings["processes"]
    per = (last - first) // n
    crosses = random_layouts(n * per, torch.Generator(device).manual_seed(settings["process_seed"]), families=("crosses",), rotate=False)
    targets, names = [], []
    for i in range(n):
        seeds = range(first + i * per, first + (i + 1) * per)
        own = [(f, s) for f in ("lines", "dots", "rings", "bowtie") for s in seeds]
        targets.append(torch.cat([torch.as_tensor(np.stack([geometry(*c) for c in own]), device=device, dtype=torch.float32), crosses[i * per : (i + 1) * per]]))
        names.append(own + [("crosses", s) for s in seeds])
    return torch.stack(targets), names


def margin_plan(process, targets, setting, instrument):
    """A dose with a fixed margin, fitted to the instrument in the same way as ours."""
    margin, ratio = setting
    weights = None if ratio == 1 else pixel_weights(targets, ratio)
    return snap_to_instrument(ProcessModel(**process), targets, SquaredHinge(margin), with_margin(process, targets, margin, ratio), instrument, weights=weights)


class Trial:
    """Unknown processes, their layouts, and what one calibration print says about each."""

    def __init__(self, settings, device):
        self.n, self.seed, self.device = settings["processes"], settings["process_seed"], device
        self.before, self.after = unknown_realities(self.n, self.seed)
        self.targets, self.names = unknown_layouts(settings, device)
        calibrator = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), device=device, extended=True)
        fit = calibrator.fit(torch.stack([r.develop(calibrator.dose, self.random(1, i)) for i, r in enumerate(self.before)]))
        self.known, self.noise = per_layout(calibrator.process(fit.mean)), fit.best["noise"].float()[:, None]
        self.nominal = per_layout({k: v.expand(self.n) for k, v in parameters(NOMINAL, device).items()})
        self.drift = self.nominal | mid_field_drift(self.known)

    def random(self, purpose, i):
        return torch.Generator(self.device).manual_seed(self.seed + 1000 * purpose + i)

    def chunks(self, f, *arguments):
        return in_chunks(f, self.n, *arguments)

    def read_marks(self, process, noise):
        """Write and read one mark per layout. Returns the corrected process, the print, and the area away from the mark."""
        mark = execute(self.chunks(lambda p, t: marks(p, t, instrument=SLOW), process, self.targets).double(), SLOW).delivered
        seen = torch.stack([r.develop(m, self.random(2, i)) for i, (r, m) in enumerate(zip(self.after, mark))])
        away = torch.nn.functional.max_pool2d((mark > 0).float(), 13, stride=1, padding=6) == 0
        return add_shift(process, read_shift(seen, mark.float(), process, noise)), seen, away

    def score(self, doses, where=None, marked=None):
        """IoU and writing time after the slow instrument and the unknown process. Every method meets the same noise."""
        run = execute(doses.double(), SLOW)  # 64-bit, because the random numbers depend on the precision
        printed = torch.stack([r.develop(d, self.random(3, i)) for i, (r, d) in enumerate(zip(self.after, run.delivered))])
        counted = printed if marked is None else printed | marked
        return iou(counted, self.targets, where), run, printed


def tune(device):
    """Margins for the comparison methods, chosen on table C's own procedure with other processes and layouts."""
    trial, rows = Trial(TUNING, device), []
    for method, process in (("No calibration", trial.nominal), ("Drift corrected only", trial.drift)):
        for setting in TUNED_MARGINS:
            score, _, _ = trial.score(trial.chunks(lambda p, t: margin_plan(p, t, setting, SLOW), process, trial.targets))
            rows.append(dict(method=method, margin=setting[0], ratio=setting[1], IoU=score.mean().item()))
            print(f"{method:24s} margin {setting[0]}, weight {setting[1]}: {rows[-1]['IoU']:.3f}", flush=True)
    full, _, _ = trial.score(trial.chunks(lambda p, t, e: plan(p, t, e, SLOW), trial.known, trial.targets, trial.noise))
    rows.append(dict(method="Full RoboEBL", margin="", ratio="", IoU=full.mean().item()))
    print(f"Full RoboEBL, nothing to tune: {rows[-1]['IoU']:.3f}")
    step1.write(rows, OUT / "tuning.csv")


def best_margins():
    with (OUT / "tuning.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["margin"]]
    best = {m: max((r for r in rows if r["method"] == m), key=lambda r: float(r["IoU"])) for m in dict.fromkeys(r["method"] for r in rows)}
    return {m: [float(r["margin"]), int(r["ratio"])] for m, r in best.items()}


def unknown(settings, device):
    """Table C. Calibrate, plan, write on the slow instrument, print with the unknown process."""
    margins = settings["unknown"]["baseline_margins"]
    trial = Trial(settings["unknown"], device)
    targets, known, noise, chunks = trial.targets, trial.known, trial.noise, trial.chunks
    simple = lambda process, method: chunks(lambda p, t: margin_plan(p, t, margins[method], SLOW), process, targets)
    full = lambda process: chunks(lambda p, t, e: plan(p, t, e, SLOW), process, targets, noise)

    flat = targets.flatten(0, 1)
    with torch.no_grad():
        start = network("writable", device)(flat, {k: v.expand(targets.shape[:2]).flatten() for k, v in known.items()}).unflatten(0, targets.shape[:2])
        physics = baseline.physics_inverse(ForwardModel(NOMINAL, dtype=torch.float32).to(device), flat).unflatten(0, targets.shape[:2])
    aligned, seen, away = trial.read_marks(known, noise)
    aligned_drift, _, drift_away = trial.read_marks(trial.drift, 0.05)  # this method does not know the noise
    best = full(aligned)
    plans = {
        "Physics 35": (physics, {}),
        "No calibration": (simple(trial.nominal, "No calibration"), {}),
        "Drift corrected only": (simple(trial.drift, "Drift corrected only"), {}),
        "Calibrated, dose rounded by the instrument": (chunks(lambda p, t: with_margin(p, t, 0.05, 1, 1000), known, targets), {}),
        "Calibrated, network + 35 steps": (chunks(lambda p, t, d: snap_to_instrument(ProcessModel(**p), t, SquaredHinge(0.1), d, SLOW, steps=35), known, targets, start), {}),
        "Full RoboEBL": (full(known), {}),
        "Drift corrected only + mark": (simple(aligned_drift, "Drift corrected only"), dict(where=drift_away)),
        "Full RoboEBL + mark": (best, dict(where=away)),
        "Full RoboEBL + mark, mark counted as error": (best, dict(marked=seen)),
    }
    rows = []
    for name, (doses, options) in plans.items():
        got, run, printed = trial.score(doses, **options)
        for i, (r, b) in enumerate(zip(trial.after, trial.before)):
            jump = float(np.hypot(r.settings.dx - b.settings.dx, r.settings.dy - b.settings.dy))
            rows += [dict(method=name, process=i, family=f, seed=seed, IoU=got[i, k].item(), time_us=run.time_us[i, k].item(), noise=r.settings.noise, jump=jump) for k, (f, seed) in enumerate(trial.names[i])]
        if name == "Full RoboEBL":
            np.savez_compressed(OUT / "unknown_maps.npz", targets=targets.cpu().numpy().astype(bool), dose=run.delivered.float().cpu().numpy(), printed=printed.cpu().numpy())
        print(f"{name:46s} mean IoU {got.mean().item():.3f}", flush=True)
    step1.write(rows, OUT / "unknown.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("tune", "freeze", *FILES))
    stage = parser.parse_args().stage
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    if stage in ("tune", "freeze"):
        if any((OUT / name).exists() for names in FILES.values() for name in names):
            sys.exit("Final tables exist already, so the settings may not change.")
        if stage == "tune":
            return tune(device)
        freeze(best_margins())
        return print(CONFIG.read_text())
    settings = load_settings(stage)
    official(settings) if stage == "official" else {"twin": twin, "unknown": unknown}[stage](settings, device)
    print(f"{stage} finished, results in {OUT}")


if __name__ == "__main__":
    main()
