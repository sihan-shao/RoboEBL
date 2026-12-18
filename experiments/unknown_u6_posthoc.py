"""U6, post hoc: the sessions of the registered run in which a workflow delivered nothing.

    uv run python experiments/unknown_u6_posthoc.py     # the same GPU model as the run: the simulated noise depends on the device

Written after the run and not part of its plan. In the run the calibration's Newton steps had no bound on the
astigmatism; since then Calibrator refuses steps outside the physical range. So that this script shows the
same at any commit, it carries the iteration as it was in the run (`newton`, with the posterior as it was,
`posterior`). For every lost session it prints where each calibration ends:

    from the grid's start, as in the run (30 steps, and the same stopped when converged)
    from the grid's start, with steps into an astigmatism beyond 1 refused
    from each network's proposal

It gives the first phase's drift error without those sessions, which the run's log shows as NaN. And it asks
what the first phase's workflow would have printed in such a session: with its unconverged fit passed on in a
form the planning model can use (the calibration's own model takes the two blur widths squared, so a negative
width has an equivalent inside (-1, 1)), and with the bounded fit. For that the first phase's workflow is run
again on that session alone: its mark, its reading, the full method, the print. The IoU is scored away from
its own mark only (the run's mask also leaves out the other workflows' marks), so it is a description to set
beside the run's scores of that session.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import alignment
import calibration_network
import fast_solver as fast
import workflow
from calibration import NAMES, Calibrator
from digital_twin import execute
from pattern_design import SLOW_PATTERN
from problems import SLOW
from sessions import DRIFTS, Sessions
from unknown_u6_test import FRESH, FULL, GRID, NEW, OLD, OUT, PLAIN, PRIMARY, PROPOSERS, REHEARSAL, SEEDED, per_session

AT = NAMES.index("astigmatism")


def posterior(cal, x, printed):
    """Calibrator.negative_log_posterior as it was in the run: a number also outside the physical range."""
    z, printed = cal._score(x), printed.to(x.dtype)
    if cal.misread:
        shown = cal.misread + (1 - 2 * cal.misread) * torch.special.ndtr(z)
        likelihood = (printed * shown.log() + (1 - printed) * (1 - shown).log()).sum((-2, -1))
    else:
        likelihood = (printed * torch.special.log_ndtr(z) + (1 - printed) * torch.special.log_ndtr(-z)).sum((-2, -1))
    return -likelihood + 0.5 * (((x - cal.centre) / cal.spread) ** 2).sum(-1)


def still_to_gain(cal, x, printed):
    """What a full Newton step from `x` would gain on a parabola: near zero at a converged fit."""
    gradient, curvature = cal._newton_terms(x, printed)
    return 0.5 * (gradient * torch.linalg.solve(curvature, gradient)).sum(-1).item()


def newton(cal, printed, limit=None, tolerance=None, steps=30):
    """The run's damped Newton iteration from the grid's start, for one print. `tolerance` stops it when
    converged, as Calibrator.refine does. `limit` is the one change: a step that would put the astigmatism at
    or beyond it is refused. Returns where it ends and the steps taken."""
    x = cal.start(printed)
    value = posterior(cal, x, printed)
    damping = torch.full_like(value, 1e-2)
    for taken in range(steps + 1):
        if taken == steps or (tolerance is not None and still_to_gain(cal, x, printed) < tolerance):
            break
        gradient, curvature = cal._newton_terms(x, printed)
        proposal = x - torch.linalg.solve(curvature + torch.diag_embed(damping[:, None] * curvature.diagonal(dim1=1, dim2=2)), gradient)
        new = posterior(cal, proposal, printed)
        better = (new < value) if limit is None else (new < value) & (proposal[:, AT].abs() < limit)
        x, value = torch.where(better[:, None], proposal, x), torch.where(better, new, value)
        damping = torch.where(better, damping / 5, damping * 5).clamp(1e-8, 1e8)
    return x, taken


@torch.no_grad()
def main():
    stage, data, device = OUT / ("run_rerun" if (OUT / "run_rerun").exists() else "run"), FRESH, "cuda"
    if os.environ.get("U6_POSTHOC_TRY"):  # to try the script: a folder of rehearsal scores, development sessions, any device
        stage, data, device = Path(os.environ["U6_POSTHOC_TRY"]), REHEARSAL, "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(stage / f"sessions {PRIMARY}.npz")
    lost = sorted({int(i) for name in z.files if name.endswith(" | time_us") for i in np.flatnonzero((z[name] == 0).all(1))})
    hardware = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    print(f"{stage.name} on {hardware}: sessions in which a workflow delivered nothing: {lost}")
    cal = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), device=device, extended=True)
    sessions = {kind: Sessions(**data["sessions"], drift=kind, device=device, shuffle=True) for kind in DRIFTS}
    first = sessions[PRIMARY]
    prints, per = first.calibration_prints(cal.dose), first.targets.shape[1]
    record = dict(stage=stage.name, hardware=hardware, sessions=lost, fits={}, first_phase_drift_error_without_them={}, first_phase_on_the_lost_sessions={})
    show = lambda x: "  ".join(f"{n} {v:+.3f}" for n, v in zip(NAMES, x.flatten().tolist()))
    physical = lambda x: [float(np.exp(v)) if n in ("gain", "core", "fraction", "noise") else float(v) for n, v in zip(NAMES, x.flatten().tolist())]
    ends = {}
    for i in lost:
        one, t = prints[i : i + 1], first.truths[i]
        print(f"session {i}: truth gain {t.gain:.3f} core {t.core:.3f} backscatter {t.fraction:.3f} drift ({t.dx:.2f}, {t.dy:.2f}) noise {t.noise:.3f} astigmatism {t.astigmatism:+.3f} "
              f"creep ({t.creep[0]:+.2f}, {t.creep[1]:+.2f}); outside the model: halo {t.halo:.1f}, blur shape {t.shape:.2f}, tail {t.tail:.3f}, noise length {t.noise_length}")
        record.setdefault("truths", {})[i] = dict(gain=t.gain, core=t.core, fraction=t.fraction, dx=t.dx, dy=t.dy, noise=t.noise, astigmatism=t.astigmatism, creep=list(map(float, t.creep)), halo=t.halo,
                                                 shape=t.shape, tail=t.tail, noise_length=float(t.noise_length))
        ends[i] = dict(run=newton(cal, one), bounded=newton(cal, one, limit=1.0))
        rows = {"the grid's start": (cal.start(one), 0, None), "from the grid, 30 steps (first phase, as in the run)": (*ends[i]["run"], None),
                "from the grid, stopped when converged (as in the run)": (*newton(cal, one, tolerance=1e-2), None),
                "from the grid, astigmatism kept inside (-1, 1)": (*ends[i]["bounded"], None)}
        for seed, path in enumerate(PROPOSERS):
            net = calibration_network.load(ROOT / path, device)
            got = workflow.calibrate(cal, one, proposer=net)
            rows[f"network seed {seed}: its proposal"] = (net(one).double(), 0, None)
            rows[f"network seed {seed}: the fit from it"] = (got.mean, int(got.steps), bool(got.trusted))
        record["fits"][i] = {}
        for name, (x, steps, trusted) in rows.items():
            value, left = posterior(cal, x.double(), one).item(), still_to_gain(cal, x.double(), one)
            record["fits"][i][name] = dict(negative_log_posterior=value, steps=steps, trusted=trusted, a_full_step_would_still_gain=left, **dict(zip(NAMES, physical(x))))
            print(f"   {name:54s} negative log posterior {value:9.2f}  steps {steps:2d}  a step would still gain {left:9.2e}  {show(x)}" + ("" if trusted is None else f"  grid agreed: {trusted}"))

    # the first phase's marks and their reading, as in the run, with the lost sessions left out of the mean
    fit = cal.fit(prints)
    old = ({k: v.float()[:, None] for k, v in cal.process(fit.mean).items()}, fit.best["noise"].float()[:, None])
    rest = torch.as_tensor(np.isin(np.arange(first.n), lost, invert=True))
    grid_point = torch.arange(first.targets.shape[-1], device=device)
    spot = alignment.mark_positions(first.targets)
    old_around = ((grid_point - spot[..., 0, None]).abs() <= workflow.HALF)[..., :, None] & ((grid_point - spot[..., 1, None]).abs() <= workflow.HALF)[..., None, :]
    old_dose = execute(per_session(lambda p, t: alignment.marks(p, t, instrument=SLOW), first.n, old[0], first.targets).double(), SLOW).delivered
    for kind, s in sessions.items():
        seen = s.develop(old_dose, 2)
        shift = per_session(lambda p, pr, d, e: alignment.read_shift(pr, d, p, e), s.n, old[0], seen, old_dose.float(), old[1])
        error = (shift.double().cpu() - s.path).norm(dim=-1)
        record["first_phase_drift_error_without_them"][kind] = error[rest].mean().item()
        print(f"{kind}: the first phase's drift error without these sessions {error[rest].mean().item():.3f} px")

    def first_phase(i, x):
        """The first phase's workflow on session i alone, calibrated as `x`: IoU of the session's layouts and the drift error."""
        process = {k: v.float()[:, None] for k, v in cal.process(x).items()}
        across, down = ((process["core"] * (1 + sign * process["astigmatism"])).abs() for sign in (1, -1))
        process["core"], process["astigmatism"] = (across + down) / 2, (across - down) / (across + down)  # the same model, with widths the planning model accepts
        noise = x[:, NAMES.index("noise")].exp().float()[:, None]
        dose = torch.zeros_like(old_dose)
        dose[i] = execute(alignment.marks(process, first.targets[i : i + 1], instrument=SLOW).double(), SLOW).delivered[0]
        seen = first.develop(dose, 2)[i : i + 1]  # the session's own random numbers, as in the run
        shift = alignment.read_shift(seen, dose[i : i + 1].float(), process, noise)
        moved = alignment.add_shift(process, shift)
        everyone = {k: v.expand(first.n, per).clone() for k, v in old[0].items()}  # only row i is planned
        for k in everyone:
            everyone[k][i] = moved[k][0]
        every_noise = old[1].clone()
        every_noise[i] = noise[0]
        problem = first.problem(everyone, every_noise).subset(list(range(i * per, (i + 1) * per)))
        plan = torch.zeros(old_dose.shape, dtype=torch.float32, device=device)
        plan[i] = fast.plan(problem.model(), problem.target, problem.noise)
        return dict(core=process["core"].item(), astigmatism=process["astigmatism"].item(), finite=bool(torch.isfinite(plan[i]).all()),
                    iou=first.score(plan, where=~old_around)[0][i].mean().item(), drift_error=(shift[0].double().cpu() - first.path[i]).norm(dim=-1).mean().item())

    for i in lost:
        in_run = {label: float(z[f"{a} | seed 0 | iou" if a in SEEDED else f"{a} | iou"][i].mean())
                  for label, a in (("first phase", OLD), ("without networks", PLAIN), ("new but grid calibration", GRID), ("new", NEW), ("new but full method", FULL))}
        got = dict(with_the_unconverged_fit_in_its_equivalent_form=first_phase(i, ends[i]["run"][0]), with_the_bounded_fit=first_phase(i, ends[i]["bounded"][0]), in_the_run=in_run,
                   new_in_the_run=float(np.mean([z[f"{NEW} | seed {seed} | iou"][i].mean() for seed in range(len(PROPOSERS))])))
        record["first_phase_on_the_lost_sessions"][i] = got
        for name in ("with_the_unconverged_fit_in_its_equivalent_form", "with_the_bounded_fit"):
            v = got[name]
            print(f"session {i}, the first phase's workflow {name.replace('_', ' ')} (core {v['core']:.3f}, astigmatism {v['astigmatism']:+.3f}): IoU {v['iou']:.3f}, drift error {v['drift_error']:.3f} px, plan finite {v['finite']}")
        print(f"session {i} in the run: " + ", ".join(f"{k} {v:.3f}" for k, v in in_run.items()))
    (stage / "posthoc.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
