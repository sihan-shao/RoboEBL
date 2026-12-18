"""U1: the fast route under unknown processes, once the solver and the network's inputs follow the creeping drift.

    uv run python experiments/unknown_u1_route.py score    # tuning processes: every method, without and with knowing the late jump
    uv run python experiments/unknown_u1_route.py time     # one CPU thread, one layout: what the creep costs
    uv run python experiments/unknown_u1_route.py report   # table and figure

Development data only: the 64 tuning processes of the first phase's table C (process seed 77), each calibrated
from one print. Nothing here is a registered test.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import adaptive
import fast_solver as fast
import pipeline
import stats
from calibration import Calibrator
from pattern_design import SLOW_PATTERN
from point_network import load
from problems import SLOW, Problem
from process_model import ProcessModel, mid_field_drift
from route import run_network, run_physics
from sessions import Sessions

TUNING = dict(processes=64, process_seed=77, layout_seeds=[5000, 5256])
OUT, FIGS = ROOT / "results" / "unknown" / "u1", ROOT / "results" / "figs" / "unknown_u1"
PLAN = json.loads((ROOT / "results" / "next" / "m7" / "gate_plan.json").read_text())
BASIC = ("gain", "core", "halo", "fraction", "dx", "dy")
INPUTS = {"steady drift, no astigmatism (as in the M6 test)": "steady", "creep": "creep", "creep and astigmatism": "full"}
FULL, COMPILED, P500, EQUAL, ADAPTIVE = "full method (reference code)", "full method", "physics 500", "physics at the route's time", "adaptive route"
CHUNK = 160  # layouts per batch: a creeping process needs 2 MB of kernels per layout


def calibrate(sessions, device):
    """What one calibration print says about each session: the process (values of shape (sessions, 1)) and the noise."""
    calibrator = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), device=device, extended=True)
    fit = calibrator.fit(sessions.calibration_prints(calibrator.dose))
    return {k: v.float()[:, None] for k, v in calibrator.process(fit.mean).items()}, fit.best["noise"].float()[:, None]


def network_inputs(c, kind):
    """What the network is shown: the process it is told, and the model for its residual input."""
    if kind == "steady":
        told = {k: c.process[k] for k in BASIC} | mid_field_drift(c.process)
        return told, ProcessModel(**told)
    return ({k: v for k, v in c.process.items() if k != "astigmatism"} if kind == "creep" else c.process), c.model()


@torch.no_grad()
def methods(problem, nets):
    """{method: dose for every layout}. The route once per training seed and kind of input."""
    each = lambda f: torch.cat([f(c) for c in problem.chunks(CHUNK)])
    doses = {COMPILED: each(lambda c: fast.plan(c.model(), c.target, c.noise)), P500: each(lambda c: run_physics(c, PLAN["physics_500"])),
             EQUAL: each(lambda c: run_physics(c, PLAN["equal_time_m6"]))}
    rule = adaptive.Rule.from_dict(PLAN["rule"]["rule"])
    for seed, net in enumerate(nets):
        for label, kind in INPUTS.items():
            def route(c, kind=kind, net=net):
                told, model = network_inputs(c, kind)
                return run_network(c, PLAN["route"], net(c.target, told, c.noise, model))
            doses[f"route, inputs: {label}, seed {seed}"] = each(route)
        doses[f"{ADAPTIVE}, seed {seed}"] = each(lambda c: adaptive.plan(c, net(c.target, c.process, c.noise, c.model()), PLAN["route"], rule)[0])
    return doses


def score(device):
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = Sessions(**TUNING, device=device)
    known, noise = calibrate(sessions, device)
    torch.save({"known": {k: v.cpu() for k, v in known.items()}, "noise": noise.cpu()}, OUT / "calibrated.pt")
    nets = [load(ROOT / path, device) for path in PLAN["networks"]]
    shape, saved = sessions.targets.shape[:2], {}
    jump = sessions.path.to(device).float()
    drifts = {"no mark": known, "told the late jump": known | {"dx": known["dx"] + jump[..., 0], "dy": known["dy"] + jump[..., 1]}}
    for condition, process in drifts.items():
        problem = sessions.problem(process, noise)
        doses = methods(problem, nets)
        if condition == "no mark":  # the reference code, to show that the compiled solver plans the same
            with torch.enable_grad():
                doses[FULL] = torch.cat([pipeline.plan(c.process, c.target, c.noise, SLOW) for c in problem.chunks(CHUNK)])
        for name, dose in doses.items():
            iou, run = sessions.score(dose.unflatten(0, shape))
            saved[f"{condition}|{name}|iou"], saved[f"{condition}|{name}|time_us"] = iou.cpu().numpy(), run.time_us.cpu().numpy()
            print(f"{condition:20s} {name:70s} IoU {iou.mean().item():.4f}  writing {run.time_us.mean().item():.0f} us", flush=True)
    np.savez_compressed(OUT / "scores.npz", **saved)


def time_it():
    """One CPU thread, one layout at a time: the route and its comparisons with the creeping process, and the
    route with the steady stand-in the M6 test used (what the route cost before)."""
    from timing import measured
    torch.set_num_threads(1)
    saved = torch.load(OUT / "calibrated.pt")
    sessions = Sessions(**TUNING, device="cpu")
    problem = sessions.problem(saved["known"], saved["noise"])
    layouts = [problem.subset([i]) for i in range(0, len(problem), len(problem) // 16)][:16]  # 16 sessions, one layout each
    net = load(ROOT / PLAN["networks"][0], "cpu")
    steady = lambda c: Problem(c.target, {k: c.process[k] for k in BASIC} | mid_field_drift(c.process), c.noise, c.names)

    @torch.no_grad()
    def route(c):
        return run_network(c, PLAN["route"], net(c.target, c.process, c.noise, c.model()))

    calls = {"route, creeping process": lambda c: (lambda: route(c)),
             "route, steady stand-in": lambda c: (lambda s=steady(c): route(s)),
             f"{EQUAL}, creeping process": lambda c: (lambda: run_physics(c, PLAN["equal_time_m6"])),
             f"{P500}, creeping process": lambda c: (lambda: run_physics(c, PLAN["physics_500"])),
             f"{COMPILED}, creeping process": lambda c: (lambda: run_physics(c, PLAN["default"])),
             f"{COMPILED}, steady stand-in": lambda c: (lambda s=steady(c): run_physics(s, PLAN["default"]))}
    with torch.no_grad():
        times = measured(calls, layouts, "cpu")
    np.savez_compressed(OUT / "timing_cpu.npz", **times)
    for name, t in times.items():
        print(f"{name:44s} {t.mean():8.2f} ms per layout", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(OUT / "scores.npz")
    get = lambda condition, name: z[f"{condition}|{name}|iou"]
    n, per = get("no mark", COMPILED).shape
    clusters = np.repeat(np.arange(n), per)
    diff = lambda condition, a, b: stats.paired(get(condition, a).ravel(), get(condition, b).ravel(), clusters)
    seeds = range(len(PLAN["networks"]))
    lines = ["# U1: the fast route under unknown processes, with a solver and inputs that follow the creep", "",
             "Development data: 64 tuning processes x 20 layouts, each process calibrated from one print; noisy prints; 95% intervals resample processes.", ""]
    rows = {}
    for condition in ("no mark", "told the late jump"):
        lines += [f"## {condition.capitalize()}", "", "| Method | IoU | minus the full method | minus physics at the route's time |", "|---|---|---|---|"]
        lines.append(f"| {COMPILED} (3,200 steps) | {get(condition, COMPILED).mean():.4f} | | |")
        for name in (P500, EQUAL):
            lines.append(f"| {name} | {get(condition, name).mean():.4f} | {stats.cell(diff(condition, name, COMPILED))} | |")
            rows[condition, name] = [diff(condition, name, COMPILED)]
        for label in (*(f"route, inputs: {k}" for k in INPUTS), ADAPTIVE):
            full = [diff(condition, f"{label}, seed {s}", COMPILED) for s in seeds]
            equal = [diff(condition, f"{label}, seed {s}", EQUAL) for s in seeds]
            mean = np.mean([get(condition, f"{label}, seed {s}").mean() for s in seeds])
            lines.append(f"| {label} | {mean:.4f} | {stats.cell(stats.over_seeds(full))} | {stats.cell(stats.over_seeds(equal))} |")
            rows[condition, label] = full
        lines.append("")
    same = np.abs(get("no mark", FULL) - get("no mark", COMPILED))
    lines += [f"The compiled solver against the reference code on the same problems: IoU {get('no mark', FULL).mean():.4f} against {get('no mark', COMPILED).mean():.4f}; "
              f"the paired difference is {stats.cell(diff('no mark', COMPILED, FULL))}, and {(same < 0.02).mean():.1%} of layouts differ by less than 0.02.", ""]
    if (OUT / "timing_cpu.npz").exists():
        t = np.load(OUT / "timing_cpu.npz")
        lines += ["## Planning time, one CPU thread, one layout", "", "| Method | ms per layout |", "|---|---|"] + [f"| {k} | {t[k].mean():.1f} |" for k in t.files] + [""]
        full, route = t[f"{COMPILED}, creeping process"], t["route, creeping process"]
        lines += [f"Route against the full method under a creeping process: {stats.ratio_interval(route, full)[0]:.1f} times faster "
                  f"[{stats.ratio_interval(route, full)[1]:.1f}, {stats.ratio_interval(route, full)[2]:.1f}].", ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    FIGS.mkdir(parents=True, exist_ok=True)
    ink, colours = "#222222", ["#8a8a8a", "#8a8a8a", "#d9822b", "#2b6cb0", "#1f9d8a", "#7b4fa3"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained", sharey=True)
    for ax, condition in zip(axes, ("no mark", "told the late jump")):
        names = [k[1] for k in rows if k[0] == condition]
        for j, name in enumerate(names):
            for s, (m, lo, hi) in enumerate(rows[condition, name]):
                x = j + (s - (len(rows[condition, name]) - 1) / 2) * 0.16
                ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colours[j], ms=4, capsize=2)
        ax.axhline(0, color=ink, lw=0.8)
        ax.axhline(-0.005, color=ink, lw=0.6, ls=":")
        short = {P500: "physics,\n500 steps", EQUAL: "physics at\nthe route's\ntime", ADAPTIVE: "adaptive\nroute", "route, inputs: creep": "route, inputs:\ncreep",
                 "route, inputs: creep and astigmatism": "route, inputs:\ncreep and\nastigmatism"}
        ax.set_xticks(range(len(names)), [short.get(n, "route, inputs:\nsteady drift\n(M6 test)") for n in names], fontsize=8)
        ax.set_title(f"{condition}: full method at IoU {get(condition, COMPILED).mean():.3f}", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("IoU minus the full method (noisy prints)")
    fig.suptitle("Unknown processes (64 tuning sessions): planners against the full method; 95% intervals, one point per training seed; dotted: the -0.005 bar", fontsize=10)
    fig.savefig(FIGS / "1_route_under_creep.png", dpi=110, facecolor="white")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "score":
        score("cuda" if torch.cuda.is_available() else "cpu")
    elif stage == "time":
        time_it()
    elif stage == "report":
        report()
    else:
        sys.exit(__doc__)
