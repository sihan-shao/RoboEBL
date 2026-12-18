"""U3: calibration as "a network proposes, Newton refines".

    uv run python experiments/unknown_u3_calibration.py reference   # prints of the development sessions and the fit in use today
    uv run python experiments/unknown_u3_calibration.py compare     # steps and likelihood: today's fit, the fit stopped when converged, the network's start
    uv run python experiments/unknown_u3_calibration.py time        # one CPU thread, one print
    uv run python experiments/unknown_u3_calibration.py report

Whether the plans' IoU depends on which fit was used is part of the registered test (unknown_u6_test.py, T4).

Development data only: the 64 tuning sessions (process seed 77) and 192 further sessions drawn for this step
(process seed 177). The network never saw either: it is trained on prints simulated in src/calibration_network.py.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import calibration_network
from calibration import Calibrator
from pattern_design import SLOW_PATTERN
from sessions import Sessions
from unknown_u1_route import TUNING

DEV = dict(processes=192, process_seed=177, layout_seeds=[15000, 15768])
SETS = {"tuning": TUNING, "development": DEV}
OUT, FIGS = ROOT / "results" / "unknown" / "u3", ROOT / "results" / "figs" / "unknown_u3"
NETWORKS = [ROOT / "checkpoints" / "unknown" / f"calibration_s{seed}.pt" for seed in (0, 1, 2)]
TODAY, STOPPED, NETWORK = "today: grid start, 30 steps", "grid start, stopped when converged", "network start, stopped when converged"


def calibrator(device, dtype=torch.float64):
    return Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), device=device, extended=True, dtype=dtype)


def reference(device):
    OUT.mkdir(parents=True, exist_ok=True)
    cal = calibrator(device)
    for name, settings in SETS.items():
        prints = Sessions(**settings, device=device).calibration_prints(cal.dose)
        fit = cal.fit(prints)
        torch.save(dict(prints=prints.cpu(), mean=fit.mean.cpu(), value=cal.negative_log_posterior(fit.mean, prints).cpu()), OUT / f"reference_{name}.pt")
        print(f"{name}: {len(prints)} prints, posterior value {fit.mean.shape}, saved", flush=True)


@torch.no_grad()
def compare(device):
    cal, rows, fine = calibrator(device), [], torch.tensor(calibration_network.FINE, device=device, dtype=torch.float64)
    nets = [calibration_network.load(path, device) for path in NETWORKS if path.exists()]
    for name in SETS:
        ref = torch.load(OUT / f"reference_{name}.pt", map_location=device)
        prints, best = ref["prints"], ref["value"]
        def row(method, fit, steps, extra=None):
            gap = cal.negative_log_posterior(fit.mean, prints) - best
            rows.append(dict(set=name, method=method, steps=float(steps), gap_median=gap.median().item(), gap_max=gap.max().item(), within_half=(gap <= 0.5).float().mean().item(),
                             better=(gap < -0.5).float().mean().item(), **(extra or {})))
            print(f"{name:12s} {method:44s} steps {steps:5.1f}  posterior above today's: median {gap.median():+.3f} max {gap.max():+.3f}  within 0.5: {(gap <= 0.5).float().mean():.1%}"
                  + (f"  {extra}" if extra else ""), flush=True)
        # one print at a time, as a session would run it: the number of steps is per print
        each = lambda start: [cal.refine(prints[i : i + 1], start[i : i + 1]) for i in range(len(prints))]
        join = lambda parts: (type(parts[0][0])(torch.cat([f.mean for f, _ in parts]), torch.cat([f.covariance for f, _ in parts])), np.mean([s for _, s in parts]))
        row(STOPPED, *join(each(cal.start(prints))))
        for seed, net in enumerate(nets):
            proposal = net(prints).double()
            start, trusted = cal.choose_start(prints, proposal)
            away = ((proposal - ref["mean"]).abs() / fine).median(0).values
            row(f"{NETWORK}, seed {seed}", *join(each(start)), dict(trusted=trusted.float().mean().item(), proposal_off_in_fine_units=[round(v, 1) for v in away.tolist()]))
            row(f"network start without the grid's check, seed {seed}", *join(each(proposal)))
    (OUT / "compare.json").write_text(json.dumps(rows, indent=1))


def time_it():
    """One CPU thread, one print at a time, 16 prints of the development sessions. The fits take turns in a shuffled
    order; every call is timed alone, three times, and the fastest counts (as in unknown_u6_time.py)."""
    torch.set_num_threads(1)
    cal = calibrator("cpu")
    cal.start(torch.zeros(1, 80, 80))  # builds the coarse grid: done once per pattern, not per session
    net = calibration_network.load(NETWORKS[0], "cpu")
    prints = torch.load(OUT / "reference_development.pt")["prints"][:16]

    @torch.no_grad()
    def proposed(p):
        return cal.refine(p, cal.choose_start(p, net(p).double())[0])

    calls = {TODAY: lambda p: cal.fit(p), STOPPED: lambda p: cal.refine(p, cal.start(p)), NETWORK: proposed, "the network alone": lambda p: net(p), "the grid's start alone": lambda p: cal.start(p)}
    rng, times = np.random.default_rng(0), {k: np.zeros(len(prints)) for k in calls}
    for i in range(-1, len(prints)):  # print -1 warms up and is not recorded
        for name in rng.permutation(list(calls)):
            took = []
            for _ in range(3):
                began = time.perf_counter()
                with torch.no_grad():
                    calls[name](prints[max(i, 0) : max(i, 0) + 1])
                took.append(1e3 * (time.perf_counter() - began))
            if i >= 0:
                times[name][i] = min(took)
    np.savez_compressed(OUT / "timing_cpu.npz", **times)
    for name, t in times.items():
        print(f"{name:44s} {t.mean():8.1f} ms per print (median {np.median(t):.1f})", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, t = json.loads((OUT / "compare.json").read_text()), np.load(OUT / "timing_cpu.npz")
    lines = ["# U3: calibration as 'a network proposes, Newton refines'", "",
             "Development data: 64 tuning prints and 192 further development prints, each fitted on its own; the reference is today's fit (coarse grid start, 30 Newton steps). "
             "The network was trained on simulated prints only (src/calibration_network.py).", "",
             "| Prints | Fit | Newton steps | Posterior above today's fit: median | largest | Share within 0.5 | Proposals the grid agreed with |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['set']} | {r['method']} | {r['steps']:.1f} | {r['gap_median']:+.3f} | {r['gap_max']:+.3f} | {r['within_half']:.1%} | {'' if 'trusted' not in r else format(r['trusted'], '.1%')} |")
    lines += ["", "## Time per print, one CPU thread", "", "| Fit | ms |", "|---|---|"] + [f"| {k} | {t[k].mean():.0f} |" for k in t.files]
    lines += ["", f"The network's start makes the fit {t[TODAY].mean() / t[NETWORK].mean():.1f} times faster than today's and {t[STOPPED].mean() / t[NETWORK].mean():.1f} times faster than "
              "the same fit from the grid stopped when converged. The coarse grid is built once per calibration pattern (about 3 s), not per session.", ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    FIGS.mkdir(parents=True, exist_ok=True)
    ink, grey, blue = "#222222", "#8a8a8a", "#2b6cb0"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    seeds = [r for r in rows if r["set"] == "development" and r["method"].startswith(NETWORK)]
    steps = {TODAY: [30.0], STOPPED: [r["steps"] for r in rows if r["set"] == "development" and r["method"] == STOPPED], NETWORK: [r["steps"] for r in seeds]}
    for ax, values, unit in ((axes[0], steps, "Newton steps per fit"), (axes[1], {k: [t[k].mean()] for k in (TODAY, STOPPED, NETWORK)}, "ms per fit, one CPU thread")):
        for j, (name, v) in enumerate(values.items()):
            ax.barh(j, np.mean(v), color=(ink, grey, blue)[j], height=0.6)
            ax.plot(v, [j] * len(v), "o", color="white", mec=ink, ms=4)
            ax.text(np.mean(v), j, f"  {np.mean(v):.1f}" if unit.startswith("Newton") else f"  {np.mean(v):.0f}", va="center", fontsize=9)
        ax.set_yticks(range(len(values)), [k.replace(": ", ":\n").replace(", ", ",\n") for k in values], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, max(np.mean(v) for v in values.values()) * 1.2)
        ax.set_xlabel(unit)
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle("Calibrating from one print: the same likelihood maximum, reached from a network's proposal (192 development prints; points: training seeds)", fontsize=10)
    fig.savefig(FIGS / "1_calibration.png", dpi=110, facecolor="white")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    {"reference": lambda: reference(device), "compare": lambda: compare(device), "time": time_it, "report": report}.get(stage, lambda: sys.exit(__doc__))()
