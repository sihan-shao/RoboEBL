"""M6: figures and summary of the final evaluation, from the per-layout scores its one run saved.

    uv run python experiments/next_m6_report.py

Writes results/next/m6/final/summary.md and results/figs/next_m6/1_speed_quality.png, 2_per_set.png.
(The script that ran the evaluation is experiments/next_m6_final.py at commit d407c4b.)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stats import paired

OUT = ROOT / "results" / "next" / "m6"
STAGE = OUT / "final"
FIGS = ROOT / "results" / "figs" / "next_m6"
SEEN = "test"  # the seen families' set of the final evaluation
ROUTE, EQUAL, P500, DEFAULT = "route (unet_m)", "physics, equal time to the route", "physics 500", "default full method"
BLUE, RED, GREY, ORANGE, INK = "#2a78d6", "#c0392b", "#6b6b6b", "#e0a23a", "#222222"


def load(stage, name):
    z = np.load(stage / f"{name}.npz")
    scores = {}
    for key in z.files:
        if "|" in key:
            system, seed, metric = key.split("|")
            scores.setdefault(system, {}).setdefault(int(seed), {})[metric] = z[key]
    return scores, z["clusters"]


def diff(scores, clusters, a, b, metric):
    """Per training seed of a: paired mean difference to b (seed 0 of b) and its interval."""
    ref = scores[b][0][metric]
    return [paired(s[metric], ref, clusters) for _, s in sorted(scores[a].items())]


def mean_over_seeds(scores, system, metric):
    return float(np.mean([s[metric].mean() for s in scores[system].values()]))


def speed_quality(plan):
    scores, clusters = load(STAGE, SEEN)
    cpu = plan["timing"]["cpu, one thread, one layout"]
    ms = lambda name: cpu[name]["mean_ms"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, metric, bar in ((axes[0], "iou", -0.002), (axes[1], "expected", -0.003)):
        d = lambda name: mean_over_seeds(scores, name, metric) - scores[DEFAULT][0][metric].mean()
        for kind, colour, label in (("physics", BLUE, "physics alone, rungs"), ("route", RED, "network route, rungs")):
            names = [n for n in scores if n.startswith(f"rung: {kind} ") and n in cpu]
            names.sort(key=ms)
            ax.plot([ms(n) for n in names], [d(n) for n in names], color=colour, lw=2, marker="o", ms=4, label=label)
        points = [(ROUTE, RED, "*", 16, "network route (frozen)"), (EQUAL, BLUE, "D", 9, "physics at equal time"),
                  (P500, BLUE, "s", 9, "physics 500 (tuned)"), (DEFAULT, INK, "P", 10, "default full method"),
                  ("M1 network, own deployment", GREY, "^", 9, "M1 network, own deployment"),
                  ("previous network + 35 steps", ORANGE, "v", 9, "previous phase: network + 35 steps")]
        for name, colour, marker, size, label in points:
            if name in scores and name in cpu:
                ax.plot(ms(name), d(name), marker=marker, ms=size, color=colour, ls="none", label=label, markeredgecolor="white")
        ax.axhline(0, color=INK, lw=0.8)
        ax.axhline(bar, color=INK, lw=0.8, ls="--")
        ax.set(xscale="log", xlabel="measured planning time per layout, one CPU thread (ms)",
               ylabel=f"{'IoU' if metric == 'iou' else 'expected IoU'} minus the default full method")
        ax.set_xticks([15, 20, 30, 50, 100, 200, 400], ["15", "20", "30", "50", "100", "200", "400"])
        ax.minorticks_off()
        ax.text(200, bar, f"bar {bar}", va="bottom", fontsize=8)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Test split ({len(clusters)} layouts): quality against measured time (three training seeds averaged)", fontsize=11)
    fig.savefig(FIGS / "1_speed_quality.png", dpi=110, facecolor="white")


def per_set():
    sets = [SEEN, "unseen glyphs", "unseen regimes", f"{SEEN} halo 10-17", "table C (carried over)", "table C (fresh draw)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    for ax, metric in zip(axes, ("iou", "expected")):
        for j, name in enumerate(sets):
            scores, clusters = load(STAGE, name)
            if metric not in scores[ROUTE][0]:
                continue
            for k, (ref, colour, label) in enumerate(((EQUAL, BLUE, "route minus physics at equal time"), (P500, ORANGE, "route minus physics 500"))):
                if ref not in scores:
                    continue
                for s, (m, lo, hi) in enumerate(diff(scores, clusters, ROUTE, ref, metric)):
                    x = j + (k - 0.5) * 0.3 + (s - 1) * 0.07
                    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colour, ms=4, capsize=2, label=label if j == 0 and s == 0 else None)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(sets)), [n.replace(" (", "\n(").replace(" halo", "\nhalo") for n in sets], fontsize=8)
        ax.set_ylabel(f"paired difference in {'IoU' if metric == 'iou' else 'expected IoU'}")
        ax.grid(alpha=0.3, axis="y")
    axes[0].legend(fontsize=8)
    fig.suptitle("Every set: the network route against physics alone; 95% intervals, one point per training seed", fontsize=10)
    fig.savefig(FIGS / "2_per_set.png", dpi=110, facecolor="white")


def summary(plan):
    hyp = json.loads((STAGE / "hypotheses.json").read_text())
    lines = ["# M6 final evaluation", "",
             "Generated by `experiments/next_m6_report.py`. Plan: `results/next/m6/plan.json`; protocol: plan section 13.", "",
             "## Hypotheses (in order; each needs all three training seeds)", "", "| Hypothesis | Result | Status | Per seed |", "|---|---|---|---|"]
    for h in hyp:
        cells = []
        for s in h["seeds"] + h.get("vs_physics_500", []):
            parts = [f"{m} {s[m + '_diff']:+.4f} [{s[m + '_low']:+.4f}, {s[m + '_high']:+.4f}]" for m in ("iou", "expected") if m + "_diff" in s]
            if "writing_ratio" in s:
                parts.append(f"writing {s['writing_ratio']:.3f}x")
            cells.append("; ".join(parts))
        lines.append(f"| {h['hypothesis']} | {'passes' if h['passes'] else 'fails'} | {'confirmatory' if h['confirmatory'] else 'descriptive'} | {'<br>'.join(cells)} |")
    timing = plan["timing"]
    lines += ["", "## Measured planning time (selection layouts)", "",
              "| System | CPU, one thread (ms) | GPU, one layout (ms) | GPU, batches of 256 (ms per layout) | CPU speed-up vs default | vs physics 500 | vs equal time |",
              "|---|---|---|---|---|---|---|"]
    for name in (ROUTE, "M1 network, own deployment", "M1 network, route's deployment", DEFAULT, P500, EQUAL, "physics, equal time to M1 own", "previous network + 35 steps"):
        c, g1, g = (timing[k].get(name) for k in ("cpu, one thread, one layout", "gpu, one layout", "gpu, batches of 256"))
        if not c:
            continue
        sp = lambda ref: "{:.2f} [{:.2f}, {:.2f}]".format(*c[f"speed-up vs {ref}"])
        lines.append(f"| {name} | {c['mean_ms']:.1f} | {g1['mean_ms']:.2f} | {g['mean_ms']:.3f} | {sp(DEFAULT)} | {sp(P500)} | {sp(EQUAL)} |")
    lines += ["", "## Mean scores per set (three training seeds averaged)", ""]
    for npz in sorted(STAGE.glob("*.npz")):
        scores, clusters = load(STAGE, npz.stem)
        metrics = [m for m in ("iou", "expected", "time_us") if m in next(iter(scores.values()))[0]]
        lines += [f"### {npz.stem} ({len(clusters)} layouts)", "", "| System | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
        for name in scores:
            lines.append(f"| {name} | " + " | ".join(f"{mean_over_seeds(scores, name, m):.{1 if m == 'time_us' else 4}f}" for m in metrics) + " |")
        lines.append("")
    log = (STAGE / "log.txt").read_text().splitlines()
    lines += ["## Log", "", "```", *log, "```", ""]
    (STAGE / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    plan = json.loads((OUT / "plan.json").read_text())
    FIGS.mkdir(parents=True, exist_ok=True)
    speed_quality(plan)
    per_set()
    summary(plan)
    print(f"wrote {STAGE / 'summary.md'} and figures in {FIGS}")
