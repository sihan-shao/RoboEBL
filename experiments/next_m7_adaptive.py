"""M7: the adaptive route. Every layout runs the frozen route's first round (57 steps); a signal then decides
whether it exits or runs the second round. Development data only until the gate.

    uv run python experiments/next_m7_adaptive.py score      # both exits and the signals, per layout
    uv run python experiments/next_m7_adaptive.py choose     # the routing rule, by the rule below
    uv run python experiments/next_m7_adaptive.py time cpu 3 # also gpu1, gpu256: one process per condition, pinned to one core (here the fourth allowed)
    uv run python experiments/next_m7_adaptive.py merge      # rule and timing -> results/next/m7/plan.json, with the acceptance checks

Development data: the selection sets (1,256 seen layouts), crosses (seed 21) and dev_regimes (seed 22), 500 each.

How the routing rule is chosen. Candidates: a threshold on each of six signals, and on a ridge mix of their
logarithms fitted to the gain of the second round. A candidate is allowed if, for every training seed,
the seen margin to the default method's bars is at least +0.0005 and the
unseen guard slack is not below zero nor more than 0.0001 below the frozen route's. Among the allowed, the one
that sends the fewest seen layouts to the second round wins.

Timing follows the final evaluation's protocol (src/timing.py). The adaptive route's time depends on the layouts,
so its paths are timed apart: every layout exits, every layout continues, and a batch of 256 with 32, 64, ... of
its layouts continuing. M7_SUFFIX=_local names the files of the same timing on another machine (a registered
sensitivity; the gate reads only the files without a suffix). Smoke tests (M7_LIMIT) write to results/next/m7_smoke.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

import adaptive
from datasets import selection, unseen
from point_network import load
from pricing import ADAPTIVE, BATCH, BOTH, CONDITIONS, DEFAULT, EXIT, FROZEN, P400, P450, P500, PARTLY, R100, count_table, price_batches, price_one
from problems import score
from route import run_network, run_physics
from stats import paired, ratio_interval
from timing import measured, timing_layouts

LIMIT = int(os.environ.get("M7_LIMIT", "0"))  # smoke tests only
OUT, FIGS = ROOT / "results" / "next" / ("m7_smoke" if LIMIT else "m7"), ROOT / "results" / "figs" / ("next_m7_smoke" if LIMIT else "next_m7")
RULE = ROOT / "results" / "next" / "m7" / "rule.json"
SUFFIX = os.environ.get("M7_SUFFIX", "")
PLAN6 = json.loads((ROOT / "results" / "next" / "m6" / "plan.json").read_text())
NETS, ROUTE = PLAN6["primary"]["paths"], PLAN6["primary"]["setting"]
ROUTE_100 = next(r for r in PLAN6["rungs"]["network"] if r["budget"] == 100)  # the final evaluation's fixed-step rung, 1 x 85 + 15
PHYSICS_400 = next(r for r in PLAN6["rungs"]["physics"] if r["budget"] == 400)
SETS = ("seen", "crosses", "dev_regimes")
METRICS = ("iou", "expected", "time_us")
MARGIN = 0.0005  # the seen margin a rule must keep
SHAPES = {"cpu": (3, 64, 5), "gpu1": (3, 64, 5), "gpu256": (3, 4, 5)}  # blocks, layout sets, calls: the full protocol


# The best 450-step physics setting on selection data; it missed the bars by 0.0002 (the physics ladder of commit d407c4b).
PHYSICS_450 = dict(budget=450, rounds=2, steps=212, final=25, penalty=0.002, start="plain", rate=0.03)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ score

def development(device):
    sets = {"seen": selection(device), "crosses": unseen("crosses", 500, device), "dev_regimes": unseen("dev_regimes", 500, device)}
    return {k: v.subset(range(LIMIT)) for k, v in sets.items()} if LIMIT else sets


@torch.no_grad()
def both_exits(problem, net):
    """Exit A (one round), exit B (both rounds: the frozen route, checked), and the signals after round 1."""
    out = net(problem.target, problem.process, problem.noise, problem.model())
    a, _, features = adaptive.plan(problem, out, ROUTE, adaptive.Rule.never())
    b, _, _ = adaptive.plan(problem, out, ROUTE, adaptive.Rule.always())
    assert torch.equal(b, run_network(problem, ROUTE, out)), "both rounds for every layout must be the frozen route"
    return a, b, features


def score_dev(_, device="cuda"):
    nets = [load(ROOT / p, device) for p in NETS]
    save = {}
    for name, problem in development(device).items():
        chunks = list(problem.chunks(512))
        for label, setting in (("default", PLAN6["default"]), ("physics500", PLAN6["physics_500"])):
            s = [score(c, run_physics(c, setting)) for c in chunks]
            save |= {f"{name}|{label}|{m}": torch.cat([x[m] for x in s]).cpu().numpy() for m in METRICS}
        for i, net in enumerate(nets):
            parts = [both_exits(c, net) for c in chunks]
            for j, exit_ in enumerate("AB"):
                s = [score(c, p[j]) for c, p in zip(chunks, parts)]
                save |= {f"{name}|s{i}|{exit_}|{m}": torch.cat([x[m] for x in s]).cpu().numpy() for m in METRICS}
            save[f"{name}|s{i}|features"] = torch.cat([p[2] for p in parts]).double().cpu().numpy()
        save[f"{name}|cluster"] = np.array([s for _, s in problem.names])
        save[f"{name}|family"] = np.array([f for f, _ in problem.names])
        print(f"{name}: {len(problem)} layouts scored", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "dev.npz", **save)


# ------------------------------------------------------------------ choose

def routed(z, name, i, rule):
    """Per layout: did it continue, and its scores. `rule`: a Rule, or the routing itself as masks[name][i]."""
    more = rule[name][i] if isinstance(rule, dict) else rule.more(torch.as_tensor(z[f"{name}|s{i}|features"])).numpy()
    return more, {m: np.where(more, z[f"{name}|s{i}|B|{m}"], z[f"{name}|s{i}|A|{m}"]) for m in METRICS}


def seen_terms(got, base, clusters, draws=10000):
    """The three terms whose smallest is the seen margin to the default's bars, and the writing ratio."""
    ratio = got["time_us"].mean() / base["time_us"].mean()
    return (paired(got["iou"], base["iou"], clusters, draws=draws)[1] + 0.002, paired(got["expected"], base["expected"], clusters, draws=draws)[1] + 0.003,
            0.1 * (1.03 - ratio), ratio)


def evaluate(z, rule, keep=None):
    """Worst training seed: the seen margin, the unseen guard slack; mean share of layouts that continue.
    `rule` as for routed(); `keep` (a mask per set) restricts the layouts."""
    margin, slack, share = [], [], {}
    for name in SETS:
        k = np.ones(len(z[f"{name}|cluster"]), bool) if keep is None else keep[name]
        base = {m: z[f"{name}|default|{m}"][k] for m in METRICS}
        for i in range(len(NETS)):
            more, got = routed(z, name, i, rule)
            got = {m: v[k] for m, v in got.items()}
            share.setdefault(name, []).append(more[k].mean())
            if name == "seen":
                margin.append(min(seen_terms(got, base, z["seen|cluster"][k], draws=4000)[:3]))
            else:
                slack += [(got[m] - base[m]).mean() - ((z[f"{name}|physics500|{m}"][k] - base[m]).mean() - 0.002) for m in ("iou", "expected")]
    return dict(margin=float(min(margin)), slack=float(min(slack)), share={n: float(np.mean(v)) for n, v in share.items()})


def gain(z, name, i):
    return sum(z[f"{name}|s{i}|B|{m}"] - z[f"{name}|s{i}|A|{m}"] for m in ("iou", "expected"))


def candidates(z, keep=None):
    """{name: [Rule, ...]}: thresholds along each signal, and along a ridge mix fitted on the kept layouts."""
    k = {n: np.ones(len(z[f"{n}|cluster"]), bool) for n in SETS} if keep is None else keep
    f = np.concatenate([z[f"{n}|s{i}|features"][k[n]] for n in SETS for i in range(len(NETS))])
    y = np.concatenate([gain(z, n, i)[k[n]] for n in SETS for i in range(len(NETS))]).clip(-0.01, 0.02)
    q = np.linspace(0, 1, 41)
    out = {s: [adaptive.Rule.single(s, float(t)) for t in np.quantile(f[:, j], q)] for j, s in enumerate(adaptive.SIGNALS)}
    x = np.log(f + adaptive.TINY)
    mean, scale = x.mean(0), x.std(0) + 1e-9
    design = np.concatenate([(x - mean) / scale, np.ones((len(x), 1))], 1)
    w = np.linalg.solve(design.T @ design + np.eye(design.shape[1]), design.T @ y)
    out["mix"] = [adaptive.Rule(tuple(w[:-1].tolist()), tuple(mean.tolist()), tuple(scale.tolist()), float(w[-1]), float(t)) for t in np.quantile(design @ w, q)]
    return out


def required_slack(frozen):
    """The unseen guard slack a rule must keep: not below zero, nor more than 0.0001 below the frozen route's."""
    return max(0.0, frozen["slack"] - 0.0001)


def pick(z, rules, keep=None):
    """The allowed candidate that sends the fewest seen layouts to the second round. Every row says if it is allowed."""
    frozen = evaluate(z, adaptive.Rule.always(), keep)
    rows = [dict(signal=s, rule=r, **evaluate(z, r, keep)) for s, rs in rules.items() for r in rs]
    for r in rows:
        r["allowed"] = r["margin"] >= MARGIN and r["slack"] >= required_slack(frozen)
    allowed = [r for r in rows if r["allowed"]]
    best = min(allowed, key=lambda r: (r["share"]["seen"], -r["margin"])) if allowed else None
    return best, rows, frozen


def folds(z, k=5):
    """The same procedure on four fifths, applied to the fifth left out; all left-out routings scored together.
    Inside a fold the requirement is relative to the frozen route on the same layouts (an absolute bar is too
    noisy on a part): margin no more than 0.00005 below it, slack no more than 0.0001 below it."""
    rng = np.random.default_rng(0)
    seeds = np.unique(z["seen|cluster"])
    part = {"seen": dict(zip(seeds, rng.permutation(len(seeds)) % k))}
    fold = {n: (np.array([part["seen"][c] for c in z["seen|cluster"]]) if n == "seen" else rng.permutation(len(z[f"{n}|cluster"])) % k) for n in SETS}
    masks = {n: [np.zeros(len(fold[n]), bool) for _ in NETS] for n in SETS}
    picked = []
    for j in range(k):
        fit = {n: fold[n] != j for n in SETS}
        ref = evaluate(z, adaptive.Rule.always(), fit)
        rows = [dict(signal=s, rule=r, **evaluate(z, r, fit)) for s, rs in candidates(z, fit).items() for r in rs]
        ok = [r for r in rows if r["margin"] >= ref["margin"] - 0.00005 and r["slack"] >= ref["slack"] - 0.0001]
        best = min(ok, key=lambda r: (r["share"]["seen"], -r["margin"])) if ok else dict(signal="frozen route", rule=adaptive.Rule.always(), share={"seen": 1.0})
        picked.append(f"{best['signal']} ({100 * best['share']['seen']:.0f}%)")
        for n in SETS:
            for i in range(len(NETS)):
                masks[n][i][~fit[n]] = routed(z, n, i, best["rule"])[0][~fit[n]]
    got, ref = evaluate(z, masks), evaluate(z, adaptive.Rule.always())
    return ["", f"## Honesty check: {k} folds", "",
            "The procedure is repeated on four fifths of the layouts (seen layouts split by layout seed) and its rule is applied to the fifth left out. "
            "Inside a fold the requirement is relative to the frozen route on the same layouts. All left-out routings are then scored together.", "",
            "| | Seen layouts that continue | Crosses | dev_regimes | Seen margin (worst seed) | Unseen guard slack (worst) |", "|---|---|---|---|---|---|",
            f"| Left-out routing | {100 * got['share']['seen']:.0f}% | {100 * got['share']['crosses']:.0f}% | {100 * got['share']['dev_regimes']:.0f}% | {got['margin']:+.5f} | {got['slack']:+.5f} |",
            f"| Frozen route | 100% | 100% | 100% | {ref['margin']:+.5f} | {ref['slack']:+.5f} |", "", "Chosen in the folds: " + ", ".join(picked) + "."]


def details(z, rule):
    """What the reviewers asked to see: per seed, which term binds, the lower bounds against physics 500 that G3 will use."""
    lines = ["", "## The chosen rule, per training seed", "",
             "Seen margin = the smallest of: IoU lower bound + 0.002, expected-IoU lower bound + 0.003, 0.1 x (1.03 - writing ratio). Lower bounds: 10,000 draws.", "",
             "| Seed | Seen that continue | IoU term | Expected term | Writing term (ratio) | Same terms, frozen route |", "|---|---|---|---|---|---|"]
    base = {m: z[f"seen|default|{m}"] for m in METRICS}
    terms = lambda got: seen_terms(got, base, z["seen|cluster"])
    for i in range(len(NETS)):
        more, got = routed(z, "seen", i, rule)
        a, b = terms(got), terms({m: z[f"seen|s{i}|B|{m}"] for m in METRICS})
        lines.append(f"| {i} | {100 * more.mean():.1f}% | {a[0]:+.5f} | {a[1]:+.5f} | {a[2]:+.5f} ({a[3]:.4f}) | {b[0]:+.5f}, {b[1]:+.5f}, {b[2]:+.5f} ({b[3]:.4f}) |")
    lines += ["", "## Against physics 500 on the development unseen sets (the comparison G3 makes on fresh draws)", "",
              "Lower bounds of the paired difference; G3's bar is -0.002. The rule was chosen on the means (the guard), not on these bounds.", "",
              "| Set | Seed | Continue | IoU: adaptive | IoU: frozen route | Expected: adaptive | Expected: frozen route | Writing vs physics 500: adaptive, frozen |", "|---|---|---|---|---|---|---|---|"]
    for name in SETS[1:]:
        cl, ref = np.arange(len(z[f"{name}|cluster"])), {m: z[f"{name}|physics500|{m}"] for m in METRICS}
        for i in range(len(NETS)):
            more, got = routed(z, name, i, rule)
            b = {m: z[f"{name}|s{i}|B|{m}"] for m in METRICS}
            low = lambda x, m: paired(x[m], ref[m], cl)[1]
            lines.append(f"| {name} | {i} | {100 * more.mean():.0f}% | {low(got, 'iou'):+.4f} | {low(b, 'iou'):+.4f} | {low(got, 'expected'):+.4f} | {low(b, 'expected'):+.4f} | "
                         f"{got['time_us'].mean() / ref['time_us'].mean():.3f}x, {b['time_us'].mean() / ref['time_us'].mean():.3f}x |")
    lines += ["", "## The mix", "", "Continue when sum of weight x (log(signal + 1e-6) - mean) / scale + bias > threshold.", "",
              "| " + " | ".join(adaptive.SIGNALS) + " |", "|" + "---|" * len(adaptive.SIGNALS), "| " + " | ".join(f"{w:+.5f}" for w in rule.weights) + " |"]
    return lines


def choose(_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = dict(np.load(OUT / "dev.npz"))
    best, rows, frozen = pick(z, candidates(z))
    exit_all = evaluate(z, adaptive.Rule.never())
    lines = ["# M7: the routing rule, chosen on development data", "", "Generated by `experiments/next_m7_adaptive.py choose`.", "",
             "| Policy | Seen layouts that continue | Crosses | dev_regimes | Seen margin (worst seed) | Unseen guard slack (worst) |", "|---|---|---|---|---|---|"]
    fmt = lambda name, r: (f"| {name} | {100 * r['share']['seen']:.0f}% | {100 * r['share']['crosses']:.0f}% | {100 * r['share']['dev_regimes']:.0f}% | "
                           f"{r['margin']:+.4f} | {r['slack']:+.4f} |")
    lines += [fmt("Every layout exits after round 1", exit_all), fmt("Frozen route (every layout continues)", frozen)]
    if best is None:
        lines += ["", "**No candidate is allowed.**"]
        (OUT / "choose.md").write_text("\n".join(lines) + "\n")
        sys.exit("\n".join(lines))
    lines += [fmt(f"**Chosen: {best['signal']}**", best), "", "## The cheapest allowed threshold of every signal", "",
              "| Signal | Seen layouts that continue | Crosses | dev_regimes | Seen margin | Unseen guard slack |", "|---|---|---|---|---|---|"]
    for s in list(adaptive.SIGNALS) + ["mix"]:
        ok = [r for r in rows if r["signal"] == s and r["allowed"]]
        lines.append(fmt(s, min(ok, key=lambda r: r["share"]["seen"])) if ok else f"| {s} | none allowed | | | | |")
    lines += details(z, best["rule"])
    lines += folds(z)
    families = sorted(set(z["seen|family"]))
    more = np.mean([routed(z, "seen", i, best["rule"])[0] for i in range(len(NETS))], 0)
    lines += ["", "## Who continues under the chosen rule (seen layouts, by family)", "", "| " + " | ".join(families) + " |", "|" + "---|" * len(families),
              "| " + " | ".join(f"{100 * more[z['seen|family'] == f].mean():.0f}%" for f in families) + " |"]
    (OUT / "choose.md").write_text("\n".join(lines) + "\n")
    chosen = json.dumps(dict(signal=best["signal"], rule=best["rule"].to_dict(), development={k: best[k] for k in ("margin", "slack", "share")},
                             frozen_route={k: frozen[k] for k in ("margin", "slack")}), indent=1) + "\n"
    if RULE.exists() and not LIMIT:  # the rule on file stays; the procedure must still give it (machines differ in the last digit of the ridge solve)
        on_file = json.loads(RULE.read_text())
        old = adaptive.Rule.from_dict(on_file["rule"])
        same = all(np.array_equal(routed(z, n, i, old)[0], routed(z, n, i, best["rule"])[0]) for n in SETS for i in range(len(NETS)))
        assert on_file["signal"] == best["signal"] and same and np.allclose(old.weights, best["rule"].weights, rtol=1e-9, atol=0), \
            "the procedure no longer gives the rule that is on file"
    else:
        (OUT / "rule.json").write_text(chosen)
    print("\n".join(lines))
    # figure: the share that continues against the two requirements, every signal
    FIGS.mkdir(parents=True, exist_ok=True)
    colours = dict(zip(list(adaptive.SIGNALS) + ["mix"], ("#2a78d6", "#c0392b", "#e0a23a", "#6b6b6b", "#2e8b57", "#8e5bb0", "#111111")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, key, label, bar in ((axes[0], "margin", "seen margin to the default's bars (worst seed)", MARGIN),
                                (axes[1], "slack", "unseen guard slack (worst seed, score, set)", required_slack(frozen))):
        for s, colour in colours.items():
            pts = sorted((100 * r["share"]["seen"], r[key]) for r in rows if r["signal"] == s)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=2.4 if s == "mix" else 1.4, label=s)
        ax.plot(100 * best["share"]["seen"], best[key], marker="*", ms=17, color="#c0392b", markeredgecolor="white", ls="none", label="chosen rule")
        ax.axhline(bar, color="#222222", ls="--", lw=0.8)
        ax.text(1, bar, f" required {bar:+.4f}", fontsize=8, va="bottom")
        ax.set(xlabel="seen layouts that run the second round (%)", ylabel=label, xlim=(0, 100))
        ax.grid(alpha=0.3)
    axes[0].legend(title="routing signal", fontsize=8, title_fontsize=8, loc="lower right")
    fig.suptitle("M7 on development data: the fewer layouts continue, the faster; both requirements must hold (100% is the frozen route)", fontsize=11)
    fig.savefig(FIGS / "1_routing_rule.png", dpi=110, facecolor="white")


# ------------------------------------------------------------------ timing (the final evaluation's protocol)

def timed_methods(device, rule, batches):
    net = torch.compile(load(ROOT / NETS[0], device))

    def planner(r, count=None):
        def make(part):
            force = None  # a fixed scattered set of `count` layouts
            if count is not None:
                force = torch.zeros(len(part), dtype=torch.bool)
                force[torch.randperm(len(part), generator=torch.Generator().manual_seed(count))[:count]] = True
                force = force.to(part.target.device)

            def call():
                with torch.no_grad():
                    return adaptive.plan(part, net(part.target, part.process, part.noise, part.model()), ROUTE, r, force=force)[0]
            return call
        return make

    def fixed(setting):
        def make(part):
            def call():
                with torch.no_grad():
                    return run_network(part, setting, net(part.target, part.process, part.noise, part.model()))
            return call
        return make

    def physics(setting):
        def make(part):
            def call():
                with torch.no_grad():
                    return run_physics(part, setting)
            return call
        return make

    out = {ADAPTIVE: planner(rule), EXIT: planner(adaptive.Rule.never()), BOTH: planner(adaptive.Rule.always()), FROZEN: fixed(ROUTE), R100: fixed(ROUTE_100),
           P500: physics(PLAN6["physics_500"]), P450: physics(PHYSICS_450), P400: physics(PHYSICS_400), DEFAULT: physics(PLAN6["default"])}
    if batches:  # the cost of a batch as a function of how many layouts continue (padded to 32)
        out |= {label: planner(adaptive.Rule.never(), n) for n, label in PARTLY.items()}

    def routing(part):  # how many layouts of a timing set the rule sends on, with the network as timed
        with torch.no_grad():
            return int(adaptive.plan(part, net(part.target, part.process, part.noise, part.model()), ROUTE, rule)[1].sum())
    return out, routing


def time_condition(args):
    if len(args) != 2 or args[0] not in CONDITIONS:
        sys.exit("usage: time cpu|gpu1|gpu256 <index, among the allowed cores, of the one core to pin to>")
    condition = args[0]
    os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[int(args[1])]})
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    rule = adaptive.Rule.from_dict(json.loads(RULE.read_text())["rule"])
    device = "cpu" if condition == "cpu" else "cuda"
    layouts = timing_layouts(condition, selection("cuda"))[: 2 if LIMIT else None]
    methods, routing = timed_methods(device, rule, condition == "gpu256")
    OUT.mkdir(parents=True, exist_ok=True)
    t = measured(methods, layouts, device, blocks=1 if LIMIT else 3)
    np.savez(OUT / f"timing_{condition}{SUFFIX}.npz", **t)
    cpu_model = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")), "")
    (OUT / f"timing_{condition}{SUFFIX}.json").write_text(json.dumps(dict(
        condition=CONDITIONS[condition], host=os.uname().nodename, cpu=cpu_model, pinned_to=sorted(os.sched_getaffinity(0)), limit=LIMIT,
        threads=torch.get_num_threads(), continue_per_timing_set=[routing(part) for part in layouts], layouts_per_set=len(layouts[0]),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None, load_average_after=Path("/proc/loadavg").read_text().split()[:3])) + "\n")
    print(f"timing {condition}: " + ", ".join(f"{k} {v.mean():.3f}" for k, v in t.items() if not k.startswith("adaptive, ") or k in (EXIT, BOTH)) + " ms per layout", flush=True)


def merge(_):
    """Rule and timing -> plan.json, with the acceptance checks fixed before the timing was read."""
    choice = json.loads(RULE.read_text())
    timing, notes, accept = {}, {}, {}
    for condition, label in CONDITIONS.items():
        t = dict(np.load(OUT / f"timing_{condition}{SUFFIX}.npz"))
        notes[label] = json.loads((OUT / f"timing_{condition}{SUFFIX}.json").read_text())
        full = all(v.shape == SHAPES[condition] for v in t.values()) and not notes[label]["limit"] and len(notes[label]["pinned_to"]) == 1
        timing[label] = {k: dict(mean_ms=float(v.mean()), median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)), block_mean_ms=v.mean((1, 2)).tolist())
                         for k, v in t.items()}
        for k in (ADAPTIVE, EXIT, BOTH, FROZEN, R100):
            timing[label][k] |= {"speed-up vs physics 500": ratio_interval(t[k], t[P500]), "speed-up vs default": ratio_interval(t[k], t[DEFAULT])}
        mean = {k: v["mean_ms"] for k, v in timing[label].items()}
        counts, size = notes[label]["continue_per_timing_set"], notes[label]["layouts_per_set"]
        on_timing_sets = float(np.sum(counts)) / (size * len(counts))
        priced = price_batches(count_table(mean), counts) if condition == "gpu256" else price_one(mean, on_timing_sets)
        blocks = t[P500].mean((1, 2)) / t[FROZEN].mean((1, 2))
        accept[label] = dict(full_protocol=bool(full), priced_adaptive_ms=priced, measured_adaptive_ms=mean[ADAPTIVE], pricing_error=priced / mean[ADAPTIVE] - 1,
                             physics_500_over_frozen_by_block=blocks.tolist(), block_spread=float(np.abs(blocks / (mean[P500] / mean[FROZEN]) - 1).max()),
                             share_on_timing_sets=on_timing_sets)
        accept[label]["accepted"] = bool(full and abs(accept[label]["pricing_error"]) <= 0.02 and accept[label]["block_spread"] <= 0.02)
        r = timing[label]
        print(f"{label}: adaptive {r[ADAPTIVE]['mean_ms']:.3f} ms ({r[ADAPTIVE]['speed-up vs physics 500'][0]:.2f}x physics 500; priced {priced:.3f}, "
              f"{100 * accept[label]['pricing_error']:+.1f}%), exit {r[EXIT]['mean_ms']:.3f}, both {r[BOTH]['mean_ms']:.3f}, frozen route {r[FROZEN]['mean_ms']:.3f} "
              f"({r[FROZEN]['speed-up vs physics 500'][0]:.2f}x), route 100 {r[R100]['mean_ms']:.3f}, physics 500 {r[P500]['mean_ms']:.3f}, 450 {r[P450]['mean_ms']:.3f}, "
              f"400 {r[P400]['mean_ms']:.3f}; accepted: {accept[label]['accepted']}", flush=True)
    # go / no-go, fixed beforehand: predicted speed-up at the development share + 0.03, in mixed batches
    share = choice["development"]["share"]["seen"] + 0.03
    cpu, batch = ({k: v["mean_ms"] for k, v in timing[CONDITIONS[c]].items()} for c in ("cpu", "gpu256"))
    predicted = dict(share=share, cpu=cpu[P500] / price_one(cpu, share), batch=batch[P500] / price_batches(count_table(batch), [share * BATCH]))
    go = bool(accept[CONDITIONS["cpu"]]["accepted"] and accept[CONDITIONS["gpu256"]]["accepted"] and predicted["cpu"] >= 3.0 and predicted["batch"] >= 3.0)
    print(f"predicted at a share of {share:.3f}: CPU {predicted['cpu']:.2f}x, GPU batches {predicted['batch']:.2f}x -> {'GO' if go else 'NO GO'}", flush=True)
    plan = dict(route=ROUTE, networks=NETS, rule=choice, physics_500=PLAN6["physics_500"], physics_450=PHYSICS_450, physics_400=PHYSICS_400, route_100=ROUTE_100,
                default=PLAN6["default"], timing=timing, acceptance=accept, predicted_speed_up=predicted, go=go, timing_notes=dict(
        protocol="As M6: 64 selection layouts (16 per family) one at a time on one pinned CPU thread and on the GPU; four batches of 256 on the GPU; 2 warm-ups "
                 "+ 5 calls each timed alone, methods in a seeded shuffled order, 3 blocks. The adaptive route's time depends on the layouts: the mean over "
                 "a set is exit + share that continues x (both - exit) for one layout at a time, and the measured batch costs for batches.", conditions=notes),
        checkpoints={p: sha(p) for p in NETS}, development_scores_sha256=sha("results/next/m7/dev.npz"))
    assert plan["checkpoints"] == {p: PLAN6["checkpoints"][p] for p in NETS}, "the networks are not M6's"
    (OUT / f"plan{SUFFIX}.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(f"wrote {OUT / f'plan{SUFFIX}.json'}", flush=True)


if __name__ == "__main__":
    {"score": score_dev, "choose": choose, "time": time_condition, "merge": merge}[sys.argv[1]](sys.argv[2:])
