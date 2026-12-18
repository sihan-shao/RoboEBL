"""U2: alignment inside the route. Marks of a session read together, and one mark dose per session.

    uv run python experiments/unknown_u2_alignment.py prepare   # print and read the marks of the tuning sessions, three ways for the sample to move
    uv run python experiments/unknown_u2_alignment.py sweep     # the session filter's settings against the drift error
    uv run python experiments/unknown_u2_alignment.py score     # IoU of the route and the full method with each way of reading
    uv run python experiments/unknown_u2_alignment.py time      # one CPU thread: what alignment costs per layout
    uv run python experiments/unknown_u2_alignment.py report

Development data only: the 64 tuning processes (process seed 77). Layouts are written in a shuffled order.
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import alignment
import fast_solver as fast
import stats
from digital_twin import execute
from point_network import load
from problems import SLOW
from route import run_network
from sessions import DRIFTS, Sessions
from unknown_u1_route import CHUNK, PLAN, TUNING, calibrate

OUT, FIGS = ROOT / "results" / "unknown" / "u2", ROOT / "results" / "figs" / "unknown_u2"
MARKS = {"solved for every layout (first phase)": "solved", "one template per session": "template"}
HALF = 6  # a mark's surroundings that are not scored: 13 x 13 pixels around where the dot prints
SINGLE = [dict(forget=f, restart=r) for f, r in itertools.product((1.0, 0.9, 0.8, 0.6), (0.0, 0.02, 0.05, 0.1, 0.2, 1.0))]  # one filter
BANKS = [dict(forget=f, restart=r) for f, r in itertools.product(((1.0,), (1.0, 0.8), (1.0, 0.8, 0.6)), ((0.02, 1.0), (0.02, 0.2, 1.0), (0.0, 0.05, 0.2, 1.0), (0.01, 0.05, 0.2, 0.5, 1.0)))]
SETTINGS = SINGLE + BANKS  # several filters side by side, weighted by how well each predicted the marks
CHOSEN = OUT / "filter.json"


def around(positions, n=80):
    """True within HALF pixels of each mark's dot: (sessions, layouts, n, n)."""
    i = torch.arange(n, device=positions.device)
    return ((i - positions[..., 0, None]).abs() <= HALF)[..., :, None] & ((i - positions[..., 1, None]).abs() <= HALF)[..., None, :]


def per_session(f, n, *arguments, size=8):
    cut = lambda a, i: {k: v[i : i + size] for k, v in a.items()} if isinstance(a, dict) else a[i : i + size]
    return [f(*(cut(a, i) for a in arguments)) for i in range(0, n, size)]


def prepare(device):
    OUT.mkdir(parents=True, exist_ok=True)
    known = noise = None
    for kind in DRIFTS:
        sessions = Sessions(**TUNING, drift=kind, device=device, shuffle=True)
        if known is None:  # the calibration print is the same however the sample moves afterwards
            known, noise = calibrate(sessions, device)
        saved = dict(path=sessions.path, known={k: v.cpu() for k, v in known.items()}, noise=noise.cpu())
        for label, how in MARKS.items():
            if how == "solved":
                dose = torch.cat(per_session(lambda p, t: alignment.marks(p, t, instrument=SLOW), sessions.n, known, sessions.targets))
                positions = alignment.mark_positions(sessions.targets)
            else:
                parts = per_session(lambda p, t: alignment.session_marks(p, t, instrument=SLOW), sessions.n, known, sessions.targets)
                dose, positions = (torch.cat([part[k] for part in parts]) for k in (0, 1))  # the template itself is not needed here
            delivered = execute(dose.double(), SLOW).delivered
            seen = sessions.develop(delivered, 2)
            evidence = torch.cat(per_session(lambda p, s, d, e: alignment.evidence(s, d, p, e), sessions.n, known, seen, delivered.float(), noise))
            single = torch.cat(per_session(lambda p, s, d, e: alignment.read_shift(s, d, p, e), sessions.n, known, seen, delivered.float(), noise))
            saved[how] = dict(evidence=evidence.cpu(), single=single.cpu(), positions=positions.cpu(), seen=seen.cpu(), written=(delivered > 0).cpu())
            error = (single.cpu().double() - sessions.path).norm(dim=-1)
            print(f"{kind:12s} marks {label:40s} each mark on its own: drift error {error.mean():.3f} px; no mark {sessions.path.norm(dim=-1).mean():.3f} px", flush=True)
        torch.save(saved, OUT / f"prepared_{kind}.pt")


def estimates(saved, how, setting):
    e = saved[how]["evidence"].double()
    shifts = alignment.shift_grid(e)
    return alignment.track(e, shifts, alignment.jump_prior(shifts), **setting)


def sweep():
    data = {kind: torch.load(OUT / f"prepared_{kind}.pt") for kind in DRIFTS}
    error = lambda kind, shift: (shift.double() - data[kind]["path"]).norm(dim=-1).mean().item()
    rows = []
    for how in MARKS.values():
        single = {kind: error(kind, data[kind][how]["single"]) for kind in DRIFTS}
        print(f"marks: {how}; each mark on its own: " + ", ".join(f"{k} {v:.3f}" for k, v in single.items()))
        for setting in SETTINGS:
            got = {kind: error(kind, estimates(data[kind], how, setting)) for kind in DRIFTS}
            rows.append(dict(marks=how, **setting, **got, worst_against_single=max(got[k] - single[k] for k in DRIFTS), mean=float(np.mean(list(got.values())))))
    (OUT / "sweep.json").write_text(json.dumps(rows, indent=1))
    for how in MARKS.values():
        mine = sorted((r for r in rows if r["marks"] == how), key=lambda r: r["mean"])
        print(f"\nmarks: {how}. The twelve settings with the smallest mean drift error (pixels):")
        for r in mine[:12]:
            print(f"  forget {str(r['forget']):16s} restart {str(r['restart']):28s}:  " + "  ".join(f"{k} {r[k]:.3f}" for k in DRIFTS) + f"   mean {r['mean']:.3f}  worst against single {r['worst_against_single']:+.3f}")
    # the rule: the smallest mean error among settings that read at most 0.005 pixels worse than single marks however the sample moves, on the template marks
    safe = [r for r in rows if r["marks"] == "template" and r["worst_against_single"] <= 0.005]
    best = min(safe, key=lambda r: r["mean"])
    CHOSEN.write_text(json.dumps({k: best[k] for k in ("forget", "restart")}))
    print("\nchosen:", CHOSEN.read_text())


@torch.no_grad()
def score(device):
    setting = json.loads(CHOSEN.read_text())
    net = load(ROOT / PLAN["networks"][0], device)
    saved = {}
    for kind in DRIFTS:
        data = torch.load(OUT / f"prepared_{kind}.pt")
        sessions = Sessions(**TUNING, drift=kind, device=device, shuffle=True)
        known, noise = {k: v.to(device) for k, v in data["known"].items()}, data["noise"].to(device)
        readings = {"no mark": (torch.zeros_like(data["path"]), "template"), "told where the sample is": (data["path"], "template")}
        for label, how in MARKS.items():
            readings[f"{label}, each mark on its own"] = (data[how]["single"], how)
            readings[f"{label}, marks of the session together"] = (estimates(data, how, setting), how)
        away = {how: ~around(data[how]["positions"].to(device)) for how in MARKS.values()}
        both = away["solved"] & away["template"]  # away from both kinds of mark: the same pixels for every row
        for reading, (shift, how) in readings.items():
            shift = shift.to(device).float()
            problem = sessions.problem(alignment.add_shift(known, shift), noise)
            plans = {"route": torch.cat([run_network(c, PLAN["route"], net(c.target, c.process, c.noise, c.model())) for c in problem.chunks(CHUNK)]),
                     "full method": torch.cat([fast.plan(c.model(), c.target, c.noise) for c in problem.chunks(CHUNK)])}
            for planner, dose in plans.items():
                dose = dose.unflatten(0, sessions.targets.shape[:2])
                iou = sessions.score(dose, where=both)[0]
                counted = sessions.score(dose, marked=data[how]["seen"].to(device))[0]
                key = f"{kind}|{reading}|{planner}"
                saved[key + "|iou"], saved[key + "|mark_counted"] = iou.cpu().numpy(), counted.cpu().numpy()
                error = (shift.cpu().double() - data["path"]).norm(dim=-1).mean()
                print(f"{kind:12s} {reading:66s} {planner:12s} drift error {error:.3f} px  IoU {iou.mean().item():.4f}  with the mark counted as an error {counted.mean().item():.4f}", flush=True)
    np.savez_compressed(OUT / "scores.npz", **saved)


def time_it(sessions_timed=8):
    """One CPU thread. Today: a mark is solved and read on its own for every layout. New: one template and one
    table per session, then a lookup and a filter step per layout."""
    import time
    torch.set_num_threads(1)
    data = torch.load(OUT / "prepared_jump.pt")
    sessions = Sessions(**TUNING, drift="jump", device="cpu", shuffle=True)
    clock = lambda f: (lambda began: (f(), 1e3 * (time.perf_counter() - began)))(time.perf_counter())
    rows = {k: [] for k in ("today: solve a mark", "today: read a mark", "new: template, once per session", "new: table, once per session", "new: read a mark", "new: filter, per layout")}
    with torch.no_grad():
        for i in range(sessions_timed):
            known, noise, targets = {k: v[i : i + 1] for k, v in data["known"].items()}, data["noise"][i : i + 1], sessions.targets[i : i + 1]
            for k in range(0, targets.shape[1], 5):  # four layouts of the session, each on its own
                dose, took = clock(lambda: alignment.marks(known, targets[:, k : k + 1], instrument=SLOW))
                rows["today: solve a mark"].append(took)
                delivered = execute(dose.double(), SLOW).delivered
                seen = data["solved"]["seen"][i : i + 1, k : k + 1]
                rows["today: read a mark"].append(clock(lambda: alignment.read_shift(seen, delivered.float(), known, noise))[1])
            (dose, positions, template), took = clock(lambda: alignment.session_marks(known, targets, instrument=SLOW))
            rows["new: template, once per session"].append(took)
            delivered = execute(template.double(), SLOW).delivered.float()
            table, took = clock(lambda: alignment.read_table(delivered, known, noise))
            rows["new: table, once per session"].append(took)
            seen, evidence = data["template"]["seen"][i : i + 1], []
            for k in range(targets.shape[1]):
                e, took = clock(lambda: alignment.session_evidence(table, seen[:, k : k + 1], positions[:, k : k + 1], known))
                evidence.append(e)
                rows["new: read a mark"].append(took)
            shifts = alignment.shift_grid(table[0])
            rows["new: filter, per layout"].append(clock(lambda: alignment.track(torch.cat(evidence, 1), shifts, alignment.jump_prior(shifts)))[1] / targets.shape[1])
    means = {k: float(np.mean(v)) for k, v in rows.items()}
    per = len(sessions.targets[0])
    means["today, per layout"] = means["today: solve a mark"] + means["today: read a mark"]
    means[f"new, per layout of a session of {per}"] = (means["new: template, once per session"] + means["new: table, once per session"]) / per + means["new: read a mark"] + means["new: filter, per layout"]
    (OUT / "timing_cpu.json").write_text(json.dumps(means, indent=1))
    for k, v in means.items():
        print(f"{k:44s} {v:8.2f} ms", flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z, setting = np.load(OUT / "scores.npz"), json.loads(CHOSEN.read_text())
    readings = list(dict.fromkeys(k.split("|")[1] for k in z.files))
    n, per = z[z.files[0]].shape
    clusters = np.repeat(np.arange(n), per)
    get = lambda kind, reading, planner, what="iou": z[f"{kind}|{reading}|{planner}|{what}"]
    single, together = "one template per session, each mark on its own", "one template per session, marks of the session together"
    lines = ["# U2: alignment inside the route", "", "Development data: 64 tuning sessions x 20 layouts written in a shuffled order; noisy prints; scored away from both kinds of mark; "
             "95% intervals resample sessions.", "", f"Session filter: {setting}, chosen as the smallest mean drift error among settings that read at most 0.005 pixels worse than "
             "single marks however the sample moves.", ""]
    for kind in DRIFTS:
        lines += [f"## The sample moves: {kind}", "", "| Reading | Route | Full method | Route, mark counted as an error |", "|---|---|---|---|"]
        counted = lambda r: f"{get(kind, r, 'route', 'mark_counted').mean():.4f}" if "mark" in r and r != "no mark" else "-"  # the first two rows have no mark of their own
        lines += [f"| {r} | {get(kind, r, 'route').mean():.4f} | {get(kind, r, 'full method').mean():.4f} | {counted(r)} |" for r in readings]
        d = lambda a, b, planner="route": stats.cell(stats.paired(get(kind, a, planner).ravel(), get(kind, b, planner).ravel(), clusters))
        lines += ["", f"Route: marks together minus each mark on its own (template marks): {d(together, single)}.",
                  f"Route: template marks minus marks solved for every layout, each mark on its own: {d(single, 'solved for every layout (first phase), each mark on its own')}.",
                  f"Route minus full method, marks together: {stats.cell(stats.paired(get(kind, together, 'route').ravel(), get(kind, together, 'full method').ravel(), clusters))}.", ""]
    (OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    FIGS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained", sharey=True)
    colours = ["#8a8a8a", "#222222", "#d9822b", "#d9822b", "#2b6cb0", "#2b6cb0"]
    for ax, kind in zip(axes, DRIFTS):
        for j, r in enumerate(readings):
            for k, planner in enumerate(("route", "full method")):
                v = get(kind, r, planner)
                boot = stats.paired(v.ravel(), np.zeros(v.size), clusters)
                ax.errorbar(j + (k - 0.5) * 0.25, boot[0], yerr=[[boot[0] - boot[1]], [boot[2] - boot[0]]], fmt="o" if planner == "route" else "s", color=colours[j], ms=4.5, capsize=2,
                            mfc=colours[j] if planner == "route" else "white", label=planner if j == 1 else None)
        short = {"no mark": "no mark", "told where the sample is": "told where\nthe sample is"}
        label = lambda r: short.get(r, ("mark solved\nper layout,\n" if r.startswith("solved") else "one template\nper session,\n") + ("each mark\nalone" if r.endswith("own") else "marks\ntogether"))
        ax.set_xticks(range(len(readings)), [label(r) for r in readings], fontsize=7.5)
        ax.set_title(f"the sample moves: {kind}", fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("IoU of the noisy print, away from the marks")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Reading alignment marks under unknown processes (64 tuning sessions): filled = fast route, open = full method; 95% intervals over sessions", fontsize=10)
    fig.savefig(FIGS / "1_alignment.png", dpi=110, facecolor="white")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    {"prepare": lambda: prepare(device), "sweep": sweep, "score": lambda: score(device), "time": time_it, "report": report}.get(stage, lambda: sys.exit(__doc__))()
