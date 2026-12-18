"""U6: the registered test of a writing session under unknown processes.

    uv run python experiments/unknown_u6_test.py freeze     # write the plan: data, arms, bars, and the hashes of code and networks
    uv run python experiments/unknown_u6_test.py rehearse   # the whole run on development sessions (process seed 177)
    uv run python experiments/unknown_u6_test.py guard      # the code is committed and the run has not been started: clear it
    uv run python experiments/unknown_u6_test.py run        # once, on freshly drawn sessions
    uv run python experiments/unknown_u6_test.py report [rehearsal]

A session: an unknown process with every effect at once, one calibration print, then 20 layouts written one after
another while the sample moves (sessions.py). Every arm is a whole workflow: how it calibrates, how it aligns, how
it plans. All arms meet the same processes, layouts and noise.
"""
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import alignment
import calibration_network
import fast_solver as fast
import stats
import workflow
from calibration import Calibrator
from digital_twin import execute
from pattern_design import SLOW_PATTERN
from point_network import load
from problems import SLOW
from route import run_network, run_physics
from sessions import DRIFTS, EXTRA, Sessions

OUT, FIGS = ROOT / "results" / "unknown" / "u6", ROOT / "results" / "figs" / "unknown_u6"
PLAN, CLEARED, MARKER = OUT / "plan.json", OUT / "cleared.json", OUT / "run_started.txt"
M7 = json.loads((ROOT / "results" / "next" / "m7" / "gate_plan.json").read_text())
PROPOSERS = [f"checkpoints/unknown/calibration_s{seed}.pt" for seed in (0, 1, 2)]
CHUNK = 160  # layouts planned at a time

# Process seeds lie far apart: the noise of session i is drawn from seed + 1000 x purpose + i.
FRESH = dict(sessions=dict(processes=128, process_seed=9200, layout_seeds=[16000, 16512]), wide=dict(processes=64, process_seed=9600, layout_seeds=[17000, 17256], stretch=1.3),
             far=dict(processes=64, process_seed=9800, layout_seeds=[19000, 19064], stretch=2.0))
REHEARSAL = dict(sessions=dict(processes=64, process_seed=177, layout_seeds=[15000, 15256]), wide=dict(processes=16, process_seed=577, layout_seeds=[18000, 18064], stretch=1.3),
                 far=dict(processes=16, process_seed=777, layout_seeds=[19500, 19516], stretch=2.0))
if os.environ.get("U6_SMOKE") == "1":  # a few sessions, to try the script; U6_PROPOSER may name one calibration network to stand in for all three
    PROPOSERS = [os.environ.get("U6_PROPOSER", p) for p in PROPOSERS]
    REHEARSAL = dict(sessions=dict(processes=4, process_seed=177, layout_seeds=[15000, 15016]), wide=dict(processes=2, process_seed=577, layout_seeds=[18000, 18008], stretch=1.3),
                     far=dict(processes=2, process_seed=777, layout_seeds=[19500, 19502], stretch=2.0))
PRIMARY = "jump"  # how the sample moves in the registered tests: once after the calibration, as in the first phase's table C

OLD = "first-phase workflow: grid calibration, a mark solved and read per layout, full method"
NEW = "new workflow: network calibration, marks of a session read together, fast route"
PLAIN = "workflow without networks: grid calibration, marks read together, physics at the route's time"
FULL = "new calibration and alignment, full method"
EQUAL = "new calibration and alignment, physics at the route's time"
SINGLE = "new workflow, but each mark read on its own"
GRID = "new workflow, but the grid's calibration"
NOMARK = "new calibration, no mark, fast route"
SEEDED = (NEW, FULL, EQUAL, SINGLE, GRID, NOMARK)  # one result per training seed (planner seed i with calibration network seed i)

# (name, how the sample moves, arm, reference arm, bar for the lower end of the 95% interval of arm - reference, what it says)
# In this order: the claims about the workflow first, the one about the planner network alone (T7) after them,
# so that no claim is made void by a later, unrelated one. T8 is the strongest and comes last.
TESTS = [("T1", "jump", NEW, SINGLE, 0.0, "reading the marks of a session together beats reading each alone"),
         ("T2", "jump", NEW, FULL, -0.005, "the fast route is not inferior to the full method, same calibration and alignment"),
         ("T3", "jump", NEW, OLD, -0.005, "the new workflow is not inferior to the first phase's"),
         ("T4", "walk", NEW, SINGLE, 0.0, "if the sample keeps walking, reading together still helps"),
         ("T5", "independent", NEW, SINGLE, -0.002, "if the sample jumps anew before every layout, reading together does not hurt"),
         ("T6", "jump", NEW, GRID, -0.002, "starting the calibration from the network's proposal loses nothing"),
         ("T7", "jump", NEW, EQUAL, 0.0, "the planner network adds to physics at equal time"),
         ("T8", "jump", NEW, OLD, 0.0, "the new workflow prints better than the first phase's")]
WITHIN, SHARE = 0.5, 0.99  # T6 also asks: the fit from the network's start is within 0.5 of the first phase's fit (negative log posterior) for 99% of the prints, in fewer steps than from the grid


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def per_session(f, n, *arguments, size=8):
    cut = lambda a, i: {k: v[i : i + size] for k, v in a.items()} if isinstance(a, dict) else a[i : i + size]
    return torch.cat([f(*(cut(a, i) for a in arguments)) for i in range(0, n, size)])


def planned(problem, f):
    return torch.cat([f(c) for c in problem.chunks(CHUNK)])


# ------------------------------------------------------------------ one set of sessions, every arm

def routed(planner, c):
    """The fast route on a problem: the planner network's proposal, then the short re-solve."""
    model = c.model()
    return run_network(c, M7["route"], planner(c.target, c.process, c.noise, model), model)


def calibration_record(cal, prints, first_phase, stopped, proposed):
    """How the calibrations compare, without any truth: steps, trust, and how far each fit ends above the first phase's
    (negative log posterior; the first phase's fit runs 30 steps from the grid)."""
    best = cal.negative_log_posterior(first_phase.mean, prints)
    gap = lambda c: (cal.negative_log_posterior(c.mean, prints) - best).cpu()
    apart = lambda c: {k: (c.process[k] - stopped.process[k]).abs().max().item() for k in stopped.process if k != "halo"} | {"noise": (c.noise - stopped.noise).abs().max().item()}
    return dict(prints=len(prints), steps_grid=stopped.steps.float().mean().item(), steps_network=[c.steps.float().mean().item() for c in proposed],
                trusted=[c.trusted.float().mean().item() for c in proposed], within_grid=(gap(stopped) <= WITHIN).float().mean().item(),
                within_network=[(gap(c) <= WITHIN).float().mean().item() for c in proposed], largest_gap_network=[gap(c).max().item() for c in proposed],
                largest_difference_to_the_fit_from_the_grid=[apart(c) for c in proposed])


@torch.no_grad()
def run_set(settings, kinds, device, stage, label, say):
    """Every arm on one set of sessions, for each way the sample moves. Saves one file of scores per way."""
    cal = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), device=device, extended=True)
    planners = [load(ROOT / path, device) for path in M7["networks"]]
    proposers = [calibration_network.load(ROOT / path, device) for path in PROPOSERS]
    seeds = range(len(planners))
    sessions = {kind: Sessions(**settings, drift=kind, device=device, shuffle=True) for kind in kinds or [PRIMARY]}
    first = sessions[next(iter(sessions))]
    targets, n, shape = first.targets, first.n, first.targets.shape[:2]
    prints = first.calibration_prints(cal.dose)  # before the sample moves: the same however it moves later

    # calibrations: the first phase's fit; the same fit stopped when converged; that with a network's start
    fit = cal.fit(prints)
    old = ({k: v.float()[:, None] for k, v in cal.process(fit.mean).items()}, fit.best["noise"].float()[:, None])
    stopped = workflow.calibrate(cal, prints)
    proposed = [workflow.calibrate(cal, prints, proposer=lambda p, net=net: net(p)) for net in proposers]
    record = calibration_record(cal, prints, fit, stopped, proposed)
    say(f"{label}: calibration steps from the grid {record['steps_grid']:.1f}, from the network {[round(v, 1) for v in record['steps_network']]}; proposals trusted {record['trusted']}; "
        f"share of fits within {WITHIN} of the first phase's fit: from the grid {record['within_grid']:.3f}, from the network {record['within_network']}")
    if not kinds:  # calibration only
        return (stage / f"{label} record.json").write_text(json.dumps(record, indent=1))

    # marks: doses do not depend on how the sample moves
    old_dose = execute(per_session(lambda p, t: alignment.marks(p, t, instrument=SLOW), n, old[0], targets).double(), SLOW).delivered
    i = torch.arange(targets.shape[-1], device=device)
    spot = alignment.mark_positions(targets)
    old_around = ((i - spot[..., 0, None]).abs() <= workflow.HALF)[..., :, None] & ((i - spot[..., 1, None]).abs() <= workflow.HALF)[..., None, :]
    calibrations = {"grid": stopped, **dict(enumerate(proposed))}
    marks = {key: workflow.Marks(c.process, c.noise, targets, SLOW) for key, c in calibrations.items()}
    delivered = {key: execute(m.dose.double(), SLOW).delivered for key, m in marks.items()}
    away = ~old_around
    for m in marks.values():
        away = away & ~m.around  # scored away from every arm's mark: the same pixels for all
    record["share_scored"] = away.float().mean().item()

    def save(arms, s, kind):
        saved = dict(families=np.array([[family for family, _ in own] for own in s.names]))
        for name, (dose, mark) in arms.items():
            dose = dose.unflatten(0, shape)
            iou, run = s.score(dose, where=away)
            counted = s.score(dose, marked=mark)[0] if mark is not None else s.score(dose)[0]
            saved[name + " | iou"], saved[name + " | mark_counted"], saved[name + " | time_us"] = iou.cpu().numpy(), counted.cpu().numpy(), run.time_us.cpu().numpy()
            say(f"{label} {kind}: {name:105s} IoU {iou.mean().item():.4f}  mark counted {counted.mean().item():.4f}  writing {run.time_us.mean().item():.0f} us")
        np.savez_compressed(stage / f"{label} {kind}.npz", **saved)

    for kind in kinds:
        s = sessions[kind]
        seen_old = s.develop(old_dose, 2)
        shift_old = per_session(lambda p, pr, d, e: alignment.read_shift(pr, d, p, e), n, old[0], seen_old, old_dose.float(), old[1])
        seen = {key: s.develop(delivered[key], 2) for key in marks}
        together = {key: m.read(seen[key]) for key, m in marks.items()}
        alone = {key: marks[key].read(seen[key], forget=1.0, restart=1.0) for key in seeds}
        error = lambda shift: (shift.double().cpu() - s.path).norm(dim=-1).mean().item()
        record[kind] = dict(no_mark=s.path.norm(dim=-1).mean().item(), first_phase=error(shift_old), together=[error(together[k]) for k in seeds], alone=[error(alone[k]) for k in seeds])
        say(f"{label} {kind}: drift error in pixels: no mark {record[kind]['no_mark']:.3f}, first phase {record[kind]['first_phase']:.3f}, each mark alone {record[kind]['alone']}, together {record[kind]['together']}")

        route = lambda k: (lambda c: routed(planners[k], c))
        equal, full = (lambda c: run_physics(c, M7["equal_time_m6"])), (lambda c: fast.plan(c.model(), c.target, c.noise))
        if kind in EXTRA:  # a probe: the new workflow and its single-mark reading, one seed
            arms = {f"{NEW} | seed 0": (planned(s.problem(marks[0].aligned(together[0]), proposed[0].noise), route(0)), seen[0]),
                    f"{SINGLE} | seed 0": (planned(s.problem(marks[0].aligned(alone[0]), proposed[0].noise), route(0)), seen[0])}
            save(arms, s, kind)
            continue
        with_grid = s.problem(marks["grid"].aligned(together["grid"]), stopped.noise)
        arms = {OLD: (planned(s.problem(alignment.add_shift(old[0], shift_old), old[1]), full), seen_old),
                PLAIN: (planned(with_grid, equal), seen["grid"])}
        for k in seeds:
            mine = s.problem(marks[k].aligned(together[k]), proposed[k].noise)
            arms[f"{NEW} | seed {k}"] = (planned(mine, route(k)), seen[k])
            arms[f"{EQUAL} | seed {k}"] = (planned(mine, equal), seen[k])
            arms[f"{SINGLE} | seed {k}"] = (planned(s.problem(marks[k].aligned(alone[k]), proposed[k].noise), route(k)), seen[k])
            arms[f"{GRID} | seed {k}"] = (planned(with_grid, route(k)), seen["grid"])
            arms[f"{NOMARK} | seed {k}"] = (planned(s.problem(proposed[k].process, proposed[k].noise), route(k)), None)
            if (label == "sessions" and kind == PRIMARY) or k == 0:  # the full method is the costly arm: every seed where a test needs it, one seed elsewhere
                arms[f"{FULL} | seed {k}"] = (planned(mine, full), seen[k])
        save(arms, s, kind)
    (stage / f"{label} record.json").write_text(json.dumps(record, indent=1))


def verdicts(stage):
    """The registered tests, in order, on the saved scores. A test passes if the lower end of the interval is above
    its bar for every training seed. After a failure the later tests are reported but no longer count."""
    rows, alive = [], True
    for name, kind, arm, reference, bar, claim in TESTS:
        z = np.load(stage / f"sessions {kind}.npz")
        n, per = z[f"{OLD} | iou"].shape
        clusters = np.repeat(np.arange(n), per)
        get = lambda a, seed: z[f"{a} | seed {seed} | iou" if a in SEEDED else f"{a} | iou"].ravel()
        intervals = [stats.paired(get(arm, seed), get(reference, seed), clusters) for seed in range(len(M7["networks"]))]
        passed, extra = all(low > bar for _, low, _ in intervals), {}
        if reference == GRID:  # the calibration itself must also agree with the first phase's fit, and take fewer steps
            record = json.loads((stage / "sessions record.json").read_text())
            extra = dict(within=record["within_network"], steps_network=record["steps_network"], steps_grid=record["steps_grid"])
            passed = passed and all(w >= SHARE for w in extra["within"]) and all(n < extra["steps_grid"] for n in extra["steps_network"])
        rows.append(dict(test=name, moves=kind, arm=arm, reference=reference, bar=bar, claim=claim, intervals=intervals, passed=passed, counts=alive, **extra))
        alive = alive and passed
    return rows


def evaluate(stage, data, rehearsal):
    stage.mkdir(parents=True, exist_ok=rehearsal)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log = (stage / "log.txt").open("a")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    say(f"{time.strftime('%Y-%m-%d %H:%M:%S')} on {os.uname().nodename} ({torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}); {'REHEARSAL on development sessions' if rehearsal else 'the registered run'}")
    run_set(data["sessions"], [*DRIFTS, *EXTRA], device, stage, "sessions", say)
    run_set(data["wide"], [PRIMARY], device, stage, "wide", say)
    run_set(data["far"], [], device, stage, "far", say)  # twice the designed ranges: the calibrations only
    rows = verdicts(stage)
    (stage / "hypotheses.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        worst = min(low for _, low, _ in r["intervals"])
        say(f"{r['test']} ({r['moves']}): {'PASSES' if r['passed'] else 'FAILS'}{'' if r['counts'] else ' (descriptive: an earlier test failed)'}  bar {r['bar']:+.4f}, lowest lower end {worst:+.4f}; "
            + "; ".join(stats.cell(i) for i in r["intervals"]) + f"  [{r['claim']}]")
    say("done")


# ------------------------------------------------------------------ freeze, guard, run once

def digested():
    """Everything the run depends on besides the networks: the code, the route's frozen settings, the calibration pattern, the plan."""
    return sorted(p for d in ("experiments", "src") for p in (ROOT / d).rglob("*.py")) + [ROOT / "results" / "next" / "m7" / "gate_plan.json", Path(SLOW_PATTERN), PLAN]


def frozen():
    """What the plan fixes, as this script would run it now."""
    defaults = {k: list(v.default) for k, v in inspect.signature(alignment.track).parameters.items() if k in ("forget", "restart")}
    return dict(data=FRESH, primary=PRIMARY, moves=[*DRIFTS, *EXTRA], tests=[dict(zip(("test", "moves", "arm", "reference", "bar", "claim"), t)) for t in TESTS],
                calibration_criterion=dict(within=WITHIN, share=SHARE), route=M7["route"], equal_time=M7["equal_time_m6"], planners=M7["networks"], proposers=PROPOSERS, filter=defaults)


def code_digest():
    h = hashlib.sha256()
    for p in digested():
        name, body = str(p.relative_to(ROOT)).encode(), p.read_bytes()
        h.update(len(name).to_bytes(8, "big") + name + len(body).to_bytes(8, "big") + body)
    return h.hexdigest()


def freeze():
    if MARKER.exists():
        sys.exit("refusing: the run has been started")
    rehearsal = OUT / "rehearsal" / "hypotheses.json"
    if not rehearsal.exists():
        sys.exit("rehearse first: the plan records the rehearsal's outcome")
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(**frozen(),
                rule="a test passes if the lower end of the 95% interval of arm - reference (paired, resampling sessions, 10,000 draws, seed 0) is above its bar for every one of the three training seeds; "
                     "T6 also needs the calibration criterion for every seed and fewer Newton steps than from the grid; tests count in order until one fails; IoU of noisy prints, scored away from "
                     "every arm's mark; reported but not tested: the marks counted as errors, the late jump and the ramp, the wide-range sessions, the calibrations at twice the designed ranges, times",
                crash_rule="if the run stops for a technical reason after its marker is written, it may be started once more from the beginning with the same code digest (U6_RERUN_AFTER_CRASH=1); "
                           "it then writes to run_rerun and leaves the first records in place; a verdict the first run had already logged stands if the two differ",
                checkpoints={p: sha(p) for p in (*M7["networks"], *PROPOSERS)},
                rehearsal=[dict(test=r["test"], passed=r["passed"], lowest=min(low for _, low, _ in r["intervals"])) for r in json.loads(rehearsal.read_text())],
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
    PLAN.write_text(json.dumps(plan, indent=1) + "\n")
    print(f"wrote {PLAN}")


def guard():
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)
    dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        sys.exit(f"tracked files have uncommitted changes:\n{dirty}")
    tracked = set(git("ls-files").stdout.split("\n"))
    missing = [str(p.relative_to(ROOT)) for p in digested() if str(p.relative_to(ROOT)) not in tracked]
    if missing:
        sys.exit(f"files that enter the digest are not committed: {missing}")
    if MARKER.exists():
        sys.exit(f"{MARKER} exists: the run has been started once")
    CLEARED.write_text(json.dumps(dict(git_commit=git("rev-parse", "HEAD").stdout.strip(), code_sha256=code_digest(), cleared=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"cleared: {CLEARED.read_text().strip()}")


def run_once():
    if not CLEARED.exists() or json.loads(CLEARED.read_text())["code_sha256"] != code_digest():
        sys.exit("not cleared by `guard`, or the code or the plan changed since")
    plan = json.loads(PLAN.read_text())
    for path, digest in plan["checkpoints"].items():
        if sha(path) != digest:
            sys.exit(f"network changed: {path}")
    now = json.loads(json.dumps(frozen()))  # as json, to compare like with like
    changed = [k for k, v in now.items() if plan[k] != v]
    if changed:
        sys.exit(f"the script no longer matches the plan: {changed}")
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    text = f"started {time.strftime('%Y-%m-%d %H:%M:%S')} on {os.uname().nodename} ({torch.cuda.get_device_name()}); plan sha256 {sha(PLAN.relative_to(ROOT))}; cleared {CLEARED.read_text().strip()}\n"
    log = OUT / "run" / "log.txt"
    finished = log.exists() and log.read_text().rstrip().endswith("done")
    rerun = os.environ.get("U6_RERUN_AFTER_CRASH") == "1" and MARKER.exists() and not finished
    if rerun and (OUT / "run_rerun").exists():
        sys.exit("the one rerun after a crash has been used")
    if rerun and json.loads(MARKER.read_text().splitlines()[0].split("cleared ", 1)[1])["code_sha256"] != code_digest():
        sys.exit("the code digest differs from the first start: no rerun")
    with MARKER.open("a" if rerun else "x") as handle:  # "x" fails if the run was started before
        handle.write(("RERUN AFTER A CRASH, same code digest: " if rerun else "") + text)
    evaluate(OUT / ("run_rerun" if rerun else "run"), FRESH, rehearsal=False)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "report":
        import unknown_u6_report
        unknown_u6_report.report(OUT / ("smoke" if os.environ.get("U6_SMOKE") == "1" else "rehearsal" if "rehearsal" in sys.argv[2:] else "run_rerun" if (OUT / "run_rerun").exists() else "run"))
    else:
        smoke = os.environ.get("U6_SMOKE") == "1"
        if smoke and stage != "rehearse":
            sys.exit("U6_SMOKE is for `rehearse` only")
        {"freeze": freeze, "rehearse": lambda: evaluate(OUT / ("smoke" if smoke else "rehearsal"), REHEARSAL, rehearsal=True), "guard": guard, "run": run_once}.get(stage, lambda: sys.exit(__doc__))()
