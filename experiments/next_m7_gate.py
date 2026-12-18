"""M7 gate: the adaptive route on data never scored, once (the plan is results/next/m7/gate_plan.json).

    uv run python experiments/next_m7_gate.py freeze      # rule + timing + sets + hypotheses -> results/next/m7/gate_plan.json
    uv run python experiments/next_m7_gate.py rehearse    # the whole run on development stand-ins, with self-checks (M7_STAGE: where to write)
    git commit ...; uv run python experiments/next_m7_gate.py guard     # here (git): the plan and the code are frozen
    uv run python experiments/next_m7_gate.py gate        # once, here or on a copy: needs gate_cleared.json from guard

Sets: the sealed gate set (seen families, seeds 8000-8249, never scored), and fresh draws of the two held-out
generators (glyphs seed 33, regimes seed 34; M6 scored seeds 31 and 32). Descriptive only: a fresh draw of
crosses (seed 51).

Hypotheses, in this order; each needs every training seed; after the first failure the rest are descriptive:
  G1 gate set: adaptive route non-inferior to the default full method (IoU lower bound > -0.002, expected IoU
     lower bound > -0.003, writing <= 1.03x)
  G2 gate set: at least 3.0x faster than physics 500 (fixed-budget physics, fixed in M6: 2 x 237 + 25) on one
     CPU thread and in GPU batches of 256, for every training seed and every timing block. The adaptive
     route's time is its routing on the gate layouts priced with path times measured beforehand: one layout
     at a time, exit + share that continues x (both - exit); in batches, the mean over 1,000 seeded shuffles
     of the gate layouts into full batches of 256, each priced at the measured cost of a batch with that many
     layouts continuing (padded to 32).
  G3 glyphs, then regimes: against physics 500, IoU and expected IoU lower bounds > -0.002, writing <= 1.03x
Registered comparison R, reported whatever G1-G3 do: adaptive minus frozen route on the gate set and on each
fresh set (lower bounds > -0.0005, writing <= 1.01x of the frozen route).
Intervals: paired percentile bootstrap, 10,000 draws, seed 0; clusters: layout seed (gate set), distinct layout (unseen).
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

import adaptive
from datasets import layout_hash, seen, unseen
from point_network import load
from pricing import ADAPTIVE, BATCH, DEFAULT, EXIT, FROZEN, P400, P450, P500, R100, speed, speed_blocks
from problems import score as score_doses
from route import run_network, run_physics
from stats import paired

LIMIT = int(os.environ.get("M7_LIMIT", "0"))  # smoke tests only
OUT = ROOT / "results" / "next" / "m7"  # the frozen inputs: never the smoke directory
GATE_PLAN, CLEARED, MARKER = OUT / "gate_plan.json", OUT / "gate_cleared.json", OUT / "gate_started.txt"
FRESH = {"glyphs": 33, "regimes": 34}  # hypotheses
CROSSES = 51  # descriptive
STAND_INS = {"glyphs": ("crosses", 21), "regimes": ("dev_regimes", 22)}  # the rehearsal's sets
SPEED = 3.0
METRICS = ("iou", "expected", "time_us", "points")
EQUAL6 = "physics at the frozen route's time (M6)"
TO_DEFAULT = dict(iou=-0.002, expected=-0.003, writing=1.03)
TO_PHYSICS = dict(iou=-0.002, expected=-0.002, writing=1.03)
TO_FROZEN = dict(iou=-0.0005, expected=-0.0005, writing=1.01)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ freeze

def freeze(_):
    if LIMIT or MARKER.exists():
        sys.exit("refusing: M7_LIMIT is set, or the gate has been started")
    plan = json.loads((OUT / "plan.json").read_text())
    if not plan["go"]:
        sys.exit(f"no go: {json.dumps(plan['predicted_speed_up'])}; acceptance {json.dumps({k: v['accepted'] for k, v in plan['acceptance'].items()})}")
    blocks = speed_blocks(plan)
    assert len(blocks) == 3
    gate = dict(
        route=plan["route"], networks=plan["networks"], rule=plan["rule"], default=plan["default"], physics_500=plan["physics_500"],
        physics_450=plan["physics_450"], physics_400=plan["physics_400"], route_100=plan["route_100"],
        equal_time_m6={k: v for k, v in json.loads((ROOT / "results/next/m6/plan.json").read_text())["equal_time"]["route"].items()
                       if k in ("budget", "rounds", "steps", "final", "penalty", "start", "rate")},
        sets=dict(gate="gate2 (seeds 8000-8249)", fresh=FRESH, crosses_descriptive=CROSSES),
        hypotheses=["G1 gate set: non-inferior to the default", "G2 gate set: 3.0x faster than physics 500 on CPU and in GPU batches", "G3 glyphs", "G3 regimes"],
        speed=dict(required=SPEED, blocks=blocks, measured_on=plan["timing_notes"]["conditions"], acceptance=plan["acceptance"],
                   predicted=plan["predicted_speed_up"]),
        checkpoints=plan["checkpoints"], development_scores_sha256=plan["development_scores_sha256"],
        git_commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
    # go / no-go with the quantity G2 uses: the slowest timing block, mixed batches, at the development share + 0.03
    share = plan["predicted_speed_up"]["share"]
    predicted = speed(gate, np.arange(1000) < round(1000 * share))
    gate["speed"]["predicted_as_g2"] = dict(share=share, cpu_speed_up=predicted["cpu_speed_up"], batch_speed_up=predicted["batch_speed_up"])
    print(f"predicted as G2 measures it, at a share of {share:.3f}: CPU {predicted['cpu_speed_up']:.2f}x, GPU batches {predicted['batch_speed_up']:.2f}x", flush=True)
    if min(predicted["cpu_speed_up"], predicted["batch_speed_up"]) < SPEED:
        sys.exit("no go: a timing block is below 3.0; the gate set stays sealed")
    GATE_PLAN.write_text(json.dumps(gate, indent=1) + "\n")
    print(f"wrote {GATE_PLAN}", flush=True)


# ------------------------------------------------------------------ the run (or its rehearsal)

def bars(name, rows_by_seed, refs, clusters, need):
    """Every seed must meet every bar. need: metric -> floor for the lower bound; writing -> largest ratio.
    refs: one reference for all seeds, or one per seed."""
    refs = refs if isinstance(refs, list) else [refs] * len(rows_by_seed)
    seeds, ok = [], True
    for i, (rows, ref) in enumerate(zip(rows_by_seed, refs)):
        r = {"seed": i}
        for metric, floor in need.items():
            if metric == "writing":
                r["writing_ratio"] = float(rows["time_us"].mean() / ref["time_us"].mean())
                r["writing_ok"] = bool(r["writing_ratio"] <= floor)
                ok &= r["writing_ok"]
            else:
                mean, low, high = paired(rows[metric], ref[metric], clusters)
                r |= {f"{metric}_diff": mean, f"{metric}_low": low, f"{metric}_high": high, f"{metric}_ok": bool(low > floor)}
                ok &= r[f"{metric}_ok"]
        seeds.append(r)
    return dict(hypothesis=name, passes=bool(ok), seeds=seeds)


def numbers(scores):
    return {m: torch.cat([x[m] for x in scores]).double().cpu().numpy() for m in METRICS}


@torch.no_grad()
def plan_set(problem, plan, nets, rule, extra_physics=()):
    """Per-layout scores of every system on a set, in batches of 256 in the set's order. Also the routing and,
    as a self-check, how far the adaptive doses are from the two exits they should be made of."""
    chunks = list(problem.chunks(BATCH))
    systems = {DEFAULT: plan["default"], P500: plan["physics_500"], EQUAL6: plan["equal_time_m6"]} | {name: plan[key] for name, key in extra_physics}
    scores = {name: [numbers([score_doses(c, run_physics(c, setting)) for c in chunks])] for name, setting in systems.items()}
    scores |= {label: [] for label in (ADAPTIVE, FROZEN, EXIT, R100)}
    routing, gap, off = [], 0.0, 0
    for net in nets:
        got, more = {label: [] for label in (ADAPTIVE, FROZEN, EXIT, R100)}, []
        for c in chunks:
            out = net(c.target, c.process, c.noise, c.model())
            dose, m, _ = adaptive.plan(c, out, plan["route"], rule)
            both, one = run_network(c, plan["route"], out), adaptive.plan(c, out, plan["route"], adaptive.Rule.never())[0]
            apart = (dose - torch.where(m[:, None, None], both, one)).abs().amax((-2, -1))
            gap, off = max(gap, float(apart.nan_to_num(nan=math.inf).max())), off + int((~(apart <= 1e-4)).sum())  # a NaN counts as differing
            more.append(m.cpu().numpy())
            for label, d in ((ADAPTIVE, dose), (FROZEN, both), (EXIT, one), (R100, run_network(c, plan["route_100"], out))):
                got[label].append(score_doses(c, d))
        routing.append(np.concatenate(more))
        for label, s in got.items():
            scores[label].append(numbers(s))
    return scores, routing, (gap, off / (len(problem) * len(nets)))


def tail(a, b):
    """Per-layout differences a - b: where the worst layouts are."""
    out = {}
    for m in ("iou", "expected"):
        d = a[m] - b[m]
        out[m] = dict(mean=float(d.mean()), min=float(d.min()), p1=float(np.percentile(d, 1)), p5=float(np.percentile(d, 5)),
                      share_worse_than_0_005=float((d < -0.005).mean()), share_worse_than_0_01=float((d < -0.01).mean()))
    return out


def log(stage, line):
    with (stage / "log.txt").open("a") as handle:
        handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")
    print(line, flush=True)


def evaluate(stage, rehearsal, note=None):
    device = "cuda"
    plan = json.loads(GATE_PLAN.read_text())
    stage.mkdir(parents=True, exist_ok=rehearsal)  # the gate's own directories must be new
    if note:
        log(stage, note)
    rule = adaptive.Rule.from_dict(plan["rule"]["rule"])
    nets = [load(ROOT / p, device) for p in plan["networks"]]
    cut = lambda p: p.subset(range(min(LIMIT, len(p)))) if LIMIT else p
    results, failed, summary = [], False, {}

    def record(h, confirmatory):
        results.append(h | {"confirmatory": confirmatory})
        (stage / "hypotheses.json").write_text(json.dumps(results, indent=1) + "\n")  # after every decision: a crash loses nothing

    def decide(h):
        nonlocal failed
        record(h, not failed)
        log(stage, f"{h['hypothesis']}: {'PASSES' if h['passes'] else 'FAILS'}{'' if not failed else ' (descriptive: an earlier hypothesis failed)'}")
        failed |= not h["passes"]

    def run_set(name, problem, clusters, need, extra=()):
        """Scores a set; records R and the descriptive rows; returns the scores and the routing."""
        scores, routing, (gap, off) = plan_set(problem, plan, nets, rule, extra)
        families = np.array([f for f, _ in problem.names])
        np.savez_compressed(stage / f"{name}.npz", clusters=np.asarray(clusters), families=families, **{f"routing|{i}": r for i, r in enumerate(routing)},
                            **{f"{k}|{i}|{m}": v[m] for k, vs in scores.items() for i, v in enumerate(vs) for m in v})
        digest = hashlib.sha256(problem.target.bool().cpu().numpy().tobytes() + b"".join(v.double().cpu().numpy().tobytes() for _, v in sorted(problem.process.items()))
                                + problem.noise.double().cpu().numpy().tobytes())
        log(stage, f"{name}: {len(problem)} layouts scored, {len(set(clusters))} clusters; set hash {digest.hexdigest()[:16]}; share that continues "
                   f"{[round(float(r.mean()), 3) for r in routing]}; adaptive doses differ from their two exits by at most {gap:.1e} "
                   f"({100 * off:.2f}% of layouts by more than 1e-4)")
        if rehearsal:  # a regrouped batch may differ in the last bit and flip a point at the snap threshold: allow a few layouts, not many
            assert off <= 0.01, f"{name}: the adaptive doses are not made of the two exits ({100 * off:.1f}% of layouts differ)"
        base = scores[DEFAULT][0]
        summary[name] = dict(
            layouts=len(problem), clusters=len(set(clusters)), dose_gap=gap,
            systems={k: dict(iou=float(np.mean([s["iou"].mean() for s in v])), expected=float(np.mean([s["expected"].mean() for s in v])),
                             writing_ratio=float(np.mean([s["time_us"].mean() for s in v]) / base["time_us"].mean())) for k, v in scores.items()},
            speed=[speed(plan, r, families) for r in routing], share_by_family={f: float(np.mean([r[families == f].mean() for r in routing])) for f in sorted(set(families))},
            tail_adaptive_minus_frozen=[tail(a, b) for a, b in zip(scores[ADAPTIVE], scores[FROZEN])])
        (stage / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        record(bars(f"R {name}: adaptive route minus frozen route (registered, reported whatever G1-G3 do)", scores[ADAPTIVE], scores[FROZEN], clusters, TO_FROZEN), False)
        ref = base if need is TO_DEFAULT else scores[P500][0]
        for label in (FROZEN, EXIT, R100):  # descriptive: is a failure the routing's or the frozen route's own?
            record(bars(f"{name}: {label} against the same bars (descriptive)", scores[label], ref, clusters, need), False)
        return scores, routing

    def unseen_set(generator, seed):
        p = cut(unseen(generator, 500, device, seed=seed))
        assert LIMIT or len(p) == 500
        hashes = [layout_hash(t) for t in p.target]
        index = {h: i for i, h in enumerate(dict.fromkeys(hashes))}
        return p, [index[h] for h in hashes]  # identical layouts form one cluster

    # the gate set (rehearsal: selection2)
    name = "selection2" if rehearsal else "gate2"
    gate = cut(seen(name, device))
    clusters = [s for _, s in gate.names]
    if not rehearsal and not LIMIT:
        assert len(gate) == 1000 and sorted(set(clusters)) == list(range(8000, 8250)), "not the sealed gate set"
    scores, routing = run_set(name, gate, clusters, TO_DEFAULT, extra=((P400, "physics_400"), (P450, "physics_450")))
    default = scores[DEFAULT][0]
    decide(bars("G1 gate set: adaptive route non-inferior to the default full method", scores[ADAPTIVE], default, clusters, TO_DEFAULT))
    speeds = summary[name]["speed"]
    ok = all(s["cpu_speed_up"] >= SPEED and s["batch_speed_up"] >= SPEED for s in speeds)
    decide(dict(hypothesis=f"G2 gate set: at least {SPEED}x faster than physics 500 on one CPU thread and in GPU batches, every seed and timing block", passes=bool(ok),
                seeds=[dict(seed=i, share=s["share_that_continues"], cpu_speed_up=s["cpu_speed_up"], batch_speed_up=s["batch_speed_up"]) for i, s in enumerate(speeds)]))
    for physics in (P400, P450, P500):  # descriptive: which fixed-budget physics settings meet the bars here
        record(bars(f"{name}: {physics} against the default's bars (descriptive)", scores[physics], default, clusters, TO_DEFAULT), False)
    if rehearsal and not LIMIT:  # the same systems on the same layouts as the development scores: they must agree
        assert sha("results/next/m7/dev.npz") == plan["development_scores_sha256"], "not the development scores the plan names"
        z = np.load(OUT / "dev.npz")
        keep = z["seen|cluster"] >= 1064
        for i, r in enumerate(routing):
            more = rule.more(torch.as_tensor(z[f"seen|s{i}|features"])).numpy()[keep]
            for m in ("iou", "expected"):
                dev = np.where(more, z[f"seen|s{i}|B|{m}"][keep], z[f"seen|s{i}|A|{m}"][keep]).mean()
                assert abs(dev - scores[ADAPTIVE][i][m].mean()) <= 1e-4, f"seed {i} {m}: {scores[ADAPTIVE][i][m].mean()} here, {dev} in the development scores"
            assert abs(more.mean() - r.mean()) <= 0.01, f"seed {i}: routing share {r.mean()} here, {more.mean()} in the development scores"
        log(stage, "selection2 reproduces the development scores (means within 0.0001, shares within 0.01)")
    # fresh draws of the held-out generators (rehearsal: the development generators at their development seeds)
    for generator, seed in plan["sets"]["fresh"].items():
        p, cl = unseen_set(*(STAND_INS[generator] if rehearsal else (generator, seed)))
        s, _ = run_set(f"fresh {generator}", p, cl, TO_PHYSICS)
        decide(bars(f"G3 {generator}: adaptive route against physics 500", s[ADAPTIVE], s[P500][0], cl, TO_PHYSICS))
    p, cl = unseen_set("crosses", 21 if rehearsal else plan["sets"]["crosses_descriptive"])
    s, _ = run_set("fresh crosses", p, cl, TO_PHYSICS)
    record(bars("fresh crosses: adaptive route against physics 500 (descriptive)", s[ADAPTIVE], s[P500][0], cl, TO_PHYSICS), False)
    log(stage, "done")


def rehearse(_):
    evaluate(Path(os.environ.get("M7_STAGE", ROOT / "results" / "next" / ("m7_smoke" if LIMIT else "m7") / "gate_rehearsal")), rehearsal=True)


# ------------------------------------------------------------------ run once

def digested():
    return sorted(p for d in ("experiments", "src") for p in (ROOT / d).rglob("*.py")) + [GATE_PLAN]


def code_digest():
    """One SHA-256 over the code and the gate plan (for a copy without git)."""
    h = hashlib.sha256()
    for p in digested():
        name, body = str(p.relative_to(ROOT)).encode(), p.read_bytes()
        h.update(len(name).to_bytes(8, "big") + name + len(body).to_bytes(8, "big") + body)
    return h.hexdigest()


def guard(_):
    if LIMIT:
        sys.exit("refusing with M7_LIMIT set")
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT)
    dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        sys.exit(f"tracked files have uncommitted changes:\n{dirty}")
    tracked = set(git("ls-files").stdout.split("\n"))
    missing = [str(p.relative_to(ROOT)) for p in digested() if str(p.relative_to(ROOT)) not in tracked]
    if missing:
        sys.exit(f"files that enter the digest are not committed: {missing}")
    if MARKER.exists():
        sys.exit(f"{MARKER} exists: the gate has been started once.")
    head = git("rev-parse", "HEAD").stdout.strip()
    CLEARED.write_text(json.dumps(dict(git_commit=head, code_sha256=code_digest(), cleared=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"cleared at commit {head[:7]}: {CLEARED}", flush=True)


def gate_once(_):
    """Crash rule (the plan's section 16): if this stops after the marker is written, the only rerun allowed is this
    same run with the same code digest, from the start, once: `M7_RERUN_AFTER_CRASH=1` appends to the marker
    and writes to gate_rerun, leaving the crashed run's records in place. A decision the crashed run had
    already logged stands if the two differ."""
    if LIMIT:
        sys.exit("refusing with M7_LIMIT set")
    if not CLEARED.exists() or json.loads(CLEARED.read_text())["code_sha256"] != code_digest():
        sys.exit("not cleared by `guard`, or the code or the gate plan changed since")
    plan = json.loads(GATE_PLAN.read_text())
    for path, digest in plan["checkpoints"].items():
        if sha(path) != digest:
            sys.exit(f"checkpoint changed: {path}")
    adaptive.Rule.from_dict(plan["rule"]["rule"])
    if not torch.cuda.is_available():
        sys.exit("no GPU")
    text = (f"started {time.strftime('%Y-%m-%d %H:%M:%S')} on {os.uname().nodename} ({torch.cuda.get_device_name()}); "
            f"gate plan sha256 {sha(GATE_PLAN)}; cleared {CLEARED.read_text().strip()}\n")
    log_file = OUT / "gate" / "log.txt"
    finished = log_file.exists() and log_file.read_text().rstrip().endswith("done")
    rerun = os.environ.get("M7_RERUN_AFTER_CRASH") == "1" and MARKER.exists() and not finished
    if rerun and (OUT / "gate_rerun").exists():
        sys.exit("the one rerun after a crash has been used")
    if rerun and json.loads(MARKER.read_text().splitlines()[0].split("cleared ", 1)[1])["code_sha256"] != code_digest():
        sys.exit("the code digest differs from the first start in the marker: no rerun")
    with MARKER.open("a" if rerun else "x") as handle:  # "x" fails if the gate was started before
        handle.write(("RERUN AFTER A CRASH, same code digest: " if rerun else "") + text)
    evaluate(OUT / ("gate_rerun" if rerun else "gate"), rehearsal=False,
             note="RERUN after a crash, same code digest; decisions already logged in ../gate/log.txt stand if they differ" if rerun else None)


if __name__ == "__main__":
    {"freeze": freeze, "rehearse": rehearse, "guard": guard, "gate": gate_once}[sys.argv[1]](sys.argv[2:])
