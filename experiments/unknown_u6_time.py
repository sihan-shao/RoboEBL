"""U6: what a session costs per layout on one CPU thread, step by step, for three workflows.

    uv run python experiments/unknown_u6_time.py

Development sessions (process seed 177), one session at a time. Every call is timed alone, three times, and the
fastest of the three counts; the three workflows take turns in a shuffled order. Two choices favour the first
phase's workflow: its full method runs on the compiled solver, and its calibration fit uses this phase's faster
Newton step. What happens once per session (calibration, the mark template, its table) is spread over the
session's layouts, so the time per layout depends on how many layouts a session has.
"""
import json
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
import workflow
from calibration import Calibrator
from digital_twin import execute
from pattern_design import SLOW_PATTERN
from point_network import load
from problems import SLOW
from route import run_physics
from sessions import Sessions
from unknown_u6_test import M7, OUT, PROPOSERS, REHEARSAL, routed

SESSIONS, LAYOUTS, REPS = 12, (0, 7, 13, 19), 3  # sessions timed, the layouts of each that are planned, timings per call


def clock(f, reps=REPS):
    """The result and the fastest of `reps` timings, in ms."""
    took = []
    for _ in range(reps):
        began = time.perf_counter()
        out = f()
        took.append(1e3 * (time.perf_counter() - began))
    return out, min(took)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cal = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), extended=True)
    cal.start(torch.zeros(1, 80, 80))  # the coarse grid is built once per pattern, not per session
    planner, proposer = load(ROOT / M7["networks"][0], "cpu"), calibration_network.load(ROOT / PROPOSERS[0], "cpu")
    sessions = Sessions(**REHEARSAL["sessions"], drift="jump", device="cpu", shuffle=True)
    prints, per = sessions.calibration_prints(cal.dose), sessions.targets.shape[1]
    rng, rows = np.random.default_rng(0), []
    for i in range(-1, SESSIONS):  # session -1 warms up (it compiles the solvers) and is not recorded
        s = max(i, 0)
        one, targets, row = prints[s : s + 1], sessions.targets[s : s + 1], {}
        fits = {"old": lambda: cal.fit(one), "plain": lambda: workflow.calibrate(cal, one), "new": lambda: workflow.calibrate(cal, one, proposer=proposer)}
        got = {}
        for name in rng.permutation(list(fits)):
            got[name], row[f"{name}: calibrate"] = clock(fits[name])
        old = ({k: v.float()[:, None] for k, v in cal.process(got["old"].mean).items()}, got["old"].best["noise"].float()[:, None])
        new = got["new"]
        row["new: calibration steps"], row["plain: calibration steps"] = float(new.steps), float(got["plain"].steps)
        # the marks of a session: one template and one table, then a place for every layout
        (_, positions, template), whole = clock(lambda: alignment.session_marks(new.process, targets, instrument=SLOW))
        _, single = clock(lambda: alignment.session_marks(new.process, targets[:, :1], instrument=SLOW))
        row["new: place a mark"] = (whole - single) / (per - 1)
        row["new: template, once"] = single - row["new: place a mark"]
        delivered = execute(template.double(), SLOW).delivered.float()
        table, row["new: table, once"] = clock(lambda: alignment.read_table(delivered, new.process, new.noise))
        blank, shifts = torch.zeros(1, 1, 80, 80, dtype=torch.bool), alignment.shift_grid(table[0])  # reading costs the same whatever the print shows
        parts = {k: [] for k in ("old: solve a mark", "old: read a mark", "old: plan", "new: read a mark", "new: filter", "new: plan", "plain: plan")}
        for k in LAYOUTS:
            target = targets[:, k : k + 1]
            mark, took = clock(lambda: alignment.marks(old[0], target, instrument=SLOW))
            parts["old: solve a mark"].append(took)
            written = execute(mark.double(), SLOW).delivered.float()
            parts["old: read a mark"].append(clock(lambda: alignment.read_shift(blank, written, old[0], old[1]))[1])
            e, took = clock(lambda: alignment.session_evidence(table, blank, positions[:, k : k + 1], new.process))
            parts["new: read a mark"].append(took)
            parts["new: filter"].append(clock(lambda: alignment.track(e.expand(1, per, -1), shifts, alignment.jump_prior(shifts)))[1] / per)
            problem = sessions.problem(old[0], old[1]).subset([s * per + k])
            mine = sessions.problem(new.process, new.noise).subset([s * per + k])
            plans = {"old: plan": lambda: fast.plan(problem.model(), problem.target, problem.noise), "new: plan": lambda: routed(planner, mine),
                     "plain: plan": lambda: run_physics(mine, M7["equal_time_m6"])}
            for name in rng.permutation(list(plans)):
                parts[name].append(clock(plans[name])[1])
        row |= {k: float(np.mean(v)) for k, v in parts.items()}
        if i >= 0:
            rows.append(row)
            print(f"session {i}: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cpu = next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "unknown CPU")
    (OUT / "timing_cpu.json").write_text(json.dumps(dict(hardware=f"one thread, {cpu}", layouts_per_session=per, reps=REPS, sessions=rows), indent=1))
    for length, (old, plain, new) in per_layout(rows, (1, 5, per)).items():
        print(f"a session of {length:2d} layouts, per layout: first phase {sum(old).mean():7.1f} ms, without networks {sum(plain).mean():6.1f} ms, new {sum(new).mean():6.1f} ms "
              f"({sum(old).mean() / sum(new).mean():.1f} times faster)", flush=True)


def per_layout(rows, lengths):
    """{session length: for the first phase's workflow, the one without networks and the new one, the ms per layout of
    (calibration, alignment, planning), one value per timed session}."""
    get = lambda k: np.array([r[k] for r in rows])
    out = {}
    for length in lengths:
        marks = (get("new: template, once") + get("new: table, once")) / length + get("new: place a mark") + get("new: read a mark") + get("new: filter")
        out[length] = ((get("old: calibrate") / length, get("old: solve a mark") + get("old: read a mark"), get("old: plan")),
                       (get("plain: calibrate") / length, marks, get("plain: plan")), (get("new: calibrate") / length, marks, get("new: plan")))
    return out


if __name__ == "__main__":
    main()
