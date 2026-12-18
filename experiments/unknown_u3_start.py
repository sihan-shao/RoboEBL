"""U3: how often does the calibration end away from the best fit, from the coarse grid's start and from a network's proposal?

    uv run python experiments/unknown_u3_start.py fit grid     # also: first, 0, 1, 2 (the networks); CPU, 5 to 70 minutes each; refuses to overwrite a saved fit
    uv run python experiments/unknown_u3_start.py report

Added after the registered test (U6), where on one of 128 fresh sessions every fit from the grid left the
physical range (an astigmatism below -1; the fit has no bound there) and the fits from the networks' proposals
did not. One case is not a rate, so this counts it on new development prints: 1,024 in the designed ranges
and 512 in ranges 30% wider. A fit counts as off if its negative log posterior is more than 0.5 above the
best fit any start reached on that print. Calibration only: nothing is planned or scored. The prints are
drawn on the CPU; the simulated noise depends on the device. The saved count was made with the calibration
as it was in the registered run. Since then Calibrator refuses steps outside the physical range, so a new
count can only find fits that end away from the best one.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

import calibration_network
import workflow
from calibration import NAMES, Calibrator
from pattern_design import SLOW_PATTERN
from sessions import Sessions

OUT = ROOT / "results" / "unknown" / "u3"
SETS = dict(designed=dict(processes=1024, process_seed=1177, layout_seeds=[20000, 21024]),
            wider=dict(processes=512, process_seed=1577, layout_seeds=[22000, 22512], stretch=1.3))
NETWORKS = [ROOT / f"checkpoints/unknown/calibration_s{seed}.pt" for seed in (0, 1, 2)]
STARTS = ("first", "grid", "0", "1", "2")  # the first phase's 30 steps; the grid's start, stopped when converged; a network's proposal
WITHIN, STEPS = 0.5, 30


@torch.no_grad()
def fit(which):
    if (OUT / f"start_{which}.pt").exists():
        sys.exit(f"{OUT / f'start_{which}.pt'} exists and was fitted before Calibrator got its bound; move it away to fit again with today's code")
    torch.set_num_threads(1)
    cal = Calibrator(torch.from_numpy(np.load(SLOW_PATTERN)), extended=True)
    proposer = calibration_network.load(NETWORKS[int(which)], "cpu") if which.isdigit() else None
    saved = {}
    for name, settings in SETS.items():
        prints = Sessions(**settings, device="cpu").calibration_prints(cal.dose)
        if which == "first":
            mean = torch.cat([cal.fit(prints[i : i + 64]).mean for i in range(0, len(prints), 64)])
            steps, trusted = torch.full((len(prints),), STEPS), torch.ones(len(prints), dtype=torch.bool)
        else:
            got = workflow.calibrate(cal, prints, proposer=proposer, steps=STEPS)
            mean, steps, trusted = got.mean, got.steps, torch.ones(len(prints), dtype=torch.bool) if got.trusted is None else got.trusted
        value = torch.cat([cal.negative_log_posterior(mean[i : i + 64], prints[i : i + 64]) for i in range(0, len(prints), 64)])
        saved[name] = dict(mean=mean, value=value, steps=steps, trusted=trusted)
        print(f"{which} {name}: {len(prints)} prints, mean steps {steps.float().mean():.1f}, astigmatism outside (-1, 1) in {int((mean[:, NAMES.index('astigmatism')].abs() >= 1).sum())}", flush=True)
    torch.save(saved, OUT / f"start_{which}.pt")


def report():
    got = {which: torch.load(OUT / f"start_{which}.pt") for which in STARTS}
    label = {"first": "first phase: grid start, 30 steps", "grid": "grid start, stopped when converged", "0": "network start, seed 0", "1": "network start, seed 1", "2": "network start, seed 2"}
    record, lines = {}, ["## How often a fit ends away from the best fit", "",
                         f"New development prints (drawn on the CPU), calibration only. Off: more than {WITHIN} above the best negative log posterior any start reached on that print. "
                         "Out of range: a fitted astigmatism outside (-1, 1), where the planning model returns no number.", "",
                         "| Prints | Start | Off | Out of range | Not converged in 30 steps | Newton steps | Proposals the grid agreed with |", "|---|---|---|---|---|---|---|"]
    for name, settings in SETS.items():
        best = torch.stack([got[which][name]["value"] for which in STARTS]).nan_to_num(float("inf")).amin(0)
        record[name] = {}
        for which in STARTS:
            g = got[which][name]
            gap = g["value"].nan_to_num(float("inf")) - best
            wrong, outside = gap > WITHIN, g["mean"][:, NAMES.index("astigmatism")].abs() >= 1
            stuck = (g["steps"] >= STEPS) if which != "first" else torch.zeros_like(wrong)
            record[name][which] = dict(prints=len(gap), wrong=int(wrong.sum()), out_of_range=int(outside.sum()), not_converged=int(stuck.sum()), steps=float(g["steps"].float().mean()),
                                       trusted=float(g["trusted"].float().mean()), largest_gap=float(gap.max()), wrong_prints=wrong.nonzero().flatten().tolist())
            r = record[name][which]
            lines.append(f"| {name} ({settings['processes']}) | {label[which]} | {r['wrong']} | {r['out_of_range']} | {'-' if which == 'first' else r['not_converged']} | {r['steps']:.1f} | "
                         f"{'' if not which.isdigit() else format(r['trusted'], '.1%')} |")
    lines += ["", "Prints on which a network's start ends off and the grid's does not, and the other way round: "
              + "; ".join(f"{name}: " + ", ".join(f"seed {w} {len(set(record[name][w]['wrong_prints']) - set(record[name]['grid']['wrong_prints']))} / "
                                                  f"{len(set(record[name]['grid']['wrong_prints']) - set(record[name][w]['wrong_prints']))}" for w in ("0", "1", "2")) for name in SETS) + ".", ""]
    (OUT / "start.json").write_text(json.dumps(record, indent=1))
    (OUT / "start.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "fit" and len(sys.argv) > 2 and sys.argv[2] in STARTS:
        fit(sys.argv[2])
    elif stage == "report":
        report()
    else:
        sys.exit(__doc__)
