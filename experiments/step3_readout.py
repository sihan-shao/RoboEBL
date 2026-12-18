"""Step 3, extra: what if the calibration print is read with errors?

    uv run python experiments/step3_readout.py

A microscope may misjudge some pixels or be misaligned. Here a share of the
pixels of the calibration print is flipped at random, or the whole print is
shifted by one pixel, before the fit. The fit either ignores this or allows for
0.5% misread pixels. 5% exposure noise, 32 unknown processes, 48 validation
layouts. Also measures how long calibration and planning take.

This was added after the final benchmark, which uses the fit without it.
Writes results/step3/readout.csv and results/step3/timings.csv.
"""
import csv
from dataclasses import replace
from itertools import product
from time import perf_counter

import numpy as np
import torch

import step3_calibration as step3  # first: it makes src importable
from baseline import geometry
from calibration import Calibrator
from digital_twin import execute
from pipeline import plan
from reality import Reality


def write(rows, name):
    with (step3.ROOT / "results" / "step3" / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def readout(device):
    targets = torch.as_tensor(np.stack([geometry(f, s) for f in ("lines", "dots", "rings") for s in range(1000, 1016)]), device=device)
    real = [Reality(replace(p, noise=0.05)) for p in step3.unknown_processes(32, seed=100)]
    pattern = torch.from_numpy(np.load(step3.PATTERN))
    calibrators = {"as in the benchmark": Calibrator(pattern, device=device, extended=True), "allows 0.5% misread": Calibrator(pattern, device=device, extended=True, misread=0.005)}
    calibrator, generator = calibrators["as in the benchmark"], torch.Generator(device).manual_seed(0)
    printed = torch.stack([r.develop(calibrator.dose, generator) for r in real])
    chance = torch.rand(printed.shape, generator=generator, device=device)
    wanted, rows = targets.float().expand(len(real), *targets.shape), []
    readouts = {"no errors": printed}
    readouts |= {f"{100 * share:g}% of pixels wrong": printed ^ (chance < share) for share in (0.001, 0.003, 0.01, 0.03)}
    readouts["read 1 pixel to the side"] = torch.nn.functional.pad(printed[:, :, :-1], (1, 0))
    for (name, seen), (fitted, calibrator) in product(readouts.items(), calibrators.items()):
        fit = calibrator.fit(seen)
        doses = step3.in_chunks(plan, len(real), step3.per_layout(calibrator.process(fit.mean)), wanted, fit.best["noise"].float()[:, None])
        score = torch.stack([step3.iou(r.develop(execute(d.double()).delivered, torch.Generator(device).manual_seed(1 + i)), targets) for i, (r, d) in enumerate(zip(real, doses))])
        rows.append(dict(readout=name, fit=fitted, IoU=score.mean().item(), worst_process=score.mean(1).min().item(), fitted_noise=fit.best["noise"].median().item()))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    write(rows, "readout.csv")


def timings():
    """Seconds for one calibration, and milliseconds per planned layout."""
    rows = []
    torch.set_num_threads(1)
    for device, batch in (("cpu", 1), ("cuda", 256)):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        wait = torch.cuda.synchronize if device == "cuda" else lambda: None
        real = Reality(replace(step3.unknown_processes(1, seed=3)[0], noise=0.05))
        calibrator = Calibrator(torch.from_numpy(np.load(step3.PATTERN)), device=device, extended=True)
        seen = real.develop(calibrator.dose, torch.Generator(device).manual_seed(0))[None]
        calibrator.fit(seen)  # builds the starting grid once
        target = torch.as_tensor(geometry("rings", 1003), device=device, dtype=torch.float32).expand(1, batch, 80, 80)
        fit = calibrator.fit(seen)
        process, noise = step3.per_layout(calibrator.process(fit.mean)), fit.best["noise"].float()[:, None]
        plan(process, target, noise, steps=5, polish=5)
        for name, call, count in (("calibration fit", lambda: calibrator.fit(seen), 1), ("full plan", lambda: plan(process, target, noise), batch)):
            wait()
            start = perf_counter()
            call()
            wait()
            rows.append(dict(device=torch.cuda.get_device_name() if device == "cuda" else "one CPU thread", batch=count, what=name, ms=1e3 * (perf_counter() - start) / count))
            print(rows[-1], flush=True)
    write(rows, "timings.csv")


if __name__ == "__main__":
    readout("cuda" if torch.cuda.is_available() else "cpu")
    timings()
