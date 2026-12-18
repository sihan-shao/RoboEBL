"""Batched interface to the official TwinLitho v2.0 digital twin.

`execute` turns planned doses into the doses the virtual instrument can deliver,
exactly as the official `recipe()` does, but for whole batches and on the GPU.
`export` and `replay` run the official code itself.

v2.0 differs from the notebook: it widens the core blur with the probe size
(1.390 nm instead of 1.1 nm by default) and draws other layouts for the same
seed. Keep the two sets of results apart, and always pass targets explicitly.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "TwinLitho"))
import twinlitho_workflows as v2  # noqa: E402
from twinlitho import Process  # noqa: E402

from forward_model import ForwardModel  # noqa: E402


def twin_process(settings=v2.Settings()):
    """The v2.0 settings as a Process for ForwardModel."""
    return Process(pitch=v2.PITCH, core=settings.effective_core, halo=settings.halo, fraction=settings.fraction,
                   gain=settings.gain, dx=settings.dx, dy=settings.dy, cap=v2.CAP)


def forward_model(settings=v2.Settings(), dtype=torch.float64):
    return ForwardModel(twin_process(settings), dtype=dtype)


@dataclass(frozen=True)
class Execution:
    """What the instrument delivers. All fields but the first two are per layout."""

    delivered: torch.Tensor
    ticks: torch.Tensor
    points: torch.Tensor
    time_us: torch.Tensor
    skipped: torch.Tensor
    clipped: torch.Tensor


def dwell_per_dose(instrument=v2.Instrument(), settings=v2.Settings()):
    """Dwell time in microseconds for a normalised dose of 1."""
    return 0.01 * settings.threshold_uC_cm2 * v2.PITCH**2 / instrument.current


def execute(dose, instrument=v2.Instrument(), settings=v2.Settings()):
    """Round to whole ticks, skip dwells below the minimum, and add up the writing time."""
    lowest = max(1, math.ceil(instrument.min / instrument.tick - 1e-10))
    highest = math.floor(instrument.max / instrument.tick + 1e-10)
    if highest < lowest:
        raise ValueError("No valid dwell tick")
    factor = dwell_per_dose(instrument, settings)
    ideal = dose.double() * factor  # 32-bit arithmetic would misplace doses that lie between two ticks
    ticks = torch.floor(ideal / instrument.tick + 0.5).clamp(max=min(highest, math.floor(v2.CAP * factor / instrument.tick + 1e-10)))
    written = ticks >= lowest
    ticks = torch.where(written, ticks, 0)
    total = lambda a: a.sum((-2, -1))
    return Execution(
        delivered=(ticks * instrument.tick / factor).to(dose.dtype),
        ticks=ticks,
        points=total(written),
        # An integer count times a Python float would fall back to 32-bit precision.
        time_us=total(ticks * instrument.tick) + instrument.settle * total(written).double(),
        skipped=total(~written & (dose > 0)),
        clipped=total(written & (ideal > highest * instrument.tick)),
    )


def execute_straight_through(dose, instrument=v2.Instrument(), settings=v2.Settings()):
    """The delivered dose, with the gradient passed on as if nothing had been rounded."""
    return dose + (execute(dose.detach(), instrument, settings).delivered - dose).detach()


def writing_time(dose, instrument=v2.Instrument(), settings=v2.Settings(), softness=0.1):
    """Smooth estimate of the writing time in microseconds, per layout.

    D / (D + softness) stands in for "this point is written".
    """
    return (dwell_per_dose(instrument, settings) * dose + instrument.settle * dose / (dose + softness)).sum((-2, -1))


def export(path, target, dose, settings=v2.Settings(), instrument=v2.Instrument()):
    """Run the official virtual exposure and save `path`.json (full result) and `path`.csv (recipe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = v2.run("drive", settings, np.asarray(target, float), np.asarray(dose, float), instrument)
    v2.save_json(path.with_suffix(".json"), result)
    v2.save_csv(path.with_suffix(".csv"), result["recipe"])
    return result


def replay(path):
    """Expose the delivered dose of a saved result again with the official forward workflow."""
    settings, target, _ = v2.load_result(path)
    delivered = np.array(v2.json.loads(Path(path).read_text())["delivered_dose"])
    # Rounding can leave the top dose a hair above 4, which the official code would refuse.
    return v2.run("forward", settings, target, delivered.clip(0, v2.CAP))
