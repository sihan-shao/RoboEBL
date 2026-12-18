"""Doses that are quick to write and that the instrument can deliver.

Writing time is dwell time plus a settling time for every written point, so it
falls when the dose sits on fewer points. Points below the minimum dwell are
dropped by the instrument, which damages the print.

1. `solve_sparse` penalises D_i / (last D_i + eps), updated a few times. Every
   round is convex. Over the rounds it behaves like a penalty on log(D_i + eps),
   which pushes small doses to zero and leaves large ones alone.
2. `snap_to_instrument` fixes which points are written and solves once more with
   each of them kept above the lowest dose the instrument can deliver.
"""
import math

import torch

from digital_twin import dwell_per_dose, v2
from margin_solver import solve


def lowest_dose(instrument=v2.Instrument(), settings=v2.Settings()):
    """The smallest dose above zero that the instrument can write."""
    ticks = max(1, math.ceil(instrument.min / instrument.tick - 1e-10))
    return ticks * instrument.tick / dwell_per_dose(instrument, settings)


def solve_sparse(model, target, loss, penalty, rounds=4, steps=200, eps=0.1, weights=None, initial=None):
    """Reweighted L1. The first round uses the plain penalty, so `rounds=1` is the linear method."""
    dose, weight = initial, penalty
    for _ in range(rounds):
        dose = solve(model, target, loss, steps, weights=weights, dose_weight=weight, initial=dose)
        weight = penalty / (dose + eps)
    return dose


def writing_bounds(dose, instrument=v2.Instrument(), settings=v2.Settings(), share=0.5, cap=4.0):
    """Lowest and highest dose per pixel once it is fixed which points are written."""
    low = lowest_dose(instrument, settings)
    factor = dwell_per_dose(instrument, settings)
    high = math.floor(min(instrument.max, cap * factor) / instrument.tick + 1e-10) * instrument.tick / factor
    if low > high:
        raise ValueError(f"The lowest dose this instrument can write ({low:.2f}) is above the cap or its longest dwell ({high:.2f})")
    written = dose >= share * low
    written = written.to(dose.dtype)
    return low * written, high * written


def snap_to_instrument(model, target, loss, dose, instrument=v2.Instrument(), settings=v2.Settings(), steps=300, weights=None, share=0.5):
    """Keep the points above `share` of the lowest dose, and solve for their doses within the instrument's range."""
    bounds = writing_bounds(dose, instrument, settings, share, model.process.cap)
    return solve(model, target, loss, steps, weights=weights, initial=dose, bounds=bounds)


def checkerboard(model, target, loss, instrument=v2.Instrument(), settings=v2.Settings(), steps=600, penalty=0.0):
    """Simple control: write every second pixel only, so each one needs about twice the dose."""
    i = torch.arange(target.shape[-1], device=target.device)
    allowed = ((i[:, None] + i) % 2 == 0).to(target.dtype) * model.process.cap
    dose = solve(model, target, loss, steps, dose_weight=penalty, initial=2 * 1.6 * target, bounds=(torch.zeros_like(allowed), allowed))
    return snap_to_instrument(model, target, loss, dose, instrument, settings)


def merge_pairs(dose, cap=4.0):
    """Simple control: move the dose of every second column to its neighbour where that fits under the cap."""
    left, right = dose[..., 0::2], dose[..., 1::2]
    total = left + right
    fits = total <= cap
    out = torch.empty_like(dose)
    out[..., 0::2], out[..., 1::2] = torch.where(fits, total, left), torch.where(fits, 0.0, right)
    return out
