"""Design the calibration pattern by gradient descent.

A print of the pattern fixes each process parameter only up to an uncertainty,
given by the Fisher information. What matters is how far that uncertainty moves
the exposure of the targets we want to print. `exposure_error` is that expected
exposure error. It is a smooth function of the pattern, so the pattern can be
improved by gradient descent, through the instrument's rounding.

    uv run python src/pattern_design.py   # writes both patterns in configs/
"""
from pathlib import Path

import numpy as np
import torch

from calibration import NAMES, Calibrator, calibration_dose
from digital_twin import execute, execute_straight_through, v2
from network import random_layouts

ROOT = Path(__file__).resolve().parents[1]

PATTERN = ROOT / "configs" / "calibration_pattern.npy"
SLOW_PATTERN = ROOT / "configs" / "calibration_pattern_slow.npy"  # for a minimum dwell of 0.1 us


def sample_processes(n, generator, noise=0.05, dtype=torch.float32):
    """Processes to design for, in the fitting coordinates of Calibrator."""
    u = 2 * torch.rand(n, len(NAMES), generator=generator, device=generator.device, dtype=dtype) - 1
    at = lambda name: u[:, NAMES.index(name)]
    return torch.stack([(1 + 0.15 * at("gain")).log(), (1.125 + 0.275 * at("core")).log(), (0.18 + 0.05 * at("fraction")).log(), 2 + 2 * at("dx"), -1 + 2 * at("dy"),
                        torch.full_like(u[:, 0], noise).log(), 0.15 * at("astigmatism"), 1.5 * at("creep_x"), 1.5 * at("creep_y")], 1)


def sensitivity(x, generator):
    """How strongly each pair of parameters moves the exposure of a random target. Shape (n, 9, 9)."""
    target = random_layouts(len(x), generator, families=("lines", "dots", "rings")).to(x)
    model = Calibrator(2 * target, device=x.device, extended=True, dtype=x.dtype).model
    jacobian = []
    for i in range(x.shape[1]):
        direction = torch.zeros_like(x)
        direction[:, i] = 1.0
        jacobian.append(torch.func.jvp(lambda v: model(v)(2 * target), (x,), (direction,))[1].flatten(1))
    jacobian = torch.stack(jacobian, -1)
    return jacobian.mT @ jacobian / jacobian.shape[1]


def exposure_error(dose, x, weight):
    """Expected root-mean-square exposure error on new targets after calibrating with `dose`, for each process."""
    covariance = Calibrator(dose, device=x.device, extended=True, dtype=x.dtype).covariance(x)
    return (weight.to(covariance) * covariance.mT).sum((1, 2)).sqrt()


def design(start, steps=1500, batch=48, rate=0.05, seed=0, instrument=v2.Instrument()):
    """Improve a pattern. The result is a dose the instrument delivers exactly."""
    generator = torch.Generator(start.device).manual_seed(seed)
    logit = torch.logit((start / 4).clamp(0.02, 0.98)).requires_grad_()
    optimiser = torch.optim.Adam([logit], lr=rate)
    for step in range(steps):
        optimiser.param_groups[0]["lr"] = rate * (1 - step / steps) + 1e-3
        x = sample_processes(batch, generator)
        with torch.no_grad():
            weight = sensitivity(x, generator)
        optimiser.zero_grad()
        exposure_error(execute_straight_through(4 * torch.sigmoid(logit), instrument), x, weight).mean().backward()
        optimiser.step()
    return execute(4 * torch.sigmoid(logit).detach(), instrument).delivered


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = calibration_dose(device, torch.float32)
    generator = torch.Generator(device).manual_seed(99)
    x = sample_processes(256, generator)
    weight = sensitivity(x, generator)
    for path, instrument in ((PATTERN, v2.Instrument()), (SLOW_PATTERN, v2.Instrument(min=0.1))):
        better = design(start, instrument=instrument)
        for name, dose in (("hand-made", execute(start, instrument).delivered), ("designed", better)):
            error = exposure_error(dose, x, weight)
            print(f"{path.stem:26s}{name:10s} expected exposure error {error.mean():.4f}, worst process {error.max():.4f}", flush=True)
        path.parent.mkdir(exist_ok=True)
        np.save(path, better.double().cpu().numpy())


if __name__ == "__main__":
    main()
