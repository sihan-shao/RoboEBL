"""RoboEBL from a target to a dose the instrument can write.

    calibrate (calibration.py) -> plan (here) -> execute (digital_twin.py)

`plan` takes the fitted process and the fitted noise:

1. Sparse margin solution: a dose penalty that favours few written points.
2. Fix which points are written, within the instrument's dose range.
3. Maximise the expected IoU under the fitted noise, within that range.
"""
import torch

from digital_twin import v2
from losses import SquaredHinge
from process_model import ProcessModel
from robust_solver import solve_expected
from sparse_dose import solve_sparse, writing_bounds


def plan(process, target, noise=0.02, instrument=v2.Instrument(), settings=v2.Settings(), penalty=3e-4, margin=None,
         rounds=5, steps=600, polish=200, initial=None):
    """Doses for a batch of targets. `process` holds the arguments of ProcessModel, e.g. `Calibrator.process(fit.mean)`.

    The margin of the first stage follows the noise: two standard deviations, between 0.05 and 0.2.
    """
    model = ProcessModel(**process)
    if margin is None:
        margin = (2 * torch.as_tensor(noise, dtype=target.dtype, device=target.device)).clamp(0.05, 0.2)
        margin = margin[..., None, None] if margin.ndim else margin
    dose = solve_sparse(model, target, SquaredHinge(margin), penalty, rounds=rounds, steps=steps, initial=initial)
    bounds = writing_bounds(dose, instrument, settings, cap=model.process.cap)
    return solve_expected(model, target, noise, steps=polish, initial=dose, bounds=bounds)
