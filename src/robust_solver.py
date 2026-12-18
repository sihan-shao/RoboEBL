"""Plan for the score we expect, given the noise and what is uncertain about the process.

With relative exposure noise s, a pixel with exposure E prints with probability
Phi((E - 1) / (s E)). The expected score is close to the ratio of the expected
overlap to the expected union:

    sum(T p) / (sum(T) + sum((1 - T) p))

This takes the place of a hand-picked margin. Every pixel gets as much safety
as the measured noise calls for, weighted by what it is worth to the score. The
problem is not convex, so the solver starts from a margin solution, which is.

Several possible processes are handled by giving the model an extra leading
axis. Their expected scores are averaged.
"""
import torch

from losses import SquaredHinge
from margin_solver import solve
from process_model import ProcessModel

LEAST_NOISE = 0.02  # planning for less noise than this leaves the optimiser almost no gradient


def print_probability(exposure, noise):
    """`noise` is a number, or has one value per layout."""
    if torch.is_tensor(noise) and noise.ndim:
        noise = noise[..., None, None]
    exposure = exposure.clamp(min=1e-3)
    return torch.special.ndtr((exposure - 1) / (noise * exposure))


def expected_iou(exposure, target, noise):
    p = print_probability(exposure, noise)
    return (p * target).sum((-2, -1)) / (target + (1 - target) * p).sum((-2, -1)).clamp(min=1e-9)


def _average(model, dims):
    """The process averaged over the extra leading axis. Parameters without that axis are kept."""
    return ProcessModel(**{k: v.mean(0) if v.ndim > dims else v for k, v in model.settings.items()})


def solve_expected(model, target, noise, steps=200, initial=None, rate=0.03, margin=0.2, bounds=None):
    """Projected Adam on the expected IoU. `bounds` is a pair of lowest and highest doses per pixel.

    To average over K processes, give every uncertain parameter the shape (K, 1)
    or (K, layouts). A plain (K,) means one process per layout.
    """
    noise = torch.as_tensor(noise, dtype=target.dtype, device=target.device).clamp(min=LEAST_NOISE)
    if initial is None:
        initial = solve(_average(model, target.ndim - 2), target, SquaredHinge(margin), steps)
    low, high = (0, model.process.cap) if bounds is None else bounds
    dose = initial.detach().clamp(low, high).requires_grad_()
    optimiser = torch.optim.Adam([dose], lr=rate)
    for step in range(steps):
        optimiser.param_groups[0]["lr"] = rate * (1 - step / steps)
        score = expected_iou(model(dose), target, noise)
        loss = -score.sum() if score.ndim == target.ndim - 2 else -score.mean(0).sum()
        (dose.grad,) = torch.autograd.grad(loss, dose)
        optimiser.step()
        with torch.no_grad():
            dose.clamp_(low, high)
    return dose.detach()
