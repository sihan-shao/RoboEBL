"""Batched dose optimisation for the losses in losses.py.

    minimise  sum_i w_i * loss((A D)_i, T_i) + dose_weight * sum_i D_i,   0 <= D <= cap

Sums run over the pixels of one layout, as in the official objective. Targets
have shape (..., height, width) and every layout is solved on its own. One step
costs one forward and one adjoint call, the same as a step of the official
Physics-35 solver.
"""
import math

import torch

from losses import DevelopmentMSE


def objective(model, target, loss, dose, weights=None, dose_weight=0.0):
    """Objective value for each layout."""
    value = loss.value(model(dose), target)
    if weights is not None:
        value = weights * value
    return (value + dose_weight * dose).sum((-2, -1))


def step_size(model, loss, weights=None):
    """A step that is always safe: one over a bound on the objective's curvature.

    The kernels sum to at most 1, so ||A|| <= gain. With pixel weights W,
    A^T W A is symmetric and has no negative entries, so its norm is at most
    its largest row sum. That is far tighter than max(w) * gain^2 when a few
    pixels carry large weights.
    """
    if weights is None and not getattr(model, "creeping", False):
        bound = model.process.gain**2
    else:  # drift that changes between rows can squeeze them together, so ||A|| <= gain no longer holds
        ones = torch.ones(model.core_rows.shape[-1], model.core_cols.shape[-1], device=model.core_rows.device, dtype=model.core_rows.dtype) if weights is None else torch.ones_like(weights)
        row_sums = model.adjoint((1 if weights is None else weights) * model(ones))
        bound = row_sums.amax((-2, -1), keepdim=True)
    return 1 / (loss.curvature * bound)


def _gradient(model, target, loss, dose, weights, dose_weight):
    slope = loss.gradient(model(dose), target)
    if weights is not None:
        slope = weights * slope
    return model.adjoint(slope) + dose_weight


def solve(model, target, loss, steps, weights=None, dose_weight=0.0, initial=None,
          accelerate=True, step_factor=1.0, callback=None, differentiable=False, bounds=None):
    """Return the dose after `steps` projected gradient steps.

    `accelerate` switches between FISTA and plain projected descent. FISTA
    converges much faster on the convex losses, but its objective may rise
    briefly and it has no guarantee for DevelopmentMSE. The default start is
    the official one, 1.6 * target. `callback(step, dose)` runs after each step.
    `dose_weight` may be a number or one value per pixel. `bounds` is a pair of
    lowest and highest doses per pixel, instead of 0 and cap everywhere.
    With `differentiable`, gradients flow through every step to the process, the
    target, the weights and the starting dose; memory then grows with `steps`.
    """
    with torch.set_grad_enabled(differentiable and torch.is_grad_enabled()):
        return _solve(model, target, loss, steps, weights, dose_weight, initial, accelerate, step_factor, callback, bounds)


def _solve(model, target, loss, steps, weights, dose_weight, initial, accelerate, step_factor, callback, bounds):
    low, high = (0, model.process.cap) if bounds is None else bounds
    rate = step_factor * step_size(model, loss, weights)
    dose = (1.6 * target if initial is None else initial).clamp(low, high)
    lookahead, momentum = dose, 1.0
    for step in range(1, steps + 1):
        new = (lookahead - rate * _gradient(model, target, loss, lookahead, weights, dose_weight)).clamp(low, high)
        if accelerate:
            next_momentum = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
            lookahead = new + (momentum - 1) / next_momentum * (new - dose)
            momentum = next_momentum
        else:
            lookahead = new
        dose = new
        if callback is not None:
            callback(step, dose)
    return dose


def solve_staged(model, target, sharpness, steps, weights=None, dose_weight=0.0, initial=None,
                 accelerate=True, step_factor=1.0, callback=None):
    """Development MSE with the soft threshold sharpened in four stages.

    Adapted from Eriksen et al., Microelectron. Eng. 199 (2018) 52-57, who
    double the sharpness after each stage. Here the last stage has the given
    sharpness, each stage restarts the solver, and the steps are shared out evenly. The
    paper also filters and projects the dose, which this does not do.
    """
    dose, done = initial, 0
    for stage in range(4):
        end = steps * (stage + 1) // 4
        report = None if callback is None else lambda step, d, offset=done: callback(offset + step, d)
        dose = solve(model, target, DevelopmentMSE(sharpness / 2 ** (3 - stage)), end - done, weights=weights,
                     dose_weight=dose_weight, initial=dose, accelerate=accelerate, step_factor=step_factor, callback=report)
        done = end
    return dose


@torch.no_grad()
def residual(model, target, loss, dose, weights=None, dose_weight=0.0, bounds=None):
    """Largest entry of D - clamp(D - gradient), per layout. Zero only at a stationary point.

    The step is 1 whatever the loss, so a loss that forces small solver steps
    does not look converged because of them.
    """
    gradient = _gradient(model, target, loss, dose, weights, dose_weight)
    low, high = (0, model.process.cap) if bounds is None else bounds
    return (dose - (dose - gradient).clamp(low, high)).abs().amax((-2, -1))
