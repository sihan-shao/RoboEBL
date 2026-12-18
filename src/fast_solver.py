"""The physics pipeline (sparse_dose, robust_solver, pipeline) compiled: the same arithmetic, checked against it in tests.

Every fast-planning method, physics-only or network-based, runs on these
functions, so all of them get the same engineering.

    fista          projected FISTA on the squared hinge, with a dose penalty and per-pixel bounds
    sparse         reweighted L1 rounds (sparse_dose.solve_sparse)
    polish         projected Adam on the expected IoU with an analytic gradient (robust_solver.solve_expected)
    refine         fix the written points, then polish their doses
    plan           sparse, then refine (pipeline.plan for the slow instrument)
    resolve        the fast route's re-solve: sparse whose first weights come from a proposal, then refine
    soft_start     a network's output as the start and the first weights of resolve
    shifted_start  the cheapest physics-aware start for plan

For a ProcessModel (drift that creeps while writing included), one process per layout, the slow instrument,
and callers that have switched gradients off. Set COMPILE = False for plain PyTorch: no compiler needed, a few
times slower.
"""
import functools
import math

import torch

from problems import HIGH, LOW
from process_model import shifted_blur
from robust_solver import LEAST_NOISE

COMPILE = True  # read at every call
EPS = 0.1  # the floor of the reweighting: a point at dose d costs penalty / (d + EPS) in the next round


@functools.cache
def _compiled(step):
    """Compiled on first use, so importing this module does not load the compiler."""
    torch._dynamo.config.recompile_limit = 64  # one graph per batch size and margin shape
    return torch.compile(step, dynamic=False)


def _like(value, target):
    return torch.as_tensor(value, dtype=target.dtype, device=target.device)


def noise_margin(noise, target):
    """The hinge margin for a noise level: two sigma, between 0.05 and 0.2 (as pipeline.plan)."""
    margin = (2 * _like(noise, target)).clamp(0.05, 0.2)
    return margin[..., None, None] if margin.ndim else margin


def _creeps(core_rows, core_cols):
    """Drift that creeps while writing: one column blur per written row, so the core's columns have one axis more."""
    return core_cols.ndim > core_rows.ndim


def _forward(k, dose):
    core_rows, core_cols, halo_rows, halo_cols, gain, fraction = k
    if _creeps(core_rows, core_cols):
        return gain * ((1 - fraction) * (core_rows @ torch.einsum("...rij,...rj->...ri", core_cols, dose)) + fraction * (halo_rows @ dose @ halo_cols.mT))
    return gain * ((1 - fraction) * (core_rows @ dose @ core_cols.mT) + fraction * (halo_rows @ dose @ halo_cols.mT))


def _adjoint(k, signal):
    core_rows, core_cols, halo_rows, halo_cols, gain, fraction = k
    if _creeps(core_rows, core_cols):
        return gain * ((1 - fraction) * torch.einsum("...rji,...rj->...ri", core_cols, core_rows.mT @ signal) + fraction * (halo_rows.mT @ signal @ halo_cols))
    return gain * ((1 - fraction) * (core_rows.mT @ signal @ core_cols) + fraction * (halo_rows.mT @ signal @ halo_cols))


def kernels(model):
    return (model.core_rows, model.core_cols, model.halo_rows, model.halo_cols, model.process.gain, model.fraction)


def _rate(model, k, target):
    """A step that is always safe (margin_solver.step_size). Creeping drift can squeeze written rows together,
    so the blur's norm may exceed the gain; its largest row sum bounds it."""
    if not model.creeping:
        return _like(1.0 / (2.0 * model.process.gain.square()), target)
    return 1.0 / (2.0 * _adjoint(k, _forward(k, torch.ones_like(target))).amax((-2, -1), keepdim=True))


def _hinge_gradient(k, target, dose, margin, dose_weight):
    sign = 2 * target - 1
    shortfall = (margin - sign * (_forward(k, dose) - 1)).clamp(min=0)
    return _adjoint(k, -2 * sign * shortfall) + dose_weight


def _fista_step(k, target, dose, lookahead, coefficient, rate, margin, dose_weight, low, high):
    new = (lookahead - rate * _hinge_gradient(k, target, lookahead, margin, dose_weight)).clamp(low, high)
    return new, new + coefficient * (new - dose)


def _momentum(steps):
    out, m = [], 1.0
    for _ in range(steps):
        n = (1 + math.sqrt(1 + 4 * m * m)) / 2
        out.append((m - 1) / n)
        m = n
    return out


def fista(model, target, steps, initial=None, margin=0.05, dose_weight=0.0, low=0.0, high=None):
    """margin_solver.solve with SquaredHinge(margin), FISTA, no pixel weights."""
    k = kernels(model)
    high = model.process.cap if high is None else high
    low, high, margin, dose_weight = _like(low, target), _like(high, target), _like(margin, target), _like(dose_weight, target)
    rate = _rate(model, k, target)
    dose = (1.6 * target if initial is None else initial).clamp(low, high)
    lookahead = dose.clone()  # two names for one tensor would force a recompile
    step = _compiled(_fista_step) if COMPILE else _fista_step
    for c in _momentum(steps):
        new, lookahead = step(k, target, dose, lookahead, _like(c, target), rate, margin, dose_weight, low, high)
        dose = new
    return dose


def sparse(model, target, penalty, rounds, steps, margin=0.05, initial=None, first_weight=None):
    """sparse_dose.solve_sparse. `first_weight` (per pixel) replaces the uniform penalty of the first round."""
    dose, weight = initial, penalty if first_weight is None else first_weight
    for _ in range(rounds):
        dose = fista(model, target, steps, initial=dose, margin=margin, dose_weight=weight)
        weight = penalty / (dose + EPS)
    return dose


def snap_bounds(dose):
    """Lowest and highest dose per pixel once the written points are fixed: a point is written if its dose
    is at least half the lowest dose the instrument writes (sparse_dose.writing_bounds)."""
    w = (dose >= 0.5 * LOW).to(dose.dtype)
    return LOW * w, HIGH * w


def _expected_gradient(k, target, dose, noise):
    exposure = _forward(k, dose)
    e = exposure.clamp(min=1e-3)
    z = (e - 1) / (noise * e)
    p = torch.special.ndtr(z)
    overlap = (target * p).sum((-2, -1), keepdim=True)
    union = (target + (1 - target) * p).sum((-2, -1), keepdim=True).clamp(min=1e-9)
    d_p = target / union - overlap * (1 - target) / union.square()
    d_e = d_p * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) / (noise * e * e) * (exposure > 1e-3)
    return -_adjoint(k, d_e)  # gradient of the loss, minus the expected IoU


def _adam_step(k, target, dose, noise, m, v, lr, t, low, high):
    g = _expected_gradient(k, target, dose, noise)
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    update = lr * (m / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
    return (dose - update).clamp(low, high), m, v


def polish(model, target, noise, steps, initial, low, high, rate=0.03):  # noqa: PLR0913
    """robust_solver.solve_expected: projected Adam on the expected IoU, learning rate falling to zero."""
    k = kernels(model)
    noise = _like(noise, target).clamp(min=LEAST_NOISE)
    noise = noise[..., None, None] if noise.ndim else noise
    dose = initial.clamp(low, high)
    m, v = torch.zeros_like(dose), torch.zeros_like(dose)
    step = _compiled(_adam_step) if COMPILE else _adam_step
    for i in range(steps):
        dose, m, v = step(k, target, dose, noise, m, v, _like(rate * (1 - i / steps), target), _like(float(i + 1), target), low, high)
    return dose


def refine(model, target, dose, steps, noise, rate=0.03):
    """Fix the written points and polish their doses for the expected IoU: the last stage of every method."""
    low, high = snap_bounds(dose)
    return polish(model, target, noise, steps, dose, low, high, rate=rate)


def plan(model, target, noise, rounds=5, steps=600, final=200, penalty=3e-4, initial=None, rate=0.03):
    """pipeline.plan for the slow instrument: reweighted rounds, then fix the points and polish."""
    dose = sparse(model, target, penalty, rounds, steps, margin=noise_margin(noise, target), initial=initial)
    return refine(model, target, dose, final, noise, rate=rate)


def resolve(model, target, noise, dose, rounds, steps, final, penalty=3e-4, first_seed=None, rate=0.03):
    """A short re-solve that may move written points. The weights of the first round come from the proposal
    `dose`, so it is kept unless the physics disagrees; or from `first_seed`, the network's write probability
    x its dose everywhere, so uncertain points are cheap to add or drop. Then fix the points and polish."""
    seed = dose if first_seed is None else first_seed
    dose = sparse(model, target, penalty, rounds, steps, margin=noise_margin(noise, target), initial=dose, first_weight=penalty / (seed + EPS))
    return refine(model, target, dose, final, noise, rate=rate)


def soft_start(logit, dose, cut=0.15, shift=math.log(2), temperature=0.5):
    """Start from write probability x dose instead of a thresholded proposal.
    The shift undoes the training's miss weight of 2; points below `cut` start at zero.
    Returns the start and the first-round weight seed: sigmoid(temperature x logit) x dose
    (unshifted and softened, so uncertain points stay cheap to keep)."""
    p = torch.sigmoid(logit - shift)
    return torch.where(p > cut, p * dose, torch.zeros_like(dose)), torch.sigmoid(temperature * logit) * dose


def shifted_start(process, target):
    """1.6 x the target moved against the drift: the cheapest physics-aware start."""
    return 1.6 * shifted_blur(target, process, torch.full_like(process["core"], 0.6)).clamp(0, 1)
