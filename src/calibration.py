"""Estimate the process from one print of a known test pattern.

The print is binary: a pixel shows only whether its exposure reached 1. With
relative exposure noise s, a pixel with predicted exposure E prints with
probability Phi((E - 1) / (s E)). We maximise that likelihood over gain, core
blur, backscatter share, drift and s, with weak priors around the nominal
process. A coarse grid supplies the start, so periodic lookalikes are ruled out
before the fine fit. The curvature at the optimum gives the uncertainty.

The halo width is kept at its nominal value: over 40 nm its effect is nearly
the same as that of the backscatter share.
"""
import math
from dataclasses import dataclass

import torch

from baseline import NOMINAL
from digital_twin import execute
from process_model import ProcessModel, parameters

# Fitted in this order. Gain, core, fraction and noise are fitted as logarithms.
NAMES = ("gain", "core", "fraction", "dx", "dy", "noise", "astigmatism", "creep_x", "creep_y")
LOG = (True, True, True, False, False, True, False, False, False)
PRIOR_SPREAD = (0.2, 0.3, 0.3, 3.0, 3.0, 1.0, 0.1, 1.0, 1.0)
BASIC = 6  # the first six are always fitted, the rest only by the extended fit
NOISE_GUESS = 0.05


def calibration_dose(device="cpu", dtype=torch.float64):
    """The test pattern.

    Dose ramps: where they start to print gives the gain. Each ramp row is
    offset by a fraction of a step, like a vernier scale. Lines of growing
    width: which of them print, and how wide, gives the blur. The pads are large
    and the lines are not, which separates backscatter from gain. Nothing
    repeats and nothing is symmetric, so the drift is unambiguous.
    """
    d = torch.zeros(80, 80, device=device, dtype=dtype)
    across, down = torch.arange(36, device=device, dtype=dtype), torch.arange(32, device=device, dtype=dtype)
    d[10:26, 8:44] = 0.6 + 0.04 * (across + torch.arange(16, device=device, dtype=dtype)[:, None] / 16)
    d[8:40, 50:66] = 0.6 + 0.045 * (down[:, None] + torch.arange(16, device=device, dtype=dtype) / 16)
    left = 8
    for width in (1, 2, 3, 4, 6):
        d[34:70, left : left + width] = 3.0
        left += width + 5
    for i, width in enumerate((2, 3, 5)):
        d[46 + 9 * i : 46 + 9 * i + width, 52:74] = 3.0
    return d


@dataclass(frozen=True)
class Fit:
    """Estimates for a batch of prints. `mean` and `covariance` are in fitting coordinates."""

    mean: torch.Tensor
    covariance: torch.Tensor

    @property
    def best(self):
        return _physical(self.mean)

    def sample(self, n, generator=None):
        """Draw plausible processes, shape (batch, n) per parameter."""
        noise = torch.randn(*self.mean.shape[:1], n, self.mean.shape[1], generator=generator, device=self.mean.device, dtype=self.mean.dtype)
        root = torch.linalg.cholesky(self.covariance)
        return _physical(self.mean[:, None] + noise @ root.mT)


def _physical(x):
    return {name: (x[..., i].exp() if LOG[i] else x[..., i]) for i, name in enumerate(NAMES[: x.shape[-1]])}


class Calibrator:
    """Fits processes to prints of `dose`, which must be the dose the instrument delivered.

    `extended` also fits astigmatism and drift that creeps while the pattern is written.
    `misread` is the chance that a pixel of the print is read wrongly. Without it, a
    few wrong pixels far from any edge look impossible and can spoil the fit.
    """

    def __init__(self, dose=None, nominal=NOMINAL, device="cpu", extended=False, dtype=torch.float64, misread=0.0):
        self.misread = misread
        self.dose = (execute(calibration_dose()).delivered if dose is None else dose).to(device, dtype)
        base = parameters(nominal, device, dtype)
        self.halo = base["halo"]
        self.centre = torch.stack([base["gain"].log(), base["core"].log(), base["fraction"].log(), base["dx"], base["dy"],
                                   torch.tensor(NOISE_GUESS, device=device, dtype=dtype).log()])
        count = len(NAMES) if extended else BASIC
        self.centre = torch.cat([self.centre, self.centre.new_zeros(count - BASIC)])
        self.spread = torch.tensor(PRIOR_SPREAD[:count], device=device, dtype=dtype)
        self.prints = None  # the starting grid is built by the first fit

    def process(self, x):
        """Fitting coordinates as arguments for ProcessModel."""
        p = _physical(x)
        return {"halo": self.halo.expand_as(p["gain"])} | {k: v for k, v in p.items() if k != "noise"}

    def model(self, x):
        return ProcessModel(**self.process(x), cut=False)

    def covariance(self, x):
        """Uncertainty of a fit to one print, if the true process is x. Differentiable in the pattern."""
        return torch.linalg.inv(self._newton_terms(x, torch.ones_like(self.dose).expand(len(x), 80, 80))[1].double())

    def negative_log_posterior(self, x, printed):
        """One value per print. `printed` has shape (batch, height, width), as booleans or as print probabilities.

        Infinite outside the physical range, so that no fit steps there: an astigmatism beyond 1 is a negative
        blur width. This model would still give a number for it (it takes the widths squared), but ProcessModel
        as the planners use it gives none."""
        z, printed = self._score(x), printed.to(x.dtype)
        if self.misread:
            shown = self.misread + (1 - 2 * self.misread) * torch.special.ndtr(z)
            likelihood = (printed * shown.log() + (1 - printed) * (1 - shown).log()).sum((-2, -1))
        else:
            likelihood = (printed * torch.special.log_ndtr(z) + (1 - printed) * torch.special.log_ndtr(-z)).sum((-2, -1))
        value = -likelihood + 0.5 * (((x - self.centre) / self.spread) ** 2).sum(-1)
        at = NAMES.index("astigmatism")
        return value if x.shape[-1] <= at else torch.where(x[..., at].abs() < 1, value, torch.full_like(value, float("inf")))

    def _score(self, x):
        """Distance of every pixel from the print threshold, in units of the noise."""
        exposure = self.model(x)(self.dose).clamp(min=1e-3)
        return (exposure - 1) / (x[..., NAMES.index("noise")].exp()[..., None, None] * exposure)

    def _newton_terms(self, x, printed):
        """Gradient and expected curvature (Fisher information) of the negative log posterior."""
        # Prints are independent, so one direction covers the whole batch. For a single print all directions
        # run together, which is nearly twice as fast; for a large batch one at a time, to limit the memory.
        directions = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
        together = max(1, min(len(directions), 64 // len(x)))
        z, change = torch.func.vmap(lambda d: torch.func.jvp(self._score, (x,), (d.expand_as(x),)), chunk_size=together)(directions)
        jacobian, z, printed = change.flatten(2).movedim(0, -1), z[0].flatten(1), printed.flatten(1).to(x.dtype)
        log_density, log_print, log_blank = -0.5 * z**2 - 0.5 * math.log(2 * math.pi), torch.special.log_ndtr(z), torch.special.log_ndtr(-z)
        slope = (1 - printed) * (log_density - log_blank).exp() - printed * (log_density - log_print).exp()
        weight = (2 * log_density - log_print - log_blank).exp()
        if self.misread:
            shown, density = self.misread + (1 - 2 * self.misread) * torch.special.ndtr(z), (1 - 2 * self.misread) * log_density.exp()
            slope = (1 - printed) * density / (1 - shown) - printed * density / shown
            weight = density**2 / (shown * (1 - shown))
        gradient = (jacobian.mT @ slope[..., None])[..., 0] + (x - self.centre) / self.spread**2
        return gradient, jacobian.mT @ (weight[..., None] * jacobian) + torch.diag(1 / self.spread**2)

    def _grid(self):
        """Predicted prints on a coarse grid of processes."""
        like = dict(device=self.centre.device, dtype=self.centre.dtype)
        axes = (self.centre[0] + torch.arange(0.75, 1.3, 0.05, **like).log(), self.centre[1] + torch.arange(0.64, 1.5, 0.135, **like).log(), self.centre[2:3],
                self.centre[3] + torch.arange(-4, 5, **like), self.centre[4] + torch.arange(-4, 5, **like), *self.centre[5:, None])
        self.starts = torch.cartesian_prod(*axes)
        with torch.no_grad():
            # The extra effects are zero on the grid, so the basic model is enough and far cheaper.
            self.prints = torch.cat([self.model(chunk[:, :BASIC])(self.dose) >= 1 for chunk in self.starts.split(1024)]).flatten(1).float()

    def fit(self, printed, steps=30, differentiable=False):
        """Damped Newton steps (Fisher scoring) from the best process on the grid.

        With `differentiable`, gradients flow to the print and to the test
        pattern. They come from the optimality condition, so the cost does not
        depend on `steps`. The print should then be probabilities, not booleans.
        """
        with torch.no_grad():
            if self.prints is None:
                self._grid()
            fit = self._fit(printed, steps)
        if not differentiable:
            return fit
        x = fit.mean.clone().requires_grad_()
        (gradient,) = torch.autograd.grad(self.negative_log_posterior(x, printed).sum(), x, create_graph=True)
        rows = [torch.autograd.grad(gradient[:, i].sum(), x, retain_graph=True)[0] for i in range(x.shape[1])]
        # The value stays at the fit. Only the gradient comes from this expression.
        return Fit(x.detach() - torch.linalg.solve(torch.stack(rows, 1), gradient - gradient.detach()), fit.covariance)

    @torch.no_grad()
    def start(self, printed):
        """The process on the coarse grid whose predicted print disagrees least with each print."""
        if self.prints is None:
            self._grid()
        seen = (printed.flatten(1) > 0.5).float()
        disagreement = self.prints.sum(1)[None] + seen.sum(1)[:, None] - 2 * seen @ self.prints.T
        return self.starts[disagreement.argmin(1)]

    def choose_start(self, printed, proposal, reach=(0.15, 0.35, 1.5), bounds=3.0, grid=None):
        """Where a fit starts when something else, e.g. calibration_network, proposes the process: the proposal
        (fitting coordinates) where the coarse grid agrees with it, the grid's own start (`grid`, looked up here
        unless given) elsewhere. The grid cannot tell a good proposal from a better one, but it does tell when
        a proposal lies in another basin. `reach` is how far apart the two may be in log gain, log core width
        and drift (pixels). The grid says nothing about the other coordinates, so every coordinate must also be
        a number within `bounds` prior spreads of the prior's centre. Returns the starts and which proposals
        were trusted."""
        grid, at = self.start(printed) if grid is None else grid, NAMES.index
        proposal = proposal.to(grid)
        # the grid has a steady drift only: a creeping drift looks to it like the drift at mid-field
        middle = lambda drift, creep: proposal[:, at(drift)] + (proposal[:, at(creep)] / 2 if proposal.shape[1] > at(creep) else 0)
        apart = torch.stack([(proposal[:, at("gain")] - grid[:, at("gain")]).abs() / reach[0], (proposal[:, at("core")] - grid[:, at("core")]).abs() / reach[1],
                             (middle("dx", "creep_x") - grid[:, at("dx")]).abs() / reach[2], (middle("dy", "creep_y") - grid[:, at("dy")]).abs() / reach[2]], 1)
        trusted = (apart <= 1).all(1) & ((proposal - self.centre).abs() <= bounds * self.spread).all(1)  # a comparison with NaN is false
        return torch.where(trusted[:, None], proposal, grid), trusted

    @torch.no_grad()
    def refine(self, printed, start, steps=30, tolerance=1e-2):
        """Damped Newton steps (Fisher scoring) from `start`, until a full step would gain less than `tolerance`
        on every print or `steps` are used up. Returns the Fit and the number of steps taken. `fit` is the same
        iteration from the grid's start with a fixed number of steps."""
        x = start.clone()
        value = self.negative_log_posterior(x, printed)
        damping, terms = torch.full_like(value, 1e-2), None
        for taken in range(steps + 1):
            gradient, curvature = terms = self._newton_terms(x, printed) if terms is None else terms
            within_reach = 0.5 * (gradient * torch.linalg.solve(curvature, gradient)).sum(-1)  # what a full step would gain on a parabola
            if taken == steps or (within_reach < tolerance).all():
                break
            damped = curvature + torch.diag_embed(damping[:, None] * curvature.diagonal(dim1=1, dim2=2))
            proposal = x - torch.linalg.solve(damped, gradient)
            new = self.negative_log_posterior(proposal, printed)
            better = new < value
            x, value = torch.where(better[:, None], proposal, x), torch.where(better, new, value)
            damping = torch.where(better, damping / 5, damping * 5).clamp(1e-8, 1e8)
            terms = None if better.any() else terms  # nothing moved: the gradient and curvature are still right
        return Fit(x, torch.linalg.inv(curvature)), taken

    def _fit(self, printed, steps):
        x = self.start(printed)
        value = self.negative_log_posterior(x, printed)
        damping = torch.full_like(value, 1e-2)
        for _ in range(steps):
            gradient, curvature = self._newton_terms(x, printed)
            damped = curvature + torch.diag_embed(damping[:, None] * curvature.diagonal(dim1=1, dim2=2))
            proposal = x - torch.linalg.solve(damped, gradient)
            new = self.negative_log_posterior(proposal, printed)
            better = new < value
            x, value = torch.where(better[:, None], proposal, x), torch.where(better, new, value)
            damping = torch.where(better, damping / 5, damping * 5).clamp(1e-8, 1e8)
        return Fit(x, torch.linalg.inv(self._newton_terms(x, printed)[1]))
