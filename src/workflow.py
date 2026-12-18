"""A writing session under an unknown process, step by step: calibrate once, then align and plan every layout.

    calibrate   one print of the calibration pattern -> the process and the noise. A network may propose the
                process (calibration_network); Newton steps on the print's likelihood refine it, and the coarse
                grid checks the proposal.
    Marks       one mark dose per session, moved to where each layout has room; reading the marks of the
                session together says where the sample is when a layout is written.
    planning    route.run_network on sessions.problem(marks.aligned(shift), noise): the planner network proposes
                the points to write and a short physics re-solve refines them.

Every step works on many sessions at once: values per session have shape (sessions, 1).
"""
from dataclasses import dataclass

import torch

import alignment
from calibration import NAMES
from digital_twin import execute

HALF = 6  # the surroundings of a mark that belong to it: 13 x 13 pixels around its dot


@dataclass
class Calibration:
    process: dict  # the arguments of ProcessModel, each (sessions, 1)
    noise: torch.Tensor  # (sessions, 1)
    steps: torch.Tensor  # Newton steps each fit took
    trusted: torch.Tensor  # which proposals the coarse grid agreed with; None without a proposer
    mean: torch.Tensor  # the fits in the calibrator's own coordinates, (sessions, 9)


@torch.no_grad()
def calibrate(calibrator, prints, proposer=None, steps=30, tolerance=1e-2):
    """Fit every session's process to its calibration print. `proposer` maps prints to fitting coordinates.

    A proposal the coarse grid agrees with is the start of the fit. If the fit from it does not converge, or
    ends worse than the grid's own start was, the fit is run again from the grid and the proposal counts as
    not trusted."""
    grid = calibrator.start(prints)
    start, trusted = (grid, None) if proposer is None else calibrator.choose_start(prints, proposer(prints), grid=grid)
    fits = []
    for i in range(len(prints)):  # a session calibrates on its own
        one = prints[i : i + 1]
        fit, taken = calibrator.refine(one, start[i : i + 1], steps, tolerance)
        if trusted is not None and trusted[i] and (taken >= steps or calibrator.negative_log_posterior(fit.mean, one) > calibrator.negative_log_posterior(grid[i : i + 1], one)):
            again, more = calibrator.refine(one, grid[i : i + 1], steps, tolerance)
            fit, taken, trusted[i] = again, taken + more, False
        fits.append((fit, taken))
    mean = torch.cat([fit.mean for fit, _ in fits])
    process = {k: v.float()[:, None] for k, v in calibrator.process(mean).items()}
    return Calibration(process, mean[:, NAMES.index("noise")].exp().float()[:, None], torch.tensor([taken for _, taken in fits]), trusted, mean)


class Marks:
    """The marks of sessions with a known process: `dose` (sessions, layouts, 80, 80) is what to write before
    each layout, `around` the pixels set aside for each mark."""

    def __init__(self, process, noise, targets, instrument, size=16):
        self.process, self.noise, self.instrument = process, noise, instrument
        parts = [alignment.session_marks(*part, instrument=instrument) for part in self._parts(size, process, targets)]
        self.dose, self.positions, template = (torch.cat([part[k] for part in parts]) for k in range(3))
        self.template = execute(template.double(), instrument).delivered.to(template.dtype)  # what the instrument writes of it
        i = torch.arange(targets.shape[-1], device=targets.device)
        near = lambda k: (i - self.positions[..., k, None]).abs() <= HALF
        self.around = near(0)[..., :, None] & near(1)[..., None, :]
        self.size = size

    @staticmethod
    def _parts(size, *arguments):
        cut = lambda a, i: {k: v[i : i + size] for k, v in a.items()} if isinstance(a, dict) else a[i : i + size]
        return [[cut(a, i) for a in arguments] for i in range(0, len(arguments[-1]), size)]

    @torch.no_grad()
    def read(self, printed, **filters):
        """The extra (dx, dy) at every layout, from the prints of the marks written so far: (sessions, layouts, 2)."""
        evidence = torch.cat([alignment.session_evidence(alignment.read_table(template, process, noise), seen, positions, process)
                              for template, process, noise, seen, positions in self._parts(self.size, self.template, self.process, self.noise, printed, self.positions)])
        shifts = alignment.shift_grid(evidence)
        return alignment.track(evidence, shifts, alignment.jump_prior(shifts), **filters)

    def aligned(self, shift):
        """The process of every layout once the sample's move is known: (sessions, layouts) for the drift."""
        return alignment.add_shift(self.process, shift)
