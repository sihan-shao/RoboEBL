"""Writing sessions under a process nobody is told: table C of the first phase, with more ways for the sample to move.

A session is one unknown process, one calibration print, and then layouts written one after another. The
process has every effect at once, also effects the calibration does not model (blur shape, a mid-range tail,
correlated noise, another halo width). After the calibration the sample moves; how is the `drift` scenario:

    jump         once, by up to a pixel, before the first layout (table C)
    walk         that jump, then a small random step before every layout
    independent  a new jump of up to a pixel before every layout

Two more ways to move serve as probes of the mark reading, which was chosen on the three above:

    late         nothing moves until a layout in mid-session, then the sample jumps once
    ramp         a steady drift that reaches the size of the jump at the last layout

A planner gets prints, never `truths` or `path`.
"""
from dataclasses import replace

import numpy as np
import torch

from baseline import NOMINAL, geometry
from digital_twin import execute
from network import random_layouts
from problems import SLOW, Problem
from reality import Reality, truth

DRIFTS = ("jump", "walk", "independent")
EXTRA = ("late", "ramp")
WALK = 0.1  # the walk's step before every layout: its standard deviation per axis, in pixels
FAMILIES = ("lines", "dots", "rings", "bowtie")


def draw_truths(n, seed, stretch=1.0):
    """The processes, and each one's jump after the calibration as (dx, dy). The same draws as table C.
    `stretch` widens every range about its middle (the tail share and the jump from zero): 1.3 reaches
    outside what the calibration pattern was designed for. The noise level keeps its range."""
    u = np.random.default_rng(seed).random((n, 16))
    wide = (stretch - 1) / 2
    at = lambda i, low, high: (low - wide * (high - low)) + ((high + wide * (high - low)) - (low - wide * (high - low))) * u[:, i]
    columns = dict(gain=at(0, 0.85, 1.15), core=at(1, 0.85, 1.4), halo=at(2, 10, 17), fraction=at(3, 0.13, 0.25), dx=at(4, 0, 4), dy=at(5, -3, 1), noise=0.02 + (0.10 - 0.02) * u[:, 6],
                   noise_length=np.where(u[:, 7] < 0.5, 0.0, 3.0), shape=at(8, 1.4, 3.0), tail=stretch * 0.10 * u[:, 9], astigmatism=at(10, -0.15, 0.15))
    size, angle = stretch * 1.0 * u[:, 11], 2 * np.pi * u[:, 12]
    truths = [replace(truth(NOMINAL, creep=(at(13, -1.5, 1.5)[i], at(14, -1.5, 1.5)[i])), **{k: float(v[i]) for k, v in columns.items()}) for i in range(n)]
    return truths, np.array([[size[i] * np.cos(angle[i]), size[i] * np.sin(angle[i])] for i in range(n)])


def draw_path(kind, jumps, layouts, seed):
    """(processes, layouts, 2): how far the sample has moved since the calibration when each layout is written."""
    n = len(jumps)
    if kind in EXTRA:
        when = np.random.default_rng([seed, 10 + EXTRA.index(kind)]).integers(3, layouts, n)  # the layout before which a late jump happens
        share = (np.arange(layouts) >= when[:, None]) if kind == "late" else np.tile((np.arange(layouts) + 1) / layouts, (n, 1))
        return share[:, :, None] * jumps[:, None]
    rng = np.random.default_rng([seed, DRIFTS.index(kind)])
    if kind == "jump":
        return np.repeat(jumps[:, None], layouts, 1)
    if kind == "walk":
        steps = WALK * rng.standard_normal((n, layouts, 2))
        steps[:, 0] = jumps
        return steps.cumsum(1)
    size, angle = rng.random((n, layouts)), 2 * np.pi * rng.random((n, layouts))
    path = np.stack([size * np.cos(angle), size * np.sin(angle)], -1)
    path[:, 0] = jumps
    return path


def draw_layouts(n, first, last, cross_seed, device):
    """Every process gets its own layouts: `per` seeds of each official family, and `per` crosses. (processes, 5 per, 80, 80)"""
    per = (last - first) // n
    crosses = random_layouts(n * per, torch.Generator(device).manual_seed(cross_seed), families=("crosses",), rotate=False)
    targets, names = [], []
    for i in range(n):
        seeds = range(first + i * per, first + (i + 1) * per)
        own = [(f, s) for f in FAMILIES for s in seeds]
        targets.append(torch.cat([torch.as_tensor(np.stack([geometry(*c) for c in own]), device=device, dtype=torch.float32), crosses[i * per : (i + 1) * per]]))
        names.append(own + [("crosses", s) for s in seeds])
    return torch.stack(targets), names


class Sessions:
    """`processes` sessions. Layouts are written in the order they are stored; `shuffle` mixes the families
    in that order, so that no family is always written first."""

    def __init__(self, processes, process_seed, layout_seeds, drift="jump", device="cpu", shuffle=False, stretch=1.0):
        self.n, self.seed, self.device, self.drift = processes, process_seed, device, drift
        self.truths, jumps = draw_truths(processes, process_seed, stretch)
        self.targets, self.names = draw_layouts(processes, *layout_seeds, process_seed, device)
        if shuffle:
            rng = np.random.default_rng([process_seed, len(DRIFTS)])
            for i in range(processes):
                order = rng.permutation(self.targets.shape[1])
                self.targets[i], self.names[i] = self.targets[i, torch.as_tensor(order, device=device)], [self.names[i][k] for k in order]
        self.path = torch.from_numpy(draw_path(drift, jumps, self.targets.shape[1], process_seed))

    def random(self, purpose, i):
        return torch.Generator(self.device).manual_seed(self.seed + 1000 * purpose + i)

    def calibration_prints(self, dose):
        """What the calibration pattern prints in each session, before the sample moves: (processes, 80, 80)."""
        return torch.stack([Reality(t).develop(dose, self.random(1, i)) for i, t in enumerate(self.truths)])

    def develop(self, delivered, purpose):
        """Prints of delivered doses (processes, layouts, 80, 80), each layout where the sample is when it is
        written. `purpose` selects the random numbers: 2 for marks, 3 for layouts, as in table C."""
        out = []
        for i, (t, moves) in enumerate(zip(self.truths, self.path.tolist())):
            still = Reality(replace(t, noise=0.0))
            at = lambda move: Reality(replace(still.settings, dx=t.dx + move[0], dy=t.dy + move[1]))
            if all(move == moves[0] for move in moves):
                clean = at(moves[0]).exposure(delivered[i])
            else:
                clean = torch.stack([at(move).exposure(dose) for move, dose in zip(moves, delivered[i])])
            out.append(clean * (1 + t.noise * Reality(t)._field(clean, self.random(purpose, i))) >= 1)
        return torch.stack(out)

    def score(self, doses, where=None, marked=None):
        """IoU per layout after the slow instrument and the unknown process, and the instrument's run. Every
        method meets the same noise. `where` limits the pixels counted; `marked` are printed marks to count as errors."""
        run = execute(doses.double(), SLOW)  # 64-bit, because the random numbers depend on the precision
        printed, wanted = self.develop(run.delivered, 3), self.targets > 0
        if marked is not None:
            printed = printed | marked
        both, either = printed & wanted, printed | wanted
        if where is not None:
            both, either = both & where, either & where
        return both.sum((-2, -1)) / either.sum((-2, -1)).clamp(min=1), run

    def problem(self, process, noise):
        """A planning problem with one process per layout, from per-session values of shape (processes, 1)."""
        shape = self.targets.shape[:2]
        return Problem(self.targets.flatten(0, 1), {k: v.expand(shape).flatten() for k, v in process.items()}, noise.expand(shape).flatten(),
                       [name for own in self.names for name in own])
