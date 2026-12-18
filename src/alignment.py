"""Measure drift that happened after the calibration, with one small mark per target.

Calibration cannot know how the sample moves afterwards, and one pixel of
unknown drift costs a third of the score. So a dot of about 13 pixels is
printed at the emptiest place of each target and read before the target is
written. The process is known from the calibration, so only the extra shift is
unknown. It is estimated on a grid, with a prior that allows for two cases:
nothing moved, or the sample moved by a pixel or so.

On a real instrument the marks would already be on the sample and be scanned,
because resist cannot be developed halfway through. Here the print of the mark
stands in for that scan.

Within a writing session two things are shared, and `track` and `session_marks`
use them. The sample rarely jumps between two layouts, so the marks printed so
far say where it is now: `track` adds their evidence up. And the process is the
same for every layout, so one mark dose is solved per session and moved to
where each layout has room for it.
"""
import math

import torch

from digital_twin import v2
from losses import SquaredHinge
from margin_solver import solve
from process_model import ProcessModel, mid_field_drift  # noqa: F401  (callers import it from here)
from sparse_dose import snap_to_instrument

RADIUS = 2.1  # of the printed dot, in pixels
WINDOW = 32  # pixels around a mark that are compared
EDGE = 5  # marks stay this far inside the field
REACH, STEP = 3.6, 0.2  # largest shift searched, and the grid step, in pixels
CENTRE = 40  # where a session's mark template is solved


def mark_positions(targets, allowed=None):
    """(row, column) of the point farthest from the target, for each target: (..., 2). `allowed` (the targets'
    shape, booleans) narrows the places a mark may go."""
    n = targets.shape[-1]
    grid = torch.cartesian_prod(*[torch.arange(n, device=targets.device)] * 2).float()
    inside = ((grid >= EDGE) & (grid <= n - 1 - EDGE)).all(1)
    wanted = targets.flatten(-2).flatten(0, -2) > 0
    places = inside.expand(len(wanted), -1) if allowed is None else inside & allowed.flatten(-2).flatten(0, -2)
    out = []
    for target, free in zip(wanted, places):
        distance = torch.cdist(grid[free], grid[target]).amin(1) if target.any() else torch.ones(int(free.sum()), device=targets.device)
        out.append(grid[free][distance.argmax()])
    return torch.stack(out).long().unflatten(0, targets.shape[:-2])


def _dots(rows, cols, n):
    i = torch.arange(n, device=rows.device)
    return (torch.hypot((i - rows[..., None])[..., :, None], (i - cols[..., None])[..., None, :]) <= RADIUS).to(rows.dtype)


def _solve_marks(process, dots, steps, instrument):
    model, loss = ProcessModel(**process), SquaredHinge(0.2)
    return snap_to_instrument(model, dots, loss, solve(model, dots, loss, steps), instrument, steps=steps)


def marks(process, targets, steps=100, instrument=v2.Instrument()):
    """Doses that print one dot per target: (processes, targets, 80, 80).

    `targets` are shared by all processes, or have their own leading process axis.
    """
    dots = _dots(*mark_positions(targets).to(targets.dtype).unbind(-1), targets.shape[-1])
    if dots.ndim == 3:
        dots = dots.expand(len(process["gain"]), *dots.shape)
    return _solve_marks(process, dots, steps, instrument)


def session_marks(process, targets, steps=100, instrument=v2.Instrument(), template=None):
    """Mark doses from one solve per session: (processes, targets, 80, 80); where each dot is meant to print,
    (processes, targets, 2) as (row, column); and the template they are copies of, (processes, 80, 80), which
    is solved here unless it is given.

    The dose for a dot in the middle of the field is solved once per process and moved by whole pixels to the
    place farthest from each target, among the places where the whole dose still lies in the field (with a
    large drift the dose sits several pixels from its dot). If the drift creeps, a dot written in another row
    prints up to a pixel from where it was meant to; the reader predicts the print from the moved dose, so that
    is not an error.
    """
    n, count = targets.shape[-1], len(process["gain"])
    middle = torch.full((count, 1), float(CENTRE), device=targets.device, dtype=targets.dtype)
    if template is None:
        template = _solve_marks(process, _dots(middle, middle, n), steps, instrument)[:, 0]
    i = torch.arange(n, device=targets.device)
    ok = []  # per axis, the dot positions for which the moved dose stays inside: (processes, n)
    for used in (template.sum(-1) > 0, template.sum(-2) > 0):
        first, last = used.float().argmax(1), n - 1 - used.flip(1).float().argmax(1)
        ok.append((i >= CENTRE - first[:, None]) & (i <= CENTRE + n - 1 - last[:, None]))
    allowed = ok[0][:, None, :, None] & ok[1][:, None, None, :]
    shape = (count, targets.shape[-3], n, n)
    positions = mark_positions(targets.expand(shape), allowed.expand(shape))
    rows, cols = (i - (positions[..., k, None] - CENTRE) for k in (0, 1))  # where each pixel of the moved dose comes from
    inside = ((rows >= 0) & (rows < n))[..., :, None] & ((cols >= 0) & (cols < n))[..., None, :]
    session = torch.arange(count, device=targets.device)[:, None, None, None]
    moved = template[session, rows.clamp(0, n - 1)[..., :, None], cols.clamp(0, n - 1)[..., None, :]]
    return torch.where(inside, moved, torch.zeros_like(moved)), positions, template


def _window(positions, n):
    """Rows and columns of the WINDOW around each position, and which of them lie in the field."""
    local = torch.arange(WINDOW, device=positions.device) - WINDOW // 2
    rows, cols = positions[..., 0, None] + local, positions[..., 1, None] + local
    inside = ((rows >= 0) & (rows < n))[..., :, None] & ((cols >= 0) & (cols < n))[..., None, :]
    return rows.clamp(0, n - 1)[..., :, None], cols.clamp(0, n - 1)[..., None, :], inside


def read_table(template, process, noise):
    """What a print of a session's mark says about every shift, worked out once per session.

    Returns two tables (processes, shifts, WINDOW x WINDOW): the log-probability that a pixel of the window
    around the dot stays blank, and what the log-probability gains where the pixel is printed. The evidence
    of a print is then two sums (`session_evidence`).
    """
    device, dtype, n = template.device, template.dtype, template.shape[-1]
    noise = torch.as_tensor(noise, device=device, dtype=dtype).clamp(min=0.02)
    noise = noise.expand(len(template)) if noise.ndim == 0 else noise.flatten()
    shifts = shift_grid(template)
    frequency = torch.fft.fftfreq(WINDOW, device=device, dtype=dtype)
    phase = torch.exp(-2j * math.pi * (shifts[:, 1, None, None] * frequency[:, None] + shifts[:, 0, None, None] * frequency))
    rows, cols, _ = _window(torch.full((2,), CENTRE, device=device), n)
    clean = ProcessModel(**process)(template[:, None])[:, 0][:, rows, cols]
    moved = torch.fft.ifft2(torch.fft.fft2(clean)[:, None] * phase).real.clamp(min=1e-3)
    z = ((moved - 1) / (noise[:, None, None, None] * moved)).flatten(2)
    blank = torch.special.log_ndtr(-z)
    return blank, torch.special.log_ndtr(z) - blank


def session_evidence(table, printed, positions, process):
    """log p(print of a mark | extra shift) for the marks of `session_marks`, from the session's table:
    (processes, targets, shifts). As `evidence`, but a lookup.

    If the drift creeps, a mark in another row than the template prints a known fraction of a pixel further
    on; its evidence is read off between the grid points accordingly.
    """
    blank, gain = table
    n, side = printed.shape[-1], math.isqrt(blank.shape[1])
    rows, cols, inside = _window(positions, n)
    session = torch.arange(len(printed), device=printed.device)[:, None, None, None]
    layout = torch.arange(printed.shape[1], device=printed.device)[:, None, None]
    seen = (printed[session, layout, rows, cols] & inside).flatten(2).to(blank.dtype)
    evidence = torch.einsum("psw,ptw->pts", blank, inside.flatten(2).to(blank.dtype)) + torch.einsum("psw,ptw->pts", gain, seen)
    if "creep_x" not in process and "creep_y" not in process:
        return evidence
    zero = torch.zeros_like(process["dx"])
    creep = torch.stack([process.get("creep_x", zero), process.get("creep_y", zero)], -1)  # (processes, 1, 2)
    ahead = creep * (positions[..., :1] - CENTRE) / (n - 1)  # how much further a mark in this row prints: (processes, targets, 2)
    axis = shift_grid(blank).view(side, side, 2)[:, :, [1, 0]] / REACH  # for grid_sample: (x, y) = (dy, dx), from -1 to 1
    where = (axis + ahead.flatten(0, 1)[:, None, None, [1, 0]] / REACH).to(evidence.dtype)
    return torch.nn.functional.grid_sample(evidence.reshape(-1, 1, side, side), where, mode="bicubic", padding_mode="border", align_corners=True).view_as(evidence)


def add_shift(process, shift):
    """The process with (dx, dy) moved by `shift`, shape (processes, targets, 2)."""
    return process | {"dx": process["dx"] + shift[..., 0], "dy": process["dy"] + shift[..., 1]}


def shift_grid(like):
    """Every extra shift that is searched, as (dx, dy) in pixels: (1369, 2)."""
    axis = STEP * torch.arange(-round(REACH / STEP), round(REACH / STEP) + 1, device=like.device, dtype=like.dtype)
    return torch.cartesian_prod(axis, axis)


def jump_prior(shifts, spread=1.0, still=0.5):
    """What is believed before any mark is read: with probability `still` nothing moved, otherwise each
    component has the standard deviation `spread`."""
    prior = (1 - still) * torch.exp(-0.5 * (shifts**2).sum(1) / spread**2)
    prior = prior / prior.sum() * (1 - still)
    prior[len(prior) // 2] += still
    return prior


def evidence(printed, dose, process, noise):
    """log p(print of a mark | extra shift) for every shift of the grid: (processes, targets, 1369)."""
    device, dtype = dose.device, dose.dtype
    noise = torch.as_tensor(noise, device=device, dtype=dtype).clamp(min=0.02)
    noise = noise.expand(len(dose)) if noise.ndim == 0 else noise.flatten()
    shifts = shift_grid(dose)
    # The exposure is smooth, so moving it by a fraction of a pixel is a phase factor.
    frequency = torch.fft.fftfreq(WINDOW, device=device, dtype=dtype)
    phase = torch.exp(-2j * math.pi * (shifts[:, 1, None, None] * frequency[:, None] + shifts[:, 0, None, None] * frequency))
    exposure = ProcessModel(**process)(dose)
    n = dose.shape[-1]
    weight = dose.sum((-2, -1)).clamp(min=1e-9)  # a mark that was not delivered says nothing, so the prior remains
    i = torch.arange(n, device=device, dtype=dtype)
    middle = lambda along: ((dose.sum(along) * i).sum(-1) / weight)
    top = (middle(-1).round() - WINDOW // 2).clamp(0, n - WINDOW).long()
    left = (middle(-2).round() - WINDOW // 2).clamp(0, n - WINDOW).long()
    local = torch.arange(WINDOW, device=device)
    out = []
    for p in range(len(dose)):
        rows, cols = (top[p, :, None] + local)[:, :, None], (left[p, :, None] + local)[:, None, :]
        layout = torch.arange(dose.shape[1], device=device)[:, None, None]
        seen, clean = printed[p][layout, rows, cols], exposure[p][layout, rows, cols]
        moved = torch.fft.ifft2(torch.fft.fft2(clean)[:, None] * phase).real.clamp(min=1e-3)
        z = (moved - 1) / (noise[p] * moved)
        out.append(torch.special.log_ndtr(torch.where(seen[:, None], z, -z)).sum((-2, -1)))
    return torch.stack(out)


def read_shift(printed, dose, process, noise, spread=1.0, still=0.5):
    """Posterior mean of the extra (dx, dy) in pixels, each mark on its own: (processes, targets, 2).

    `still` is the prior probability that nothing moved, `spread` the standard
    deviation of each component if something did.
    """
    shifts = shift_grid(dose)
    prior = jump_prior(shifts, spread, still)
    return torch.stack([torch.softmax(e + prior.log(), 1) @ shifts for e in evidence(printed, dose, process, noise)])


def _log(belief):
    """The logarithm, finite where the belief has run out of digits."""
    return belief.clamp(min=torch.finfo(belief.dtype).tiny).log()


def _between_grid_points(belief, side):
    """A correction to the mean of a belief on the grid, in grid steps per axis: (processes, 2).

    Many marks together locate the sample better than the grid step, and the belief then sits on the nearest
    grid point, up to 0.14 pixels off. Near its peak the log-belief is close to a parabola along each axis.
    The parabola's vertex minus its mean over the grid points is the error the grid makes; that is added.
    """
    log = _log(belief).unflatten(1, (side, side))
    peak = belief.argmax(1)
    at = [(peak // side).clamp(1, side - 2), (peak % side).clamp(1, side - 2)]
    session, cells, out = torch.arange(len(belief), device=belief.device), torch.arange(-6, 7, device=belief.device, dtype=belief.dtype), []
    for axis in (0, 1):
        low, mid, high = (log[session, at[0] + d * (axis == 0), at[1] + d * (axis == 1)] for d in (-1, 0, 1))
        bend = (low - 2 * mid + high).clamp(max=-1e-6)  # negative at a peak
        vertex = (0.5 * (low - high) / bend).clamp(-1, 1)
        weight = torch.softmax(0.5 * bend[:, None] * (cells - vertex[:, None]) ** 2, 1)
        out.append(vertex - weight @ cells)
    return torch.stack(out, 1)


def _bank(forget, restart, like):
    """One row per filter: every pair of `forget` and `restart`. A filter that always restarts keeps nothing,
    so `forget` makes no difference to it: it is in the bank once."""
    forget, restart = (torch.as_tensor(v, device=like.device, dtype=like.dtype).flatten() for v in (forget, restart))
    pairs = torch.cartesian_prod(forget, restart)
    pairs = pairs[(pairs[:, 1] < 1) | (pairs[:, 0] == forget[0])]
    return pairs[:, :1], pairs[:, 1:]


def track(evidence, shifts, prior, forget=(1.0, 0.8, 0.6), restart=(0.0, 0.05, 0.2, 1.0)):
    """The extra (dx, dy) at every layout of a session, from the marks printed up to that layout:
    (processes, layouts, 2). `evidence` is (processes, layouts, shifts), in the order of writing.

    Marks are added up while they agree. Between two layouts the earlier evidence is discounted by `forget`
    (1 keeps all of it: the sample stays where it is; less lets it wander), and with probability `restart`
    the sample is taken to have jumped to anywhere the prior allows, so a mark that contradicts the earlier
    ones starts afresh; with restart 1 every mark is read on its own. How a sample moves differs from session
    to session, so every pair of the given `forget` and `restart` runs side by side, and each is weighted by
    how well it predicted the marks so far. The filters run in double precision whatever the evidence comes in:
    a belief that has all but ruled a shift out must still be a number.
    """
    dtype, evidence, shifts, prior = evidence.dtype, evidence.double(), shifts.double(), prior.double()
    side = math.isqrt(len(shifts))
    step = shifts[1, 1] - shifts[0, 1]
    forget, restart = _bank(forget, restart, shifts)
    belief = prior.expand(len(evidence), len(forget), -1)
    credit, out = torch.zeros(belief.shape[:2], device=shifts.device, dtype=shifts.dtype), []
    for layout in range(evidence.shape[1]):
        if layout:
            belief = (1 - restart) * torch.softmax(forget * _log(belief), 2) + restart * prior
        joint = _log(belief) + evidence[:, layout, None]
        credit = credit + torch.logsumexp(joint, 2)  # how well each filter predicted this mark
        belief = torch.softmax(joint, 2)
        mean = belief @ shifts + step * _between_grid_points(belief.flatten(0, 1), side).unflatten(0, belief.shape[:2])
        out.append((torch.softmax(credit, 1)[..., None] * mean).sum(1))
    return torch.stack(out, 1).to(dtype)
