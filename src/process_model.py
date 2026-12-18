"""Forward model with continuous drift, differentiable in the dose and in the process.

ForwardModel copies the official code, where drift is a whole number of pixels.
Here drift is a real number, because real drift is, and the process parameters
are tensors, so a process can be fitted to a print by gradient descent. Each
parameter may also have a batch shape, giving every layout its own process.

With whole-pixel drift the two models agree, except within a few pixels of the
border: the official shift drops exposure there that this model keeps.
"""
from types import SimpleNamespace

import torch
from torch import nn

# Half-width of the kernel table in pixels. A fixed size avoids asking the GPU for a
# number and waiting for it. It covers halos up to about 20 nm with drift of 8 pixels.
FAR = 176


def parameters(process, device="cpu", dtype=torch.float64):
    """An official Process as the tensors ProcessModel expects."""
    return {k: torch.tensor(float(getattr(process, k)), device=device, dtype=dtype) for k in ("gain", "core", "halo", "fraction", "dx", "dy")}


def _kernels(sigma, offset, cut=True):
    """Kernel tables (..., 2 FAR + 1) centred on `offset`. `sigma` and `offset` are in pixels.

    As in the official code, the kernel is cut at ceil(4 sigma) from its centre
    and then normalised. That cut has no gradient and jumps by a pixel at some
    widths. Without it the kernel is smooth in sigma, and differs by under 1e-4.
    """
    sigma, offset = torch.broadcast_tensors(sigma, offset)
    reach = torch.ceil(4 * sigma.detach())
    x = torch.arange(-FAR, FAR + 1, device=sigma.device, dtype=sigma.dtype) - offset[..., None]
    weights = torch.exp(-0.5 * (x / sigma[..., None]) ** 2)
    if cut:
        weights = torch.where(x.detach().abs() <= reach[..., None] + 1e-9, weights, 0.0)
    return weights / weights.sum(-1, keepdim=True)


def _distances(n, device):
    i = torch.arange(n, device=device)
    return i[:, None] - i[None, :] + FAR


def _blur(sigma, offset, n, cut=True):
    """Blur matrix (..., n, n): entry [i, j] is the share of pixel j's dose that lands on pixel i."""
    return _kernels(sigma, offset, cut)[..., _distances(n, sigma.device)]


def _creeping_blur(down, across, dx, dy, creep_x, creep_y, shape, cut=True):
    """Blur matrices for a dose written row by row while the drift creeps: (..., h, h) for the rows, where
    column j belongs to written row j, and one column blur (..., h, w, w) per written row."""
    h, w = shape
    when = torch.arange(h, device=dx.device, dtype=dx.dtype) / (h - 1)
    rows = _kernels(down[..., None], dy[..., None] + creep_y[..., None] * when, cut)
    cols = _kernels(across[..., None], dx[..., None] + creep_x[..., None] * when, cut)
    return rows.gather(-1, _distances(h, dx.device).T.expand(*rows.shape[:-1], h)).mT, cols[..., _distances(w, dx.device)]


def mid_field_drift(process):
    """The steady drift closest to a process with creep. Its dx and dy alone are the drift at the first row."""
    return {k: process[k] + process[c] / 2 if c in process else process[k] for k, c in (("dx", "creep_x"), ("dy", "creep_y"))}


def shifted_blur(target, process, sigma, astigmatism=None):
    """The target blurred by `sigma` (pixels) and moved against the drift of `process` (a dict with dx, dy, and
    creep_x, creep_y if the drift creeps): where to write so that the print lands on the target. It is the
    adjoint of the blur. With `astigmatism` the blur is wider along rows and narrower along columns, as the
    core of ProcessModel."""
    n = target.shape[-1]
    across, down = (sigma, sigma) if astigmatism is None else (sigma * (1 + astigmatism), sigma * (1 - astigmatism))
    if "creep_x" in process or "creep_y" in process:
        creep_x, creep_y = (process.get(k, torch.zeros_like(process["dx"])) for k in ("creep_x", "creep_y"))
        rows, cols = _creeping_blur(down, across, process["dx"], process["dy"], creep_x, creep_y, target.shape[-2:])
        return torch.einsum("...rji,...rj->...ri", cols, rows.mT @ target)
    return _blur(down, -process["dy"], n) @ target @ _blur(across, -process["dx"], n).mT


class ProcessModel(nn.Module):
    """Dose (..., height, width) to exposure. Parameters broadcast against the leading axes.

    `astigmatism` widens the core along rows of the image and narrows it along
    columns. `creep_x` and `creep_y` are the extra drift gained between the first
    and the last row, since rows are written in order. The wide halo only feels
    the average drift, which changes the exposure by less than 0.002.
    """

    def __init__(self, gain, core, halo, fraction, dx, dy, astigmatism=None, creep_x=None, creep_y=None, pitch=0.5, cap=4.0, shape=(80, 80), cut=True):
        super().__init__()
        self.settings = dict(gain=gain, core=core, halo=halo, fraction=fraction, dx=dx, dy=dy)
        self.settings |= {k: v for k, v in dict(astigmatism=astigmatism, creep_x=creep_x, creep_y=creep_y).items() if v is not None}
        self.process = SimpleNamespace(gain=gain[..., None, None], cap=cap)
        self.fraction = fraction[..., None, None]
        h, w = shape
        across = down = core / pitch
        if astigmatism is not None:
            across, down = across * (1 + astigmatism), down * (1 - astigmatism)
        self.creeping = creep_x is not None or creep_y is not None
        if self.creeping:
            creep_x, creep_y = (torch.zeros_like(dx) if c is None else c for c in (creep_x, creep_y))
            self.core_rows, self.core_cols = _creeping_blur(down, across, dx, dy, creep_x, creep_y, shape, cut)
            dx, dy = dx + creep_x / 2, dy + creep_y / 2
        else:
            self.core_rows, self.core_cols = _blur(down, dy, h, cut), _blur(across, dx, w, cut)
        self.halo_rows, self.halo_cols = _blur(halo / pitch, dy, h, cut), _blur(halo / pitch, dx, w, cut)

    def forward(self, dose):
        if self.creeping:
            # einsum, not matmul: matmul would copy these large kernels for every layout.
            core = self.core_rows @ torch.einsum("...rij,...rj->...ri", self.core_cols, dose)
        else:
            core = self.core_rows @ dose @ self.core_cols.mT
        return self.process.gain * ((1 - self.fraction) * core + self.fraction * (self.halo_rows @ dose @ self.halo_cols.mT))

    def adjoint(self, signal):
        if self.creeping:
            core = torch.einsum("...rji,...rj->...ri", self.core_cols, self.core_rows.mT @ signal)
        else:
            core = self.core_rows.mT @ signal @ self.core_cols
        return self.process.gain * ((1 - self.fraction) * core + self.fraction * (self.halo_rows.mT @ signal @ self.halo_cols))
