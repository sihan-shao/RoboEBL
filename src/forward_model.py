"""Batched, differentiable PyTorch port of the official TwinLitho forward model.

    A(D) = g * S_(dx,dy) [ (1 - f) * G_core * D  +  f * G_halo * D ]

Three details of the official NumPy/SciPy code have to be copied exactly:

* Gaussian kernels are sampled at whole pixels, cut off at ceil(4 sigma), and
  normalised after the cut-off.
* Outside the field the dose is zero, so exposure near the border is lost
  rather than reflected.
* Drift is a whole-pixel shift applied after the blur. Exposure pushed off one
  side is dropped and zeros enter on the other. +dx moves towards higher
  columns and +dy towards higher rows.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


def shift(a, dx, dy):
    """Move the last two axes by whole pixels, filling with zeros."""
    h, w = a.shape[-2:]
    if abs(dx) >= w or abs(dy) >= h:
        return a * 0
    return F.pad(a, (dx, -dx, dy, -dy))


def blur_matrix(sigma_pixels, n):
    """Return K such that K @ a is the zero-padded Gaussian blur of a's columns.

    K[i, j] is the kernel weight at distance |i - j|. It is symmetric, so the
    blur is its own adjoint.
    """
    radius = math.ceil(4 * sigma_pixels)
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (x / sigma_pixels) ** 2)
    one_sided = (kernel / kernel.sum())[radius:]
    weights = torch.zeros(max(n, radius + 1), dtype=torch.float64)
    weights[: radius + 1] = one_sided
    i = torch.arange(n)
    return weights[(i[:, None] - i[None, :]).abs()]


class ForwardModel(nn.Module):
    """Dose to exposure for one process. Inputs have shape (..., height, width).

    `process` is the official `twinlitho.Process`. The default float64 is for
    checking against the official code; use float32 for training.
    """

    def __init__(self, process, shape=(80, 80), dtype=torch.float64):
        super().__init__()
        self.process = process
        for name, sigma in (("core", process.core), ("halo", process.halo)):
            for axis, n in zip(("rows", "cols"), shape):
                self.register_buffer(f"{name}_{axis}", blur_matrix(sigma / process.pitch, n).to(dtype))

    def blur_core(self, a):
        return self.core_rows @ a @ self.core_cols

    def blur_halo(self, a):
        return self.halo_rows @ a @ self.halo_cols

    def blur(self, a):
        f = self.process.fraction
        return (1 - f) * self.blur_core(a) + f * self.blur_halo(a)

    def forward(self, dose):
        p = self.process
        return p.gain * shift(self.blur(dose), p.dx, p.dy)

    def adjoint(self, signal):
        p = self.process
        return p.gain * self.blur(shift(signal, -p.dx, -p.dy))

    def develop(self, exposure):
        """Soft print in [0, 1]. The scored hard print is `exposure >= 1`."""
        return torch.sigmoid(self.process.contrast * (exposure - 1))
