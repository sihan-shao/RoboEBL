"""A network that predicts the dose for a target and a process in one pass.

The inputs are mapped back through the process: shifted against the drift and
blurred by its two kernels. Drift and blur are therefore already in the inputs,
for any real-valued drift, and gain only scales the output. Training needs no
example doses. The loss is computed on the print that the predicted dose gives.
"""
import math

import torch
from torch import nn

from process_model import _blur

HALO = 13.0
WIDTH = 80


class Residual(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.first = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return x + self.second(nn.functional.silu(self.first(self.norm(x))))


class DosePredictor(nn.Module):
    """Target (batch, 80, 80) and a process with one value per layout, to a dose in [0, cap]."""

    def __init__(self, channels=64, dilations=(1, 2, 4, 2, 1), cap=4.0, pitch=0.5):
        super().__init__()
        self.cap, self.pitch = cap, pitch
        self.stem = nn.Conv2d(5 * 4, channels, 3, padding=1)  # 2x2 pixels become channels, which keeps it fast
        self.blocks = nn.Sequential(*(Residual(channels, d) for d in dilations))
        self.head = nn.Conv2d(channels, 4, 3, padding=1)

    def features(self, target, process):
        back = lambda sigma: _blur(sigma / self.pitch, -process["dy"], WIDTH) @ target @ _blur(sigma / self.pitch, -process["dx"], WIDTH).mT
        sharp = torch.full_like(process["core"], 0.6 * self.pitch)  # just enough blur to allow a fractional shift
        flat = lambda value: value[:, None, None].expand_as(target)
        return torch.stack([back(sharp), back(process["core"]), 2 * back(process["halo"]),
                            flat(4 * (process["core"] - 1.1)), flat(10 * (process["fraction"] - 0.18))], 1)

    def forward(self, target, process):
        x = nn.functional.pixel_unshuffle(self.features(target, process), 2)
        with torch.autocast(target.device.type, torch.bfloat16, enabled=self.training and target.is_cuda):  # 16-bit halves the training time
            x = self.head(self.blocks(self.stem(x.contiguous(memory_format=torch.channels_last))))
        x = nn.functional.pixel_shuffle(x.to(target.dtype), 2)[:, 0]
        # The factor keeps the whole dose range in reach for gains up to 1.3.
        return (1.3 * self.cap * torch.sigmoid(x) / process["gain"][:, None, None]).clamp(max=self.cap)


def _lines(x, y, gx, gy, width, period):
    return gx < width / 2


def _dots(x, y, gx, gy, width, period):
    return torch.hypot(gx, gy) < width / 2


def _rings(x, y, gx, gy, width, period):
    return (torch.hypot(gx, gy) - 0.28 * period).abs() < width / 3


def _crosses(x, y, gx, gy, width, period):
    arm = 0.36 * period
    return ((gx < width / 4) & (gy < arm)) | ((gy < width / 4) & (gx < arm))


SHAPES = {"lines": _lines, "dots": _dots, "rings": _rings, "crosses": _crosses, "blobs": None, "sticks": None}
TRAIN_FAMILIES = ("lines", "dots", "rings", "blobs", "sticks")  # crosses are kept to test unseen shapes


def _blobs(n, generator, u, pitch):
    """Smooth random shapes: blurred noise above a random level."""
    smooth = _blur((1.2 + 1.6 * u[:, 6]) / pitch, torch.zeros_like(u[:, 6]), WIDTH)
    field = smooth @ torch.randn(n, WIDTH, WIDTH, generator=generator, device=u.device) @ smooth.mT
    return field > field.flatten(1).std(1)[:, None, None] * (u[:, 7, None, None] - 0.2)


def _sticks(n, generator, x, y, count=6):
    """Up to `count` straight bars of random length, width and direction. They are the thinnest training shapes."""
    v = torch.rand(6, count, n, 1, 1, generator=generator, device=x.device)
    angle, present = math.pi * v[0], (v[5] < 0.7) | (torch.arange(count, device=x.device)[:, None, None, None] == 0)
    dx, dy = x - 24 * (v[1] - 0.5), y - 24 * (v[2] - 0.5)
    along, across = dx * angle.cos() + dy * angle.sin(), dy * angle.cos() - dx * angle.sin()
    return (present & (along.abs() < 2 + 8 * v[3]) & (across.abs() < 0.3 + 1.0 * v[4])).any(0)


def random_layouts(n, generator, families=TRAIN_FAMILIES, rotate=True, pitch=0.5):
    """Random binary targets (n, 80, 80), drawn like the official ones.

    Extras: half of the patterns are rotated, "blobs" are smooth random shapes
    and "sticks" are random thin bars. Both are more varied than the periodic
    families.
    """
    device = generator.device
    u = torch.rand(n, 8, generator=generator, device=device)
    at = lambda i, low, high: (low + (high - low) * u[:, i])[:, None, None]
    grid = (torch.arange(WIDTH, device=device) - (WIDTH - 1) / 2) * pitch
    x, y = grid[None, None, :] - at(0, -2, 2), grid[None, :, None] - at(1, -2, 2)
    width, period = at(2, 1.3, 4.2), at(3, 6, 10)
    angle = at(4, 0, math.pi) * (u[:, 5, None, None] < 0.5) * rotate
    along, across = x * angle.cos() + y * angle.sin(), y * angle.cos() - x * angle.sin()
    inside = lambda a: (a - period * torch.round(a / period)).abs()
    gx, gy = inside(along), inside(across)
    choice = torch.randint(len(families), (n,), generator=generator, device=device)
    target = torch.zeros(n, WIDTH, WIDTH, dtype=torch.bool, device=device)
    for i, family in enumerate(families):
        if family == "blobs":
            mask = _blobs(n, generator, u, pitch)
        elif family == "sticks":
            mask = _sticks(n, generator, x, y)
        else:
            mask = SHAPES[family](along, across, gx, gy, width, period)
        target |= mask & (choice == i)[:, None, None]
    edge = WIDTH * pitch * 0.39
    return (target & (x.abs() < edge) & (y.abs() < edge)).float()


def random_processes(n, generator):
    """Processes to train on, one value per layout."""
    u = torch.rand(n, 5, generator=generator, device=generator.device)
    at = lambda i, low, high: low + (high - low) * u[:, i]
    return {"gain": at(0, 0.8, 1.2), "core": at(1, 0.8, 1.6), "halo": torch.full_like(u[:, 0], HALO), "fraction": at(2, 0.12, 0.26), "dx": at(3, -4.5, 4.5), "dy": at(4, -4.5, 4.5)}
