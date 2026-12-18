"""A process that breaks the assumptions of our own model, for stress tests only.

If the same equations generate the data and fit it, a calibration can look far
better than it is. `Reality` adds effects that ForwardModel does not have:

* sub-pixel drift, and drift that changes while the pattern is written
* a blur that is not Gaussian, is wider along one axis, or has an extra tail
* exposure noise, optionally correlated over several pixels

Planning and calibration code must never import this module.
"""
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Truth:
    """Lengths in nm, drift in pixels. The defaults of the last block switch every deviation off."""

    gain: float
    core: float
    halo: float
    fraction: float
    dx: float
    dy: float
    pitch: float = 0.5

    shape: float = 2.0  # blur profile exp(-|x|^shape); 2 is Gaussian, lower has heavier tails
    astigmatism: float = 0.0  # core is wider by this fraction along columns and narrower along rows
    tail: float = 0.0  # share of the core dose moved to a mid-range Gaussian
    tail_range: float = 4.0
    creep: tuple = (0.0, 0.0)  # extra (dx, dy) gained from the first to the last row written
    noise: float = 0.0  # relative standard deviation of the exposure
    noise_length: float = 0.0  # correlation length in pixels


def truth(process, **deviations):
    """The official process, plus any deviations."""
    return Truth(gain=process.gain, core=process.core, halo=process.halo, fraction=process.fraction,
                 dx=process.dx, dy=process.dy, pitch=process.pitch, **deviations)


def _kernel(sigma_pixels, offset, shape, n, like):
    """Blur matrix for one axis with its centre moved by `offset` pixels.

    For other shapes the width is set so that the standard deviation stays sigma.
    """
    width = sigma_pixels * math.sqrt(math.exp(math.lgamma(1 / shape) - math.lgamma(3 / shape)))
    reach = math.ceil(4 * sigma_pixels) if shape == 2 else math.ceil(8 * sigma_pixels)
    x = torch.arange(-n - reach, n + reach + 1, device=like.device, dtype=like.dtype) - offset
    weights = torch.where(x.abs() <= reach + 1e-9, torch.exp(-((x.abs() / width) ** shape)), 0.0)
    weights = weights / weights.sum()
    i = torch.arange(n, device=like.device)
    return weights[i[:, None] - i[None, :] + n + reach]


class Reality:
    def __init__(self, settings):
        self.settings = settings

    def _blur(self, dose, dx, dy):
        s, (h, w) = self.settings, dose.shape[-2:]
        parts = [((1 - s.fraction) * (1 - s.tail), s.core, s.shape, s.astigmatism), (s.fraction, s.halo, 2.0, 0.0)]
        if s.tail:
            parts.append(((1 - s.fraction) * s.tail, s.tail_range, 2.0, 0.0))
        out = 0
        for share, sigma, shape, astigmatism in parts:
            rows = _kernel(sigma * (1 - astigmatism) / s.pitch, dy, shape, h, dose)
            cols = _kernel(sigma * (1 + astigmatism) / s.pitch, dx, shape, w, dose)
            out = out + share * (rows @ dose @ cols.T)
        return out

    def exposure(self, dose, generator=None):
        s, h = self.settings, dose.shape[-2]
        if s.creep == (0.0, 0.0):
            clean = self._blur(dose, s.dx, s.dy)
        else:  # rows are written in order; expose them in 16 blocks, each with its own drift
            clean = 0
            for block in torch.arange(h, device=dose.device).chunk(16):
                part = torch.zeros_like(dose)
                part[..., block, :] = dose[..., block, :]
                when = block.double().mean().item() / (h - 1)
                clean = clean + self._blur(part, s.dx + s.creep[0] * when, s.dy + s.creep[1] * when)
        clean = s.gain * clean
        return clean if not s.noise else clean * (1 + s.noise * self._field(clean, generator))

    def _field(self, like, generator):
        """Unit-variance noise, smoothed to the requested correlation length."""
        length, pad = self.settings.noise_length, 0
        if length:
            pad = math.ceil(4 * length)
        h, w = like.shape[-2] + 2 * pad, like.shape[-1] + 2 * pad
        white = torch.randn(*like.shape[:-2], h, w, generator=generator, device=like.device, dtype=like.dtype)
        if not length:
            return white
        rows, cols = _kernel(length, 0.0, 2.0, h, like), _kernel(length, 0.0, 2.0, w, like)
        strength = (rows[h // 2] ** 2).sum().sqrt() * (cols[w // 2] ** 2).sum().sqrt()
        return ((rows @ white @ cols.T) / strength)[..., pad : h - pad, pad : w - pad]

    def develop(self, dose, generator=None):
        return self.exposure(dose, generator) >= 1
