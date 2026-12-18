"""Pixel losses for dose optimisation, as functions of exposure E and target T.

Each loss has a value, its gradient with respect to E, and a bound on its
curvature. The bound gives a safe step size (see margin_solver.py). Every loss
also has one scale, and the scales have to be tuned equally for a fair
comparison: a large BCE sharpness acts like a small hinge margin.

The resist prints where E >= 1.
"""
import math
from dataclasses import dataclass

import torch

# Largest value of |p (1 - p)^2 (3p - 1)|, reached at p = (9 + sqrt(33)) / 24.
_P = (9 + math.sqrt(33)) / 24
_SIGMOID_MSE_CURVATURE = _P * (1 - _P) ** 2 * (3 * _P - 1)


@dataclass(frozen=True)
class ExposureMSE:
    """1/2 (E - level * T)^2. The official objective uses level = 1.4. Convex."""

    level: float = 1.4

    @property
    def curvature(self):
        return 1.0

    def value(self, exposure, target):
        return 0.5 * (exposure - self.level * target) ** 2

    def gradient(self, exposure, target):
        return exposure - self.level * target


@dataclass(frozen=True)
class DevelopmentMSE:
    """1/2 (p - T)^2 with the soft print p = sigmoid(sharpness * (E - 1)). Not convex."""

    sharpness: float = 12.0

    @property
    def curvature(self):
        return _SIGMOID_MSE_CURVATURE * self.sharpness**2

    def value(self, exposure, target):
        return 0.5 * (torch.sigmoid(self.sharpness * (exposure - 1)) - target) ** 2

    def gradient(self, exposure, target):
        p = torch.sigmoid(self.sharpness * (exposure - 1))
        return (p - target) * self.sharpness * p * (1 - p)


@dataclass(frozen=True)
class DevelopmentBCE:
    """Cross-entropy between T and the soft print. Convex: it is logistic regression in E."""

    sharpness: float = 12.0

    @property
    def curvature(self):
        return self.sharpness**2 / 4

    def value(self, exposure, target):
        logits = self.sharpness * (exposure - 1)
        # F.softplus turns linear above 20, which leaves errors near 1e-9.
        return torch.logaddexp(logits, torch.zeros_like(logits)) - target * logits

    def gradient(self, exposure, target):
        return self.sharpness * (torch.sigmoid(self.sharpness * (exposure - 1)) - target)


@dataclass(frozen=True)
class SquaredHinge:
    """max(0, margin - y (E - 1))^2 with y = 2T - 1. Convex.

    Zero once foreground exposure is at least 1 + margin and background
    exposure is at most 1 - margin.
    """

    margin: float = 0.2

    @property
    def curvature(self):
        return 2.0

    def value(self, exposure, target):
        return self._shortfall(exposure, target) ** 2

    def gradient(self, exposure, target):
        return -2 * (2 * target - 1) * self._shortfall(exposure, target)

    def _shortfall(self, exposure, target):
        return (self.margin - (2 * target - 1) * (exposure - 1)).clamp(min=0)


def soft_iou(exposure, target, sharpness=12.0):
    """Differentiable IoU of the soft print. It approaches the official score as sharpness grows."""
    printed = torch.sigmoid(sharpness * (exposure - 1))
    overlap = (printed * target).sum((-2, -1))
    return overlap / (printed.sum((-2, -1)) + target.sum((-2, -1)) - overlap)


def pixel_weights(target, ratio="balanced"):
    """Weights with mean 1 per layout. `ratio` is foreground weight over background weight.

    "balanced" gives the two classes the same total weight in each layout.
    """
    tiny = torch.finfo(target.dtype).tiny
    if ratio == "balanced":
        foreground = target.mean((-2, -1), keepdim=True)
        ratio = (1 - foreground).clamp(min=tiny) / foreground.clamp(min=tiny)
    weights = torch.where(target > 0, ratio, 1.0).to(target.dtype)
    return weights / weights.mean((-2, -1), keepdim=True)
