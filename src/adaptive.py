"""The adaptive route: every layout runs one round of the re-solve; a cheap signal then decides whether
it exits or runs a second round. With every layout continuing this is exactly the frozen route (fast.resolve
with two rounds); with none continuing it is one round.

    signals   what is known after round 1, per layout (two forward passes and a few cheap maps)
    Rule      a threshold on one signal, or on a linear mix of their logarithms
    plan      network output -> dose, the layouts that continued, the signals
"""
import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch

import fast_solver as fast

SIGNALS = ("hinge", "violations", "expected_gap", "moved", "uncertain", "thin")
TINY = 1e-6
BUCKET = 32  # layouts that continue are padded to a multiple of this; the batch pricing assumes the same number


def signals(k, target, noise, logit, proposal, dose, margin):
    """(layouts, 6). hinge: the squared shortfall of the margin; violations: the share of pixels short of it;
    expected_gap: 1 - expected IoU of the dose with its points fixed; moved: points the round added or dropped;
    uncertain: pixels where the network was unsure; thin: target pixels a 3 x 3 erosion removes."""
    area = target.sum((-2, -1)).clamp(min=1)
    short = (margin - (2 * target - 1) * (fast._forward(k, dose) - 1)).clamp(min=0)
    low, high = fast.snap_bounds(dose)
    e = fast._forward(k, dose.clamp(low, high)).clamp(min=1e-3)
    p = torch.special.ndtr((e - 1) / (noise[:, None, None].clamp(min=1e-3) * e))
    inter, union = (p * target).sum((-2, -1)), (p + target - p * target).sum((-2, -1))
    prob = torch.sigmoid(logit - math.log(2))
    eroded = -torch.nn.functional.max_pool2d(-target[:, None], 3, stride=1, padding=1)[:, 0]  # the frame counts as pattern; every layout leaves it empty
    written = (proposal > 0).float().sum((-2, -1)).clamp(min=1)
    return torch.stack([(short ** 2).sum((-2, -1)) / area, (short > 0).float().sum((-2, -1)) / area, 1 - inter / union.clamp(min=TINY),
                        ((low > 0) != (proposal > 0)).float().sum((-2, -1)) / written,
                        ((prob > 0.15) & (prob < 0.85)).float().sum((-2, -1)) / area, 1 - eroded.sum((-2, -1)) / area], 1)


@dataclass(frozen=True)
class Rule:
    """A layout continues when ((log(signals + 1e-6) - mean) / scale) . weights + bias > threshold."""

    weights: tuple
    mean: tuple
    scale: tuple
    bias: float
    threshold: float

    @staticmethod
    def always():
        return Rule((0.0,) * len(SIGNALS), (0.0,) * len(SIGNALS), (1.0,) * len(SIGNALS), 0.0, -math.inf)

    @staticmethod
    def never():
        return Rule((0.0,) * len(SIGNALS), (0.0,) * len(SIGNALS), (1.0,) * len(SIGNALS), 0.0, math.inf)

    @staticmethod
    def single(name, threshold):
        """Continue when one signal is above `threshold`."""
        w = tuple(float(s == name) for s in SIGNALS)
        return Rule(w, (0.0,) * len(SIGNALS), (1.0,) * len(SIGNALS), 0.0, math.log(threshold + TINY))

    def value(self, features):
        """In 64 bits whatever the signals' precision: the rule is chosen on 64-bit values."""
        features = features.double()
        to = lambda v: torch.as_tensor(v, dtype=features.dtype, device=features.device)
        return ((torch.log(features + TINY) - to(self.mean)) / to(self.scale)) @ to(self.weights) + self.bias

    def more(self, features):
        return self.value(features) > self.threshold

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Rule(tuple(d["weights"]), tuple(d["mean"]), tuple(d["scale"]), float(d["bias"]), float(d["threshold"]))


def _view(model, index):
    """The layouts `index` of a batched process model, for fast.fista."""
    assert not torch.is_tensor(model.process.cap), "only the fields below are carried over"
    return SimpleNamespace(creeping=model.creeping, core_rows=model.core_rows[index], core_cols=model.core_cols[index], halo_rows=model.halo_rows[index],
                           halo_cols=model.halo_cols[index], fraction=model.fraction[index],
                           process=SimpleNamespace(gain=model.process.gain[index], cap=model.process.cap))


@torch.no_grad()
def plan(problem, out, s, rule, bucket=BUCKET, force=None):
    """out: the network's (logit, dose). s: steps, final, penalty, rate (the frozen route's). Returns the dose,
    which layouts ran the second round, and the signals. In a batch, the layouts that continue are regrouped
    and padded to a multiple of `bucket`, so the compiled solver sees few batch sizes; when that group would
    be as large as the batch, the whole batch runs instead. `force` (a mask) replaces the rule's decision
    after the rule has been evaluated: for timing a given number of continuing layouts."""
    model, target, noise = problem.model(), problem.target, problem.noise
    logit, dose = out
    proposal, seed = fast.soft_start(logit, dose)
    margin = fast.noise_margin(noise, target)
    dose = fast.fista(model, target, s["steps"], initial=proposal, margin=margin, dose_weight=s["penalty"] / (seed + fast.EPS))
    features = signals(fast.kernels(model), target, noise, logit, proposal, dose, margin)
    more = rule.more(features)
    more = more if force is None else force
    count = int(more.sum())
    if count and count + (-count % bucket) >= len(more):
        again = fast.fista(model, target, s["steps"], initial=dose, margin=margin, dose_weight=s["penalty"] / (dose + fast.EPS))
        dose = again if count == len(more) else torch.where(more[:, None, None], again, dose)
    elif count:
        index = more.nonzero()[:, 0]
        padded = torch.cat([index, index[:1].expand(-count % bucket)])
        again = fast.fista(_view(model, padded), target[padded], s["steps"], initial=dose[padded], margin=margin[padded],
                           dose_weight=s["penalty"] / (dose[padded] + fast.EPS))
        dose = dose.index_copy(0, index, again[:count])
    return fast.refine(model, target, dose, s["final"], noise, rate=s["rate"]), more, features
