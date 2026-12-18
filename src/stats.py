"""Bootstrap intervals: paired score differences that resample whole clusters (the four families of a layout
seed share geometry), and ratios of mean planning times that resample layouts."""
import functools

import numpy as np


@functools.lru_cache(maxsize=8)
def _draws(n, draws, seed):
    """The resampled indices: the same for every comparison on the same clusters, so they are drawn once."""
    pick = np.random.default_rng(seed).integers(n, size=(draws, n))
    pick.setflags(write=False)
    return pick


def paired(a, b, clusters, draws=10000, seed=0):
    """Mean of a - b and its 95% interval, resampling clusters."""
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    keys, index = np.unique(clusters, return_inverse=True)
    d = a - b
    sums, counts = np.bincount(index, d, len(keys)), np.bincount(index, None, len(keys))
    pick = _draws(len(keys), draws, seed)
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def ratio_interval(a, b, draws=10000, seed=0):
    """Ratio of mean times b / a, with a percentile bootstrap interval over layouts (paired; per-layout means
    over blocks and calls)."""
    a, b = a.mean((0, 2)), b.mean((0, 2))
    pick = _draws(len(a), draws, seed)
    r = b[pick].mean(1) / a[pick].mean(1)
    return float(b.mean() / a.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def over_seeds(intervals):
    """Several (mean, low, high), one per training seed: the mean of the means and the widest interval."""
    means, lows, highs = zip(*intervals)
    return float(np.mean(means)), min(lows), max(highs)


def cell(interval):
    return f"{interval[0]:+.4f} [{interval[1]:+.4f}, {interval[2]:+.4f}]"
