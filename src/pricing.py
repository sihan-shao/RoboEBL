"""What planning costs, from times measured beforehand: the names of the timed systems, and the price of the
adaptive route for a given routing, one layout at a time or in batches of 256."""
import math

import numpy as np

from adaptive import BUCKET
from timing import BATCH, CONDITIONS

ADAPTIVE, EXIT, BOTH, FROZEN, P500, DEFAULT = ("adaptive route", "adaptive, every layout exits after round 1", "adaptive, every layout runs both rounds",
                                               "frozen route", "physics 500", "default full method")
R100, P450, P400 = "route 100 (fixed steps, M6 rung)", "physics 450", "physics 400"
PARTLY = {n: f"adaptive, {n} of {BATCH} continue" for n in range(BUCKET, BATCH, BUCKET)}  # the timed batches in which some layouts continue


def price_one(times, share):
    """One layout at a time: exit + share that continues x (both - exit). times: {name: ms}."""
    return times[EXIT] + share * (times[BOTH] - times[EXIT])


def price_batches(by_count, counts, sizes=None):
    """Mean ms per layout over batches, each priced at the measured cost of a batch of 256 with its number of
    continuing layouts padded to 32. by_count: {number continuing: ms per layout}. Weighted by layouts."""
    sizes = [BATCH] * len(counts) if sizes is None else sizes
    cost = [by_count[min(BATCH, BUCKET * math.ceil(c / BUCKET))] for c in counts]
    return float(np.dot(cost, sizes) / np.sum(sizes))


def count_table(times):
    return {0: times[EXIT], BATCH: times[BOTH]} | {n: times[label] for n, label in PARTLY.items()}


def speed_blocks(plan):
    """Per timing block, the mean ms per layout of every timed path: what the gate prices routing with."""
    cpu, batch = plan["timing"][CONDITIONS["cpu"]], plan["timing"][CONDITIONS["gpu256"]]
    return [dict(cpu={k: v["block_mean_ms"][b] for k, v in cpu.items()}, batch={k: v["block_mean_ms"][b] for k, v in batch.items()})
            for b in range(len(cpu[P500]["block_mean_ms"]))]


def cpu_speed_up(blocks, share):
    """Against physics 500, one layout at a time, when this share continues: the mean over the timing blocks."""
    return float(np.mean([b["cpu"][P500] / price_one(b["cpu"], share) for b in blocks]))


def speed(plan, more, families=None):
    """The adaptive route's mean planning time on these layouts, from its routing and the times measured
    beforehand, for every timing block. Batches: 1,000 seeded shuffles into full batches of 256."""
    more = np.asarray(more, bool)
    share, full = float(more.mean()), len(more) // BATCH
    rng = np.random.default_rng(0)
    if full:
        mixed = np.stack([more[rng.permutation(len(more))[: full * BATCH]].reshape(full, BATCH).sum(1) for _ in range(1000)]).ravel()
    else:  # fewer layouts than one batch (smoke tests)
        mixed = np.array([round(share * BATCH)])
    order = [int(more[i : i + BATCH].sum()) for i in range(0, len(more), BATCH)]
    sizes = [len(more[i : i + BATCH]) for i in range(0, len(more), BATCH)]
    out = dict(share_that_continues=share, continue_per_mixed_batch=dict(mean=float(mixed.mean()), min=int(mixed.min()), max=int(mixed.max())),
               continue_per_batch_in_set_order=order, blocks=[])
    for b in plan["speed"]["blocks"]:
        cpu, table = price_one(b["cpu"], share), count_table(b["batch"])
        gpu = price_batches(table, mixed)
        out["blocks"].append(dict(cpu_ms=cpu, cpu_speed_up=b["cpu"][P500] / cpu, batch_ms=gpu, batch_speed_up=b["batch"][P500] / gpu,
                                  batch_ms_in_set_order=price_batches(table, order, sizes), frozen_route_cpu_speed_up=b["cpu"][P500] / b["cpu"][FROZEN],
                                  frozen_route_batch_speed_up=b["batch"][P500] / b["batch"][FROZEN], cpu_speed_up_vs_physics_450=b["cpu"][P450] / cpu,
                                  batch_speed_up_vs_physics_450=b["batch"][P450] / gpu))
    out["cpu_speed_up"], out["batch_speed_up"] = (min(b[k] for b in out["blocks"]) for k in ("cpu_speed_up", "batch_speed_up"))
    if families is not None:  # descriptive: one layout at a time, by family (mean over the timing blocks)
        families = np.asarray(families)
        out["cpu_speed_up_by_family"] = {str(f): cpu_speed_up(plan["speed"]["blocks"], float(more[families == f].mean())) for f in sorted(set(families))}
    return out
