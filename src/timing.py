"""The timing protocol of the fast-planning phase: every call timed alone, methods in a shuffled order."""
import time

import numpy as np
import torch

BATCH = 256
CONDITIONS = {"cpu": "cpu, one thread, one layout", "gpu1": "gpu, one layout", "gpu256": "gpu, batches of 256"}  # the labels in the saved timings


def timing_layouts(condition, selection):
    """Selection layouts: 16 per family, one at a time (CPU and GPU), or four batches of 256 (GPU). The batches
    are the first 1,024 layouts in split order: the first has 64 of each family, the others are mostly one family
    (in all 314 lines, 314 dots, 314 rings, 82 bowties). No timed path depends on what a layout shows: every
    step count is fixed, and a batch of the adaptive route is priced by how many of its layouts continue."""
    by_family = {}
    for i, (f, _) in enumerate(selection.names):
        by_family.setdefault(f, []).append(i)
    index = [i for f in sorted(by_family) for i in by_family[f][:16]]
    if condition == "cpu":
        return [selection.subset([i]).to("cpu") for i in index]
    if condition == "gpu1":
        return [selection.subset([i]) for i in index]
    return [selection.subset(range(b * BATCH, b * BATCH + BATCH)) for b in range(4)]


def measured(calls, layouts, device, warm=2, reps=5, blocks=3):
    """calls: {name: make(problem) -> call}. Times each method on each layout set back to back, in an order
    shuffled (seeded) for every block and layout; every call timed on its own. Returns {name: ms per layout,
    array (blocks, layouts, reps)}."""
    rng = np.random.default_rng(0)
    times = {name: np.zeros((blocks, len(layouts), reps)) for name in calls}
    names = list(calls)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for block in range(blocks):
        for j, part in enumerate(layouts):
            for name in rng.permutation(names):
                call = calls[name](part)
                for _ in range(warm):
                    call()
                sync()
                for k in range(reps):
                    t = time.perf_counter()
                    call()
                    sync()
                    times[name][block, j, k] = (time.perf_counter() - t) * 1e3 / len(part)
    return times
