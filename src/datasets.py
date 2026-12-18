"""Fixed data splits of the seen families, and the generators of unseen shapes.

Splits (seen families: lines, dots, rings, bowtie; the official notebook's layouts):
    selection, selection2   seeds 1000-1313, joined by selection(): every choice was made on these
    gate                    seeds 7000-7249: the first speed gate
    gate2                   seeds 8000-8249: the adaptive gate, scored once
    test                    seeds 6000-6255: the final evaluation, scored once
Unseen shapes:
    development   crosses and `dev_regimes`
    held out      `glyphs` (compositional) and `regimes` (extrapolation): scored once at each seed
Every split has its own processes, and the planner is told each layout's noise. Processes and noise are drawn
on the device asked for, so a split built on a CPU has the same layouts as on a GPU but other processes; every
recorded result used a GPU.
"""
import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from baseline import geometry
from network import random_layouts, random_processes
from problems import Problem

W = 80
SEEN = ("lines", "dots", "rings", "bowtie")
SPLITS = {
    "selection": dict(seeds=range(1000, 1064), process_seed=11),
    "gate": dict(seeds=range(7000, 7250), process_seed=12),
    "test": dict(seeds=range(6000, 6256), process_seed=14),
    "gate2": dict(seeds=range(8000, 8250), process_seed=15),
    "selection2": dict(seeds=range(1064, 1314), process_seed=16),
}


def processes(n, seed, device):
    """Random processes as in training, plus the noise each planner is told (2-10%)."""
    g = torch.Generator(device).manual_seed(seed)
    process = random_processes(n, g)
    noise = 0.02 + 0.08 * torch.rand(n, generator=g, device=device)
    return process, noise


def seen(split, device):
    """The official notebook layouts of the seen families, for one split: ordered by family, then by seed."""
    spec = SPLITS[split]
    names = [(f, s) for f in SEEN for s in spec["seeds"]]
    target = torch.as_tensor(np.stack([geometry(f, s) for f, s in names]), device=device, dtype=torch.float32)
    process, noise = processes(len(names), spec["process_seed"], device)
    return Problem(target, process, noise, names)


def selection(device):
    """Both selection splits together: the 1,256 seen layouts every choice was made on."""
    return Problem.join(seen("selection", device), seen("selection2", device))


# ---------------------------------------------------------------- shapes

def _grid(device):
    c = torch.arange(W, device=device, dtype=torch.float32) - (W - 1) / 2
    return c[None, :], c[:, None]  # x varies along columns, y along rows


def _box(x, y, cx, cy, w, h):
    return ((x - cx).abs() <= w / 2) & ((y - cy).abs() <= h / 2)


GLYPHS = {  # 3 x 5 cells, read row by row
    "E": "111100110100111", "F": "111100110100100", "H": "101101111101101", "L": "100100100100111",
    "T": "111010010010010", "U": "101101101101111", "C": "111100100100111", "P": "111101111100100",
}


def glyphs(n, seed, device):
    """Compositional test: Manhattan letters made of bars (3-6 px), with gaps of 3-5 px, as many as fit whole."""
    g = np.random.default_rng(seed)
    x, y = _grid(device)
    out = torch.zeros(n, W, W, dtype=torch.bool, device=device)
    letters, room, space = list(GLYPHS), 62, 5
    for i in range(n):
        bar, gap = int(g.integers(3, 7)), int(g.integers(3, 6))
        cell = bar + gap
        width, height = 3 * cell - gap, 5 * cell - gap
        cols = max(1, min(3, (room + space) // (width + space)))
        rows = max(1, min(2, (room + space) // (height + space)))
        for r in range(rows):
            for c in range(cols):
                code = GLYPHS[letters[g.integers(len(letters))]]
                ox = (c - (cols - 1) / 2) * (width + space) - width / 2 + bar / 2
                oy = (r - (rows - 1) / 2) * (height + space) - height / 2 + bar / 2
                for k, on in enumerate(code):
                    if on != "1":
                        continue
                    px, py = ox + (k % 3) * cell, oy + (k // 3) * cell
                    out[i] |= _box(x, y, px, py, bar, bar)
                    if k % 3 < 2 and code[k + 1] == "1":  # join to the right
                        out[i] |= _box(x, y, px + cell / 2, py, cell, bar)
                    if k < 12 and code[k + 3] == "1":  # join downwards
                        out[i] |= _box(x, y, px, py + cell / 2, bar, cell)
    return _frame(out.float())


def composites(n, seed, device, parts=(3, 14), chunk=4096):
    """Training only: random unions and differences of bars, blocks, discs, arcs and convex polygons.

    Half of the layouts are Manhattan (axis-aligned parts). Sizes in pixels: bars 1.5-7 wide and
    6-50 long, blocks 4-18, discs 4-18 across, arcs of radius 4-14 and 1.5-5 thick, polygons
    within a 4-12 radius. A part is subtracted instead of added with probability 0.2.
    """
    g = torch.Generator(device).manual_seed(seed)
    x, y = _grid(device)
    out = []
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        r = lambda *shape: torch.rand(*shape, generator=g, device=device)
        k_max = parts[1]
        count = torch.randint(parts[0], k_max + 1, (m,), generator=g, device=device)
        manhattan = r(m) < 0.5
        target = torch.zeros(m, W, W, dtype=torch.bool, device=device)
        for k in range(k_max):
            u = r(12, m)
            v = lambda i, low, high: (low + (high - low) * u[i])[:, None, None]
            cx, cy = v(0, -26, 26), v(1, -26, 26)
            angle = torch.where(manhattan, (u[2] < 0.5).float() * math.pi / 2, math.pi * u[2])[:, None, None]
            dx, dy = x - cx, y - cy
            along, across = dx * angle.cos() + dy * angle.sin(), dy * angle.cos() - dx * angle.sin()
            radius = torch.hypot(dx, dy)
            kind = (u[3] * 5).long()[:, None, None]
            bar = (along.abs() <= v(4, 3, 25)) & (across.abs() <= v(5, 0.75, 3.5))
            block = (along.abs() <= v(6, 2, 9)) & (across.abs() <= v(7, 2, 9))
            disc = radius <= v(8, 2, 9)
            arc_radius = v(9, 4, 14)
            phase = torch.atan2(dy, dx) - angle
            phase = torch.remainder(phase, 2 * math.pi)
            arc = ((radius - arc_radius).abs() <= v(10, 0.75, 2.5)) & (phase <= v(11, 0.5, 2) * math.pi)
            # convex polygon: intersection of 5 half-planes, inside a circle
            size = v(6, 4, 12)
            poly = radius <= size
            normals = r(5, m) * 2 * math.pi
            offsets = r(5, m) * 0.6 + 0.4
            for j in range(5):
                a = normals[j][:, None, None]
                poly &= (dx * a.cos() + dy * a.sin()) <= offsets[j][:, None, None] * size
            kind = torch.where(manhattan[:, None, None], kind % 2, kind)  # Manhattan layouts use only bars and blocks
            part = torch.where(kind == 0, bar, torch.where(kind == 1, block, torch.where(kind == 2, disc, torch.where(kind == 3, arc, poly))))
            part &= (k < count)[:, None, None]
            subtract = (r(m) < 0.2)[:, None, None] & (k > 0)
            target = torch.where(subtract, target & ~part, target | part)
        out.append(target)
    return _frame(torch.cat(out).float())


def gratings(n, seed, device):
    """Training only: broken gratings. Parallel lines cut into
    segments, so line ends face each other across gaps of 2.5-6 px, with no junctions. Pitch 6-14 px,
    line width 1.5-4 px, segments 5-25 px; half the layouts rotated, half staggered (alternate lines
    shifted by half a period)."""
    g = torch.Generator(device).manual_seed(seed)
    r = lambda: torch.rand(n, generator=g, device=device)[:, None, None]
    x, y = _grid(device)
    pitch, width, segment, gap = 6 + 8 * r(), 1.5 + 2.5 * r(), 5 + 20 * r(), 2.5 + 3.5 * r()
    width = torch.minimum(width, pitch - 2)
    angle = torch.where(r() < 0.5, (r() < 0.5).float() * math.pi / 2, math.pi * r())
    cx, cy = 4 * (r() - 0.5), 4 * (r() - 0.5)
    along = (x - cx) * angle.cos() + (y - cy) * angle.sin()
    across = (y - cy) * angle.cos() - (x - cx) * angle.sin()
    line = torch.round(across / pitch)
    on_line = (across - line * pitch).abs() <= width / 2
    period = segment + gap
    phase = torch.where(r() < 0.5, torch.remainder(line, 2) * period / 2, period * r())
    on_segment = torch.remainder(along + phase, period) < segment
    return _frame((on_line & on_segment).float())


def _frame(target):
    edge = 31
    x, y = _grid(target.device)
    return target * ((x.abs() <= edge) & (y.abs() <= edge)).float()


BIG = 25  # a solid disc this wide fits in none of the official layouts (their largest is 19); rotation does not matter for a disc
BUFFER = 21  # training streams drop every layout where a disc this wide fits: a margin to the held-out region, above every official layout


def disc_fits(target, diameter):
    """True where a solid disc of this diameter (pixels) fits inside the pattern."""
    r = (diameter - 1) / 2
    c = torch.arange(diameter, device=target.device, dtype=torch.float32) - r
    disc = ((c[None, :] ** 2 + c[:, None] ** 2) <= r * r + 1e-6).float()
    inside = F.conv2d((target > 0).float()[:, None], disc[None, None], padding=diameter // 2)[:, 0]
    return (inside >= disc.sum() - 0.5).flatten(1).any(1)


def regimes(n, seed, device):
    """Extrapolation test: solid areas wider than BIG, where the wide halo matters most.

    (a) a large pad with a thin line 2-5 px beside it, (b) a large pad with small holes,
    (c) an L-shaped large pad with thin lines along its inner corner.
    """
    g = np.random.default_rng(seed)
    x, y = _grid(device)
    out = torch.zeros(n, W, W, dtype=torch.bool, device=device)
    for i in range(n):
        kind = i % 3
        angle = g.uniform(0, math.pi) if g.random() < 0.5 else 0.0
        u, v = x * math.cos(angle) + y * math.sin(angle), y * math.cos(angle) - x * math.sin(angle)
        if kind == 0:
            pad, w, gap = g.uniform(24, 34), g.uniform(1.4, 3), g.uniform(2, 5)
            cu, cv = g.uniform(-4, 4), g.uniform(-4, 4)
            out[i] |= _box(u, v, cu, cv, pad, pad)
            side = 1 if g.random() < 0.5 else -1
            out[i] |= _box(u, v, cu, cv + side * (pad / 2 + gap + w / 2), pad + g.uniform(0, 14), w)
        elif kind == 1:
            pad = g.uniform(32, 50)
            out[i] |= _box(u, v, 0, 0, pad, pad)
            for _ in range(int(g.integers(2, 6))):
                out[i] &= ~((u - g.uniform(-pad / 3, pad / 3)) ** 2 + (v - g.uniform(-pad / 3, pad / 3)) ** 2 <= g.uniform(1.5, 4) ** 2)
        else:
            arm, w = g.uniform(24, 30), g.uniform(1.4, 3)
            out[i] |= _box(u, v, -6, 0, arm, 50) | _box(u, v, 6, 14, 40, arm - 4)
            for k in range(int(g.integers(1, 3))):
                out[i] |= _box(u, v, 6 + arm / 2 - 6 + 3 + w / 2 + 4 * k, -12, w, 18)
    return _frame(out.float())


def dev_regimes(n, seed, device):
    """Development stand-in for `regimes`, built differently: (a) a comb of thin fingers on a large pad,
    (b) a large pad with slots, (c) a large disk inside a thin ring."""
    g = np.random.default_rng(seed)
    x, y = _grid(device)
    out = torch.zeros(n, W, W, dtype=torch.bool, device=device)
    for i in range(n):
        kind = i % 3
        if kind == 0:
            pad, finger, pitch = g.uniform(22, 28), g.uniform(1.4, 2.6), g.uniform(5, 8)
            out[i] |= _box(x, y, 0, -16, 56, pad)
            for k in range(-3, 4):
                out[i] |= _box(x, y, k * pitch, -16 + pad / 2 + 9, finger, 18)
        elif kind == 1:
            pad = g.uniform(32, 50)
            out[i] |= _box(x, y, 0, 0, pad, pad)
            for k in range(int(g.integers(1, 4))):
                out[i] &= ~_box(x, y, g.uniform(-pad / 4, pad / 4), g.uniform(-pad / 4, pad / 4), g.uniform(2, 3), g.uniform(8, 16))
        else:
            r, w, gap = g.uniform(14, 19), g.uniform(1.4, 3), g.uniform(2, 5)
            d = torch.hypot(x, y)
            out[i] |= (d <= r) | ((d > r + gap) & (d <= r + gap + w))
    return _frame(out.float())


def _only_held_out(make):
    """Draw until n layouts lie in the extrapolation region. Deterministic for a seed."""
    def draw(n, seed, device):
        kept, attempt = [], 0
        while sum(len(k) for k in kept) < n:
            batch = make(2 * n, seed + 7919 * attempt, device)
            kept.append(batch[held_out(batch)])
            attempt += 1
        return torch.cat(kept)[:n]
    return draw


UNSEEN = {
    "crosses": lambda n, seed, device: random_layouts(n, torch.Generator(device).manual_seed(seed), families=("crosses",), rotate=False),
    "dev_regimes": _only_held_out(dev_regimes),
    "glyphs": glyphs,
    "regimes": _only_held_out(regimes),
}
SEEDS = {"crosses": 21, "dev_regimes": 22, "glyphs": 31, "regimes": 32}  # the first two for development; the gates drew fresh seeds


def held_out(target):
    """True where a layout falls in the extrapolation region: a solid disc of diameter BIG fits."""
    return disc_fits(target, BIG)


def too_close_for_training(target):
    """Training streams drop these: a disc of diameter BUFFER fits, which keeps a margin to the held-out region."""
    return disc_fits(target, BUFFER)


def layout_hash(target):
    """Stable across processes (Python's hash() is salted)."""
    return hashlib.blake2b(target.bool().cpu().numpy().tobytes(), digest_size=16).hexdigest()


def evaluation_hashes(device="cpu"):
    """Hashes of every evaluation layout (all splits), so training can drop identical ones."""
    return {layout_hash(t) for split in SPLITS for t in seen(split, device).target}


def unseen(name, n, device, seed=None):
    """n layouts of an unseen generator with their own processes; one seed gives both."""
    seed = SEEDS[name] if seed is None else seed
    target = UNSEEN[name](n, seed, device)
    process, noise = processes(n, seed + 1000, device)
    return Problem(target, process, noise, [(name, seed * 100000 + i) for i in range(n)])
