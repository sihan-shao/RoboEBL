"""A network that reads a calibration print and proposes the process, as the start of Calibrator's Newton fit.

The fit starts on a coarse grid and needs a dozen or more Newton steps from there, each of them costly. The
network's proposal is close enough that a few steps remain. It only proposes: the answer is still the maximum
of the same likelihood, and where the coarse grid contradicts the proposal the grid's start is used
(Calibrator.choose_start).

    uv run python src/calibration_network.py --out checkpoints/unknown/calibration_s0.pt   # train on simulated prints

It is trained on prints simulated with the model the calibration fits, over ranges wider than the calibration
pattern was designed for, and with three things the fitted model lacks, so that the proposal does not depend
on them being absent: another halo width, noise that is correlated between pixels, and misread pixels.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from calibration import NAMES
from process_model import ProcessModel, _blur

ROOT = Path(__file__).resolve().parents[1]
# What it is trained on, as physical values: (low, high). Gain, core, fraction and noise are drawn evenly in their logarithm.
RANGES = dict(gain=(0.72, 1.35), core=(0.7, 1.7), fraction=(0.08, 0.36), dx=(-2.0, 6.0), dy=(-5.0, 3.0), noise=(0.01, 0.16),
              astigmatism=(-0.22, 0.22), creep_x=(-2.2, 2.2), creep_y=(-2.2, 2.2))
LOG = ("gain", "core", "fraction", "noise")
HALO, LENGTHS, MISREAD = (9.0, 18.0), (0.0, 0.0, 1.5, 3.0, 4.5), 0.005  # outside the fitted model: halo width, noise correlation (pixels), misread pixels
# How finely each fitting coordinate matters: about one standard deviation of a fit to one print. The loss counts errors in these units.
FINE = (0.01, 0.03, 0.05, 0.04, 0.04, 0.1, 0.008, 0.06, 0.06)
PAD = 16


def draw(n, generator):
    """Processes to simulate: fitting coordinates (n, 9), and what the fit does not model: halo width, noise length, misread share."""
    device = generator.device
    u = torch.rand(n, len(NAMES) + 2, generator=generator, device=device)
    columns = []
    for i, name in enumerate(NAMES):
        low, high = (math.log(v) for v in RANGES[name]) if name in LOG else RANGES[name]
        columns.append(low + (high - low) * u[:, i])
    lengths = torch.tensor(LENGTHS, device=device)[torch.randint(len(LENGTHS), (n,), generator=generator, device=device)]
    return torch.stack(columns, 1), HALO[0] + (HALO[1] - HALO[0]) * u[:, -2], lengths, MISREAD * u[:, -1]


def simulate(dose, x, halo, length, misread, generator):
    """Prints (n, 80, 80) of `dose` under the processes `x`, with noise of correlation length `length` and a share of misread pixels."""
    value = {name: (x[:, i].exp() if name in LOG else x[:, i]) for i, name in enumerate(NAMES)}
    exposure = ProcessModel(halo=halo, **{k: v for k, v in value.items() if k != "noise"})(dose.expand(len(x), *dose.shape))  # one dose per process: far less memory
    n, size = len(x), dose.shape[-1] + 2 * PAD
    white = torch.randn(n, size, size, generator=generator, device=x.device)
    smooth = _blur(length.clamp(min=0.05), torch.zeros_like(length), size, cut=False)  # 0.05 pixels: no smoothing
    field = smooth @ white @ smooth.mT
    field = (field / field.std((-2, -1), keepdim=True))[:, PAD:-PAD, PAD:-PAD]
    printed = exposure * (1 + value["noise"][:, None, None] * field) >= 1
    return printed ^ (torch.rand(printed.shape, generator=generator, device=x.device) < misread[:, None, None])


class CalibrationNet(nn.Module):
    """Print (n, 80, 80) to fitting coordinates (n, 9). The pattern is always the same one, so the network
    may learn where each of its features sits: the last layers see the whole field."""

    def __init__(self, dose, width=24):
        super().__init__()
        self.register_buffer("dose", dose.float() / 4)
        low, high = (torch.tensor([(math.log(RANGES[k][j]) if k in LOG else RANGES[k][j]) for k in NAMES]) for j in (0, 1))
        self.register_buffer("centre", (low + high) / 2)
        self.register_buffer("spread", (high - low) / 2)
        down = lambda i, o: (nn.Conv2d(i, o, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.SiLU())
        w = width
        self.body = nn.Sequential(nn.Conv2d(2, w, 3, padding=1), nn.SiLU(), *down(w, w * 4 // 3), *down(w * 4 // 3, 2 * w), *down(2 * w, w * 8 // 3), *down(w * 8 // 3, 4 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(4 * w * 25, 256), nn.SiLU(), nn.Linear(256, len(NAMES)))

    def forward(self, printed):
        seen = torch.stack([2 * printed.float() - 1, self.dose.expand(printed.shape)], 1)
        return self.centre + self.spread * self.head(self.body(seen))


def load(path, device="cpu"):
    saved = torch.load(path, weights_only=True, map_location=device)
    net = CalibrationNet(saved["model"]["dose"] * 4, saved["width"]).to(device)
    net.load_state_dict(saved["model"])
    return net.eval()


def loss(predicted, x):
    """Errors in units of FINE, squared when small and absolute when large."""
    return nn.functional.smooth_l1_loss((predicted - x) / predicted.new_tensor(FINE), torch.zeros_like(x), beta=3.0)


def main():
    from pattern_design import SLOW_PATTERN
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pattern", type=Path, default=SLOW_PATTERN, help="the delivered calibration dose (.npy)")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", type=Path, default=None, help="prints with a reference fit (.pt with 'prints' and 'mean'), to report how close the proposals are")
    a = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    generator = torch.Generator(device).manual_seed(a.seed)
    dose = torch.from_numpy(np.load(a.pattern)).float().to(device)
    net = CalibrationNet(dose, a.width).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, a.lr, total_steps=a.steps, pct_start=0.05)
    check = None if a.check is None else torch.load(a.check, map_location=device)
    fine, began = torch.tensor(FINE, device=device), time.time()
    print(f"{sum(p.numel() for p in net.parameters())} weights, {a.steps} steps of {a.batch} prints, on {device}", flush=True)
    for step in range(1, a.steps + 1):
        with torch.no_grad():
            x, halo, length, misread = draw(a.batch, generator)
            printed = simulate(dose, x, halo, length, misread, generator)
        value = loss(net(printed), x)
        optimiser.zero_grad(set_to_none=True)
        value.backward()
        optimiser.step()
        schedule.step()
        if step % 2000 == 0 or step == a.steps:
            net.eval()
            with torch.no_grad():
                x, halo, length, misread = draw(2048, torch.Generator(device).manual_seed(10**6))
                off = ((net(simulate(dose, x, halo, length, misread, torch.Generator(device).manual_seed(10**6 + 1))) - x).abs() / fine).median(0).values
                line = f"step {step:6d}  {time.time() - began:5.0f} s  loss {value.item():.3f}  median error in fine units: " + " ".join(f"{n} {v:.1f}" for n, v in zip(NAMES, off.tolist()))
                if check is not None:
                    away = ((net(check["prints"]) - check["mean"].float()).abs() / fine).median(0).values
                    line += "  | from the reference fits: " + " ".join(f"{v:.1f}" for v in away.tolist())
            print(line, flush=True)
            net.train()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), width=a.width, args={k: str(v) for k, v in vars(a).items()}), a.out)
    print(f"saved {a.out} after {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
