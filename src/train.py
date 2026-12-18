"""Train the dose predictor through the simulator, without example doses.

    uv run python src/train.py --steps 30000                    # dose with the best print
    uv run python src/train.py --steps 30000 --minimum-dwell 0.1   # dose the instrument can write, quickly

Each step draws new layouts and new processes, predicts doses, optionally
refines them with a few differentiable solver steps, and lowers the loss of the
print they give. Crosses, bowties and all evaluation seeds stay unseen.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from baseline import NOMINAL, geometry
from digital_twin import execute, execute_straight_through, v2, writing_time
from losses import SquaredHinge, soft_iou
from margin_solver import solve
from network import DosePredictor, random_layouts, random_processes
from process_model import ProcessModel, parameters

ROOT = Path(__file__).resolve().parents[1]


def print_loss(exposure, target, margin=0.05, sharpness=24.0):
    """Hinge for a steady signal everywhere, soft IoU for the score itself."""
    return SquaredHinge(margin).value(exposure, target).mean() * 20 + (1 - soft_iou(exposure, target, sharpness)).mean()


def writing_loss(dose, target, process, instrument, time_weight=0.15):
    """Print loss of the dose the instrument delivers, plus the writing time relative to 300 us."""
    delivered = execute_straight_through(dose, instrument)
    return print_loss(ProcessModel(**process)(delivered), target) + time_weight * writing_time(dose, instrument).mean() / 300


def predict(net, target, process, refine=0, margin=0.05, differentiable=False, step_factor=4.0):
    """Network dose, followed by `refine` solver steps."""
    dose = net(target, process)
    if not refine:
        return dose
    return solve(ProcessModel(**process), target, SquaredHinge(margin), refine, initial=dose, step_factor=step_factor, differentiable=differentiable)


def iou(exposure, target):
    printed, wanted = exposure >= 1, target > 0
    return (printed & wanted).sum((-2, -1)) / (printed | wanted).sum((-2, -1)).clamp(min=1)


@torch.no_grad()
def validate(net, device, refine=0, instrument=None):
    """Mean IoU per family: nominal process, then random processes. Validation seeds and an unseen family.

    With an instrument, the delivered dose is scored and its writing time (us) is added.
    """
    net.eval()
    sets = {f: torch.as_tensor(np.stack([geometry(f, s) for s in range(1000, 1032)]), device=device, dtype=torch.float32) for f in ("lines", "dots", "rings")}
    sets["crosses (unseen)"] = random_layouts(32, torch.Generator(device).manual_seed(1), families=("crosses",), rotate=False)
    out = {}
    for name, target in sets.items():
        nominal = {k: v.expand(len(target)) for k, v in parameters(NOMINAL, device, torch.float32).items()}
        varied = random_processes(len(target), torch.Generator(device).manual_seed(2))
        doses = [predict(net, target, p, refine) for p in (nominal, varied)]
        if instrument is not None:
            runs = [execute(d.double(), instrument) for d in doses]
            doses = [run.delivered.float() for run in runs]
        out[name] = [iou(ProcessModel(**p)(d), target).mean().item() for p, d in zip((nominal, varied), doses)]
        if instrument is not None:
            out[name].append(runs[0].time_us.mean().item())
    net.train()
    return out


def train(steps, batch=256, refine=0, lr=2e-3, device="cuda", seed=0, start=None, report=2000, instrument=None):
    torch.manual_seed(seed)
    generator = torch.Generator(device).manual_seed(10_000 + seed)
    net = DosePredictor().to(device, memory_format=torch.channels_last)
    if start is not None:
        net.load_state_dict(start)
    average = {k: v.clone() for k, v in net.state_dict().items()}
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=device != "cpu")
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps, pct_start=0.05)
    began, history = time.perf_counter(), []
    for step in range(1, steps + 1):
        target, process = random_layouts(batch, generator), random_processes(batch, generator)
        dose = predict(net, target, process, refine, differentiable=True)
        loss = print_loss(ProcessModel(**process)(dose), target) if instrument is None else writing_loss(dose, target, process, instrument)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        with torch.no_grad():  # averaging the weights removes most of the step-to-step noise
            for k, v in net.state_dict().items():
                average[k].lerp_(v, 1 - 0.999 if step > 1000 else 1 - 0.99)
        if step % report == 0 or step == steps:
            keep = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(average)
            scores = validate(net, device, refine, instrument)
            net.load_state_dict(keep)
            history.append(dict(step=step, seconds=time.perf_counter() - began, loss=loss.item(), scores=scores))
            print(f"{step:6d} {history[-1]['seconds']:6.0f} s  loss {loss.item():.3f}  " + "  ".join(f"{k} " + "/".join(f"{v:.3f}" if v < 2 else f"{v:.0f}us" for v in values) for k, values in scores.items()), flush=True)
    net.load_state_dict(average)
    return net.eval(), history


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--refine", type=int, default=0, help="differentiable solver steps after the network")
    parser.add_argument("--minimum-dwell", type=float, help="train for doses this instrument can write (us)")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--start", type=Path, help="continue from this checkpoint")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "dose_predictor.pt")
    args = parser.parse_args()
    start = torch.load(args.start, weights_only=True)["model"] if args.start else None
    net, history = train(args.steps, args.batch, args.refine, args.lr, device="cuda" if torch.cuda.is_available() else "cpu", start=start,
                         instrument=v2.Instrument(min=args.minimum_dwell) if args.minimum_dwell is not None else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "refine": args.refine, "minimum_dwell": args.minimum_dwell}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(dict(steps=args.steps, batch=args.batch, refine=args.refine, minimum_dwell=args.minimum_dwell, lr=args.lr, history=history), indent=2) + "\n")


if __name__ == "__main__":
    main()
