"""Train PointNet on labels from the physics solver started at the network's own proposals.

The three kept networks were trained on a GPU with (seed 0, 1, 2):

    uv run python src/train_points.py --arch unet_m --rounds 3 --epochs 40 --official-share 0.4 \
        --composite-share 0.25 --grating-share 0.15 --hard-share 0.35 --soft-eval --seed 0 --out checkpoints/next/m2_unet_m_gh_s0.pt

Rounds (DAgger-like):
  0. labels = the default full method from its usual start (no network yet)
  r. labels = the default full method started at the current network's proposal;
     a label is replaced only when the new one has a higher expected IoU plus IoU
     and writes in at most 1.03 times the round-0 label's time, so labels never get worse.
Between rounds the network is trained on the pool: weighted cross-entropy on
which points are written (a missed point costs more than an extra one) and an
L1 loss on the doses of the written points. With --hard-share, part of each batch
is drawn by the gap between a layout's label and what the network reaches.
Training layouts: official generators at seeds >= 100000, the random families of
network.py (no crosses), random composites and broken gratings. Layouts where a
disc of BUFFER px fits are dropped (a margin to the held-out region), and so is
every layout identical to one of the selection, gate or test layouts. The
checkpoint kept is the round whose network does best on the selection set.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import fast_solver as fast
from baseline import geometry
from datasets import SEEN, composites, evaluation_hashes, gratings, layout_hash, processes, seen, too_close_for_training
from network import TRAIN_FAMILIES, random_layouts
from point_network import ARCHITECTURES, PointNet
from problems import HIGH, LOW, Problem, score
from route import run_network

ROOT = Path(__file__).resolve().parents[1]
TEACHER = dict(rounds=5, steps=600, final=200, penalty=3e-4)  # the default full method: the gates' reference
SOFT = dict(start="soft", rounds=1, steps=110, final=10, penalty=1.5e-3, rate=0.05)  # the deployment the kept round was chosen under
SLACK = 1.03  # labels may write at most this much longer than the round-0 label


def training_layouts(n, seed, device, official_share=0.5, composite_share=0.0, grating_share=0.0):
    """Official notebook families at seeds from 100000 on, the random families of network.py, random
    composites of bars, blocks, discs, arcs and polygons, and broken gratings; held-out region removed."""
    k = int(n * official_share)
    names = [(SEEN[i % len(SEEN)], 100000 + seed * 1000003 + i) for i in range(k)]
    official = torch.as_tensor(np.stack([geometry(f, s % 2**31) for f, s in names]), device=device, dtype=torch.float32)
    assert "crosses" not in TRAIN_FAMILIES
    c, b = int(n * composite_share), int(n * grating_share)
    extra = random_layouts(2 * (n - k - c - b), torch.Generator(device).manual_seed(seed), families=TRAIN_FAMILIES, rotate=True)
    extra = extra[~too_close_for_training(extra)][: n - k - c - b]
    names += [("random", i) for i in range(len(extra))]
    if c:
        mixed = composites(2 * c, 70000 + seed, device)
        mixed = mixed[~too_close_for_training(mixed) & (mixed.flatten(1).sum(1) >= 20)][:c]
        names += [("composite", i) for i in range(len(mixed))]
        extra = torch.cat([extra, mixed])
    if b:
        broken = gratings(2 * b, 90000 + seed, device)
        broken = broken[broken.flatten(1).sum(1) >= 20][:b]
        names += [("grating", i) for i in range(len(broken))]
        extra = torch.cat([extra, broken])
    target = torch.cat([official, extra])
    banned, close = evaluation_hashes(), too_close_for_training(target).tolist()
    keep = [i for i, t in enumerate(target) if not close[i] and layout_hash(t) not in banned]
    print(f"training layouts: {len(keep)} of {len(target)} kept ({len(target) - len(keep)} too close to the held-out region or identical to an evaluation layout)", flush=True)
    target, names = target[keep], [names[i] for i in keep]
    process, noise = processes(len(target), 50000 + seed, device)
    return Problem(target, process, noise, names)


@torch.no_grad()
def teacher(problem, initial=None, chunk=1024):
    out = []
    for i in range(0, len(problem), chunk):
        part = problem.subset(range(i, min(i + chunk, len(problem))))
        start = None if initial is None else initial[i : i + chunk]
        out.append(fast.plan(part.model(), part.target, part.noise, initial=start, **TEACHER))
    return torch.cat(out)


def value(problem, dose):
    s = score(problem, dose)
    return s["expected"] + s["iou"], s["time_us"], s["iou"], s["expected"]


def accept(new, best, cap, guard=2e-4):
    """Replace a label only if expected IoU + IoU rises, neither score falls by more than `guard`,
    and the writing time stays within the cap (Pareto-safe updates)."""
    return (new[0] > best[0]) & (new[1] <= cap) & (new[2] >= best[2] - guard) & (new[3] >= best[3] - guard)


@torch.no_grad()
def propose(net, problem, chunk=1024):
    net.eval()
    out = [PointNet.proposal(*net(part.target, part.process, part.noise, part.model())) for part in problem.chunks(chunk)]
    net.train()
    return torch.cat(out)


@torch.no_grad()
def evaluate(net, problem, finish=150, soft=False):
    """Two deployments: polish on the network's points, and a short re-solve that may move them.
    With soft=True (as the kept networks were trained) the re-solve is SOFT: a soft start, then 1 x 110 + 10;
    otherwise the first network's thresholded 2 x 75 + 75. The soft deployment runs the network as it is left
    by propose(), in training mode (on a GPU: its forward pass in bfloat16). The kept networks' rounds were
    chosen this way, so it is left as it was."""
    proposal = propose(net, problem)
    out = {}
    for name, dose in (("fixed", fast.refine(problem.model(), problem.target, proposal, finish, noise=problem.noise)),
                       ("resolve", deploy_soft(net, problem) if soft else fast.resolve(problem.model(), problem.target, problem.noise, proposal, 2, 75, 75))):
        out |= {f"{name}_{k}": v.mean().item() for k, v in score(problem, dose).items()}
    return out


@torch.no_grad()
def deploy_soft(net, problem, chunk=4096):
    return torch.cat([run_network(part, SOFT, net(part.target, part.process, part.noise, part.model())) for part in problem.chunks(chunk)])


def margin_to_bars(got, reference):
    """Smallest distance above the first speed gate's bars (selection set): IoU -0.002, expected -0.002, writing x1.03."""
    return min(got["resolve_iou"] - reference["iou"] + 0.002, got["resolve_expected"] - reference["expected"] + 0.002,
               (1.03 * reference["time_us"] - got["resolve_time_us"]) / 300)


def fit(net, pool, labels, epochs, lr, batch=256, miss_weight=2.0, seed=0, sampling=None):
    """sampling (optional): a probability per pool layout, for drawing hard examples more often."""
    written = (labels > 0).float()
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(pool) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator(pool.target.device).manual_seed(seed)
    for step in range(steps):
        if sampling is None:
            index = torch.randint(len(pool), (batch,), generator=g, device=pool.target.device)
        else:  # hard examples: a share of each batch drawn by the gap to the label
            index = torch.multinomial(sampling, batch, replacement=True, generator=g)
        part = pool.subset(index)
        logit, dose = net(part.target, part.process, part.noise, part.model())
        w = written[index]
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, w, pos_weight=torch.tensor(miss_weight, device=w.device))
        l1 = ((dose - labels[index]).abs() * w).sum() / w.sum().clamp(min=1) / (HIGH - LOW)
        loss = bce + l1
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimiser.step()
        schedule.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=int, default=32768)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arch", default="unet_m", choices=list(ARCHITECTURES))
    parser.add_argument("--composite-share", type=float, default=0.0)
    parser.add_argument("--official-share", type=float, default=0.5)
    parser.add_argument("--later-lr", type=float, default=0.25, help="learning rate after round 0, as a share of --lr")
    parser.add_argument("--grating-share", type=float, default=0.0)
    parser.add_argument("--hard-share", type=float, default=0.0, help="share of each batch drawn by the gap between label and network (rounds >= 1)")
    parser.add_argument("--soft-eval", action="store_true", help="keep the round that is best under the soft-start deployment")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "next" / "points.pt")
    args = parser.parse_args()
    device = "cuda"
    torch.manual_seed(args.seed)
    pool = training_layouts(args.pool, args.seed, device, args.official_share, args.composite_share, args.grating_share)
    check = seen("selection", device)
    reference = {k: v.mean().item() for k, v in score(check, teacher(check)).items()}
    net = PointNet(**ARCHITECTURES[args.arch]).to(device, memory_format=torch.channels_last)
    history, began, best_margin, sampling = [], time.perf_counter(), -1e9, None
    labels = teacher(pool)
    best = value(pool, labels)
    cap = SLACK * best[1]
    print(f"round 0: {len(pool)} layouts, labels from the usual start: expected + IoU {best[0].mean():.4f}  ({time.perf_counter() - began:.0f} s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for r in range(args.rounds + 1):
        loss = fit(net, pool, labels, args.epochs, args.lr if r == 0 else args.lr * args.later_lr, seed=args.seed * 100 + r, sampling=sampling)
        got = evaluate(net, check, soft=args.soft_eval)
        margin = margin_to_bars(got, reference)
        history.append(dict(round=r, loss=loss, margin=margin, seconds=time.perf_counter() - began, **got))
        print(f"round {r}: loss {loss:.4f}; selection: fixed points + 150: expected {got['fixed_expected']:.4f} IoU {got['fixed_iou']:.4f} {got['fixed_time_us']:.1f} us | "
              f"{'soft 1x110+10' if args.soft_eval else 're-solve 2x75+75'}: expected {got['resolve_expected']:.4f} IoU {got['resolve_iou']:.4f} {got['resolve_time_us']:.1f} us | margin to the bars {margin:+.4f}  ({history[-1]['seconds']:.0f} s)", flush=True)
        if margin > best_margin:
            best_margin = margin
            torch.save({"model": net.state_dict(), "round": r, "arch": args.arch, "args": {k: str(v) for k, v in vars(args).items()}, "teacher": TEACHER}, args.out)
        if r == args.rounds:
            break
        anchored = teacher(pool, initial=propose(net, pool))
        new = value(pool, anchored)
        better = accept(new, best, cap)
        labels[better] = anchored[better]
        best = tuple(torch.where(better, a, b) for a, b in zip(new, best))
        if args.hard_share > 0:
            net.eval()
            gap = (best[0] - value(pool, deploy_soft(net, pool))[0]).clamp(min=0)
            net.train()
            sampling = (1 - args.hard_share) / len(pool) + args.hard_share * gap / gap.sum().clamp(min=1e-9)
            print(f"round {r + 1}: hard-example sampling, mean gap {gap.mean():.4f}, top tenth carries {gap.sort(descending=True).values[: len(gap) // 10].sum() / gap.sum().clamp(min=1e-9):.0%}", flush=True)
        print(f"round {r + 1}: anchored labels better for {better.float().mean():.1%} of layouts; pool expected + IoU {best[0].mean():.4f}", flush=True)
    args.out.with_suffix(".json").write_text(json.dumps(dict(reference=reference, history=history), indent=2) + "\n")


if __name__ == "__main__":
    main()
