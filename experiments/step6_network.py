"""Step 6: what the network adds to the physics solver.

    uv run python experiments/step6_network.py

Two networks, trained by src/train.py without example doses:
  best_print  the dose with the best print
  writable    the dose an instrument with a 0.1 us minimum dwell can write, quickly

Each is compared with the solver at the same number of solver steps.
Validation layouts, plus crosses, which neither network has seen. Writes
results/step6/ and results/figs/step6/.
"""
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import step1_compare_losses as step1  # first: it makes src importable
import baseline
from baseline import NOMINAL, geometry
from digital_twin import execute, v2
from losses import SquaredHinge
from margin_solver import solve
from network import DosePredictor, random_layouts, random_processes
from process_model import ProcessModel, parameters
from sparse_dose import snap_to_instrument, solve_sparse
from step1_figures import BASE, INK, NEW, PRINT_MAP, RULE

OUT, FIGS = step1.ROOT / "results" / "step6", step1.ROOT / "results" / "figs" / "step6"
LOSS, SLOW = SquaredHinge(0.05), v2.Instrument(min=0.1)
STEPS = (0, 5, 10, 20, 35, 75, 150, 300, 600, 1200)
START = {"print": "Network, then solver", "writable": "Network, then re-solve"}
ORANGE = "#f47230"


def load(name, device):
    net = DosePredictor().to(device)
    net.load_state_dict(torch.load(step1.ROOT / "checkpoints" / f"{name}.pt", weights_only=True, map_location=device)["model"])
    return net.eval()


def layouts(device):
    sets = {f.capitalize(): torch.as_tensor(np.stack([geometry(f, s) for s in range(1000, 1032)]), device=device, dtype=torch.float32) for f in ("lines", "dots", "rings")}
    return sets | {"Crosses (unseen)": random_layouts(32, torch.Generator(device).manual_seed(1), families=("crosses",), rotate=False)}


def refine(model, target, dose, steps):
    return dose if not steps else solve(model, target, LOSS, steps, initial=dose, step_factor=4.0 if steps <= 75 else 1.0)


def finish(model, target, dose, steps):
    """Fix the written points and solve their doses again for `steps` steps."""
    return dose if not steps else snap_to_instrument(model, target, LOSS, dose, SLOW, steps=steps)


def writable_from_scratch(model, target, steps):
    """The solver alone spends half of its steps on finding the points to write."""
    if not steps:
        return 1.6 * target
    half = steps // 2
    rounds = max(1, min(6, half // 10))
    return finish(model, target, solve_sparse(model, target, LOSS, 3e-4, rounds=rounds, steps=max(1, half // rounds)), steps - half)


@torch.no_grad()
def scores(device):
    """One row per layout, process condition, start and number of steps."""
    print_net, write_net, rows = load("best_print", device), load("writable", device), []
    for family, target in layouts(device).items():
        n = len(target)
        for condition in ("Nominal process", "Random processes"):
            if condition == "Nominal process":
                process = {k: v.expand(n) for k, v in parameters(NOMINAL, device, torch.float32).items()}
            else:
                process = random_processes(n, torch.Generator(device).manual_seed(2))
            model, exact = ProcessModel(**process), ProcessModel(**{k: v.double() for k, v in process.items()})

            def record(task, method, steps, dose):
                run = execute(dose.double(), SLOW) if task == "writable" else None
                got = step1.iou(exact, dose.double() if run is None else run.delivered, target).tolist()
                rows.extend(dict(task=task, family=family, condition=condition, method=method, steps=steps, layout=i, iou=v,
                                 time_us="" if run is None else run.time_us[i].item()) for i, v in enumerate(got))

            start_print, start_write, physics = print_net(target, process), write_net(target, process), baseline.physics_inverse(model, target)
            for steps in STEPS:
                record("print", START["print"], steps, refine(model, target, start_print, steps))
                record("print", "Solver alone", steps, refine(model, target, 1.6 * target, steps))
                record("writable", START["writable"], steps, finish(model, target, start_write, steps))
                record("writable", "Solver alone", steps, writable_from_scratch(model, target, steps))
            for task in START:
                record(task, "Physics-35", 35, physics)
    return rows


@torch.no_grad()
def timings():
    """Milliseconds per layout: one layout on one CPU thread, and a batch of 1024 on the GPU."""
    out = []
    torch.set_num_threads(1)
    target = layouts("cpu")["Dots"][:1]
    for device, batch in (("cpu", 1), ("cuda", 1024)):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        wait = torch.cuda.synchronize if device == "cuda" else lambda: None
        net, t = load("writable", device), target.repeat(batch, 1, 1).to(device)
        process = {k: v.expand(batch) for k, v in parameters(NOMINAL, device, torch.float32).items()}
        model = ProcessModel(**process)
        for name, call in (("network", lambda: net(t, process)), ("35 solver steps", lambda: solve(model, t, LOSS, 35))):
            for _ in range(3):
                call()
            wait()
            start = perf_counter()
            for _ in range(10):
                call()
            wait()
            out.append(dict(device=device, batch=batch, what=name, ms_per_layout=1e3 * (perf_counter() - start) / 10 / batch))
    return out


def mean(rows, field="iou", **where):
    return float(np.mean([r[field] for r in rows if all(r[k] == v for k, v in where.items())]))


def curves(rows):
    families = list(dict.fromkeys(r["family"] for r in rows))
    fig, axes = plt.subplots(2, len(families), figsize=(16, 7.4), sharex=True, sharey=True, layout="constrained")
    x = np.arange(len(STEPS))
    for line, task in zip(axes, START):
        for ax, family in zip(line, families):
            for method, color, label in (("Solver alone", ORANGE, "Solver alone"), (START[task], NEW, "Network start")):
                for condition, style in (("Nominal process", dict(lw=2, marker="o", ms=5, label=label)), ("Random processes", dict(lw=1.5, ls=(0, (3, 2))))):
                    ax.plot(x, [mean(rows, task=task, family=family, condition=condition, method=method, steps=s) for s in STEPS], color=color, **style)
            ax.plot(STEPS.index(35), mean(rows, task=task, family=family, condition="Nominal process", method="Physics-35"), "X", ls="", ms=10, color=BASE, mec=INK, label="Physics-35")
            ax.set(ylim=(0, 1.02), xticks=x, xticklabels=STEPS)
            ax.grid(axis="y", color=RULE, lw=0.8)
    for ax, family in zip(axes[0], families):
        ax.set_title(family, loc="left", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Best print\nMean IoU", color=INK)
    axes[1, 0].set_ylabel("Writable dose, minimum dwell 0.1 µs\nDelivered mean IoU", color=INK)
    for ax in axes[1]:
        ax.set_xlabel("Solver steps")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("A network start against the solver alone (solid: nominal process, dashed: random processes)", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


@torch.no_grad()
def examples(device):
    sets, net = layouts(device), load("writable", device)
    bowtie = torch.as_tensor(geometry("bowtie", 5), device=device, dtype=torch.float32)  # not an official test seed
    cases = {"Dots": sets["Dots"][3], "Rings": sets["Rings"][3], "Crosses (unseen)": sets["Crosses (unseen)"][6], "Bowtie (unseen)": bowtie}
    target = torch.stack(list(cases.values()))
    model_args = {k: v.expand(len(target)) for k, v in parameters(NOMINAL, device, torch.float32).items()}
    model = ProcessModel(**model_args)
    raw = net(target, model_args)
    doses = {"Physics-35": baseline.physics_inverse(model, target), "Network, one pass": raw, "Network + 35 steps": finish(model, target, raw, 35)}
    fig, axes = plt.subplots(len(cases), 7, figsize=(16.5, 2.5 * len(cases)), layout="constrained")
    for i, (name, t) in enumerate(cases.items()):
        axes[i, 0].imshow(t.cpu(), cmap=ListedColormap(["#15140f", "#e9e6dc"]), origin="lower")
        axes[i, 0].set_ylabel(name, color=INK)
        for k, dose in enumerate(doses.values()):
            delivered = execute(dose.double(), SLOW).delivered
            printed, wanted = model(delivered.float())[i] >= 1, t > 0
            image = axes[i, 1 + 2 * k].imshow(delivered[i].cpu(), cmap="cividis", vmin=0, vmax=4, origin="lower")
            error = torch.where(wanted, torch.where(printed, 1, 2), torch.where(printed, 3, 0))
            axes[i, 2 + 2 * k].imshow(error.cpu(), cmap=PRINT_MAP, vmin=-0.5, vmax=3.5, origin="lower")
            axes[i, 2 + 2 * k].set_xlabel(f"IoU {((printed & wanted).sum() / (printed | wanted).sum()).item():.2f}", color=INK)
    for ax, title in zip(axes[0], ("Target", *(x for name in doses for x in (name, "Print")))):
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.4, label="Delivered dose")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(PRINT_MAP.colors[1:], ("Correct", "Missed", "Extra"))], loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Delivered doses on an instrument with a 0.1 µs minimum dwell", x=0.01, ha="left", fontsize=14, fontweight="bold")
    return fig


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = scores(device)
    for folder in (OUT, FIGS):
        folder.mkdir(parents=True, exist_ok=True)
    step1.write(rows, OUT / "network.csv")
    for name, fig in (("1_network_start.png", curves(rows)), ("2_delivered_examples.png", examples(device))):
        fig.savefig(FIGS / name, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    for task, start in START.items():
        for condition in ("Nominal process", "Random processes"):
            print(f"\n{task}, {condition}".ljust(45) + "steps" + "".join(f"{s:7d}" for s in STEPS))
            for family in dict.fromkeys(r["family"] for r in rows):
                for method in (start, "Solver alone"):
                    print(f"  {family:18s}{method:30s}" + "".join(f"{mean(rows, task=task, family=family, condition=condition, method=method, steps=s):7.3f}" for s in STEPS))
    times = timings()
    step1.write(times, OUT / "timings.csv")
    for t in times:
        print(f"{t['device']}, batch {t['batch']}: {t['what']} {t['ms_per_layout']:.4f} ms per layout")


if __name__ == "__main__":
    main()
