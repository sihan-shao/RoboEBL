"""Settings run on a Problem: physics alone at a step budget, and the fast route (network output, short re-solve).
A setting is a dict from the frozen plans in results/next/: rounds, steps, final, penalty, rate, start."""
import torch

import fast_solver as fast


@torch.no_grad()
def run_physics(problem, s):
    assert s["start"] in ("plain", "shifted"), "the starts the kept settings use"
    initial = fast.shifted_start(problem.process, problem.target) if s["start"] == "shifted" else None
    return fast.plan(problem.model(), problem.target, problem.noise, s["rounds"], s["steps"], s["final"], s["penalty"], initial=initial, rate=s["rate"])


@torch.no_grad()
def run_network(problem, s, out, model=None):
    """The fast route. out: the network's (logit, dose). Soft start, re-solve, fix the points, polish.
    `model` is the problem's process model if the caller has built it already (the network needs it too)."""
    assert s["start"] == "soft", "the only start the kept settings use"
    proposal, seed = fast.soft_start(*out)
    return fast.resolve(problem.model() if model is None else model, problem.target, problem.noise, proposal, s["rounds"], s["steps"], s["final"], s["penalty"],
                        first_seed=seed, rate=s["rate"])
