# RoboEBL: Learned Proposals with a Differentiable Digital Twin for Robust Inverse Electron-Beam Lithography

Given a target pattern, RoboEBL finds the electron dose that prints it. A differentiable digital twin of the process does the planning, and two small networks make it fast.

Developed for the 2026 ML for Microscopy Hackathon, Challenge 3.21 (TwinLitho).

| Start here | |
|---|---|
| [`RoboEBL-summary.pdf`](RoboEBL-summary.pdf) | The two-page project summary |
| [Video on YouTube](https://www.youtube.com/watch?v=qZwaHKVKC1w) | The method in a narrated animation (2 min 28 s); the same file is [`RoboEBL_animation.mp4`](RoboEBL_animation.mp4) |
| [`demo.ipynb`](demo.ipynb) | A whole writing session under an unknown process, step by step (about 20 seconds on a CPU) |

**Contents:** [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#results) · [Challenge deliverables](#challenge-deliverables) · [Failure cases and limits](#failure-cases-and-limits) · [Reproduce](#reproduce) · [Repository layout](#repository-layout) · [License](#license)

## How it works

| Step | What the physics does | What a network adds |
|---|---|---|
| **1. Calibrate** | One designed test pattern is printed, and the process is fitted to what developed: gain, blur, backscatter, drift, astigmatism, creep and noise. | It proposes where the fit starts: 3.1 Newton steps instead of 10.0. |
| **2. Plan** | The dose is planned for the best expected score under the fitted process and its noise, within the doses the instrument can deliver. | It proposes which points to write: 124 solver steps instead of 3,200. |
| **3. Align** | A small mark is read before each layout to catch drift that happened after the calibration. The marks of a session are read together. | Nothing: reading a mark is a lookup. |

The networks only propose; the physics decides. Every step is differentiable, from the final print back to the calibration pattern.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), git and Linux (the lock file has no macOS build of PyTorch). No GPU is needed for the notebook or for rebuilding the tables.

```bash
git clone --recurse-submodules https://github.com/sihan-shao/RoboEBL.git
cd RoboEBL
uv sync
uv run jupyter lab demo.ipynb                 # the demo: a session under an unknown process
uv run python experiments/step7_report.py     # rebuilds the benchmark tables from the saved scores, a few seconds
```

The official TwinLitho code is a submodule and is never changed.

## Results

### Print quality

Mean IoU with the target ([`results/step7/summary.md`](results/step7/summary.md)):

| | Official Physics-35 | RoboEBL |
|---|---|---|
| Official held-out layouts | 0.320 | **0.985** |
| Official unseen bowties | 0.795 | **0.996** |
| Official process shift | 0.082 | 0.125 |
| The same after one calibration print, which the official protocol does not allow | | 0.984 |
| Delivered by a slow instrument | 0.283 | **0.988** |
| 64 unknown processes, slow instrument | 0.268 | **0.770** |
| The same with an alignment mark | | **0.829** |

![Final benchmark](results/figs/step7/1_overview.png)

### Speed

Time per layout on one CPU thread:

| | Before | Now |
|---|---|---|
| Planning one layout: the full physics method, against a network proposal with a short re-solve ([details](results/next/m6/final/summary.md)) | 379.4 ms | **21.3 ms** |
| One layout in a session of 20, with calibration and alignment: the first workflow against the final one ([details](results/unknown/u6/run_rerun/summary.md)) | 640 ms | **57 ms** |

- **Quality is kept, not improved.** The fast route is non-inferior to the full method (IoU -0.0003) and is not better on any score.
- **Most of the session's speed-up needs no network:** the same session takes 65 ms without any.
- **The session also prints better** when the sample has jumped once: IoU +0.008 over the first workflow, because the marks are read together (drift error 0.19 to 0.10 pixels).

Every claim was fixed as a hypothesis before its data were scored, and every test set was scored once.

<details>
<summary>Fast planning: every question and answer</summary>

| Question | Answer |
|---|---|
| Better than physics alone at the same planning time? | Yes, on 1,024 test layouts: IoU +0.0046, expected IoU under noise +0.0079, writing time 5.8% shorter. Also on two held-out shape generators. |
| As good as the full method (3,200 physics steps)? | Non-inferior on seen families: IoU -0.0003, expected IoU -0.0015, writing +2.2%, at 1/18 of the CPU planning time. It is not better on any score. |
| Faster than physics tuned to the same quality bars? | 2.8x on one CPU thread. With adaptive steps 3.36x, tested once on a sealed set (3.19x on the machine of the 2.8x). |
| Where does it fall short? | Under an unknown process it failed one of two tests. Unseen crosses stay hard. A fixed 100-step route is as fast as the adaptive one. Two earlier speed gates failed. |

![Quality against measured planning time](results/figs/next_m6/1_speed_quality.png)

</details>

<details>
<summary>Session test: every question and answer, and what did not go to plan</summary>

One calibration print, a jump of the sample after it, 20 layouts; every effect at once, four of them outside our model. Eight tests were fixed before 128 fresh sessions were drawn, and all eight pass. In one session the first workflow's calibration failed and it scored 0 there. The comparisons with the first workflow below leave that session out, which is the smaller of the two ways to count; the summary gives both.

| Question | Answer |
|---|---|
| Better than the first workflow (item 1 to 4 above)? | Yes if the sample jumps once: IoU +0.0084 [+0.0067, +0.0102] (+0.0160 as registered). Outside the tests: also if it keeps walking (+0.0050), not if every layout has a jump of its own (-0.0013). |
| What do the marks of a session give when read together? | +0.0109 over reading each alone; the drift error falls from 0.19 to 0.10 pixels. |
| Fast route against the full method inside the session? | Non-inferior: -0.0025, with 32 ms of planning instead of 456 ms. Against physics at the same time: +0.0038. |
| Calibration from a network's proposal? | The same fit in 3.1 Newton steps instead of 10.0 from the grid (9.8 without the failed session; 30 in the first workflow). No change in IoU. |
| Time per layout, one CPU thread? | 57 ms against 640 ms in a session of 20 layouts (11.2 times faster); 4.9 times for a single layout. Most of it needs no network: 65 ms without any. |
| Where does it fall short? | The gain in IoU comes from the alignment, not from the networks. The effects outside the model still cost about 0.036. No alignment network was built: reading a mark became a 0.5 ms lookup, and a trained reader was not tried. Three things in the test did not go to plan; they are listed under the figure. |

![Every workflow against the first one](results/figs/unknown_u6/1_arms.png)

What did not go to plan in that test:

1. **The run was stopped by hand once and started again unchanged.** Two minutes in, before any score existed, the first workflow's drift error showed no number, and we stopped the run to check the test script. The plan allowed one restart after a crash; a stop by hand is not a crash. The restart ran the same code on the same sessions: `results/unknown/u6/run/log.txt` holds the three lines of the first start, `results/unknown/u6/run_rerun/` everything else.
2. **In session 47 the first workflow's calibration failed.** Its fit had no bound on the astigmatism, left the physical range and did not converge, so that workflow had no dose and scored 0 there. The fits started from the networks' proposals converged, but so does the fit from the grid once the bound is in place, so this is no credit to the network. Every affected number is given with and without that session, and only what holds both ways is claimed ([`posthoc.json`](results/unknown/u6/run_rerun/posthoc.json) has the details).
3. **Changes during and after the run.** Report scripts were edited while the restarted run was going; the library code, the plan and the networks were not. After the run the calibration got the missing bound. The test was not repeated: its numbers are those of the code as frozen.

</details>

## Challenge deliverables

| Expected output | Where |
|---|---|
| A runnable notebook with reproduction instructions | [`demo.ipynb`](demo.ipynb); [Quick start](#quick-start) and [Reproduce](#reproduce) |
| Benchmark against uniform exposure and physics-based optimisation on all three splits | [`results/step7/summary.md`](results/step7/summary.md), section A; per layout in [`official.csv`](results/step7/official.csv) |
| Target, optimised dose, developed pattern and error map, with missed and unintended exposure apart | [`4_best_and_worst.png`](results/figs/step7/4_best_and_worst.png), shown [below](#failure-cases-and-limits) |
| Digital twin: beam coordinates, dwell times and scan sequence within instrument limits | [`results/recipes/`](results/recipes/), written by the official v2.0 code; [`src/digital_twin.py`](src/digital_twin.py) |
| Planned against delivered dose maps and their fabrication outcomes | [`results/step7/summary.md`](results/step7/summary.md), section B; figures in [`results/figs/step2/`](results/figs/step2/), [`2_instrument.png`](results/figs/step7/2_instrument.png) and [`5_recipe.png`](results/figs/step7/5_recipe.png) |
| Analysis of fidelity, prediction time, robustness and a failure case | [Results](#results) and [Failure cases and limits](#failure-cases-and-limits); [`RoboEBL-summary.pdf`](RoboEBL-summary.pdf) |
| Advanced extension: drift compensation and instrument-aware optimisation under a perturbed process | [`results/step7/summary.md`](results/step7/summary.md), section C; the session test in [`results/unknown/u6/run_rerun/summary.md`](results/unknown/u6/run_rerun/summary.md); [`demo.ipynb`](demo.ipynb) |

## Failure cases and limits

![Best and worst prints](results/figs/step7/4_best_and_worst.png)

Target, delivered dose and print with its errors, from the worst of 1,280 prints under unknown processes to the best. The worst one has tiny dots, 9% noise and a late jump of 0.9 pixels.

| Limit | What happens |
|---|---|
| Small features and noise | At 10% noise even a known process reaches only about 0.83 IoU. Thin crosses stay the hardest family. |
| A process that is never calibrated | The official process shift, where a calibration print is not allowed, gives 0.125. |
| Drift after the calibration | Without a mark a session loses 0.088 IoU. If every layout has a jump of its own, reading the marks together cannot help. |
| Effects outside the model | Another blur shape or halo width, a mid-range tail and correlated noise still cost about 0.036 IoU. |
| The networks add speed, not quality | The fast route is not better than the full method on any score. |
| Simulation only | Every print comes from our simulator of the official forward model, and a mark's print stands in for scanning a real mark. |

## Reproduce

| Goal | How |
|---|---|
| Rebuild the tables and figures from the saved scores (CPU, under a minute each) | `uv run python experiments/step7_report.py`, `experiments/next_m6_report.py`, `experiments/next_m7_report.py gate`, `experiments/unknown_u6_test.py report` |
| Run an experiment again | One script per step in `experiments/`; the commands are in the list below. Fast planning and the session test need a CUDA GPU. |
| Use the networks | Already trained, in `checkpoints/`. |

The final tables were scored once and refuse to run twice.

<details>
<summary>Every step and its command</summary>

Each script writes tables to `results/step<N>/` and figures to `results/figs/step<N>/`.

| Step | Question | Command |
|---|---|---|
| 0 | Do we reproduce the official baselines? | The four official methods in `results/step7/official.csv` equal `TwinLitho/reference-results/benchmark.csv` on all 128 rows: IoU, Dice and contour distance exactly |
| 1 | Which loss plans the best dose? | `uv run python experiments/step1_compare_losses.py validate`, then `confirm`, `official`; `step1_summary.py`, `step1_figures.py` |
| 2 | What does the official virtual instrument deliver? | `uv run python experiments/step2_twin.py` |
| 3 | Does one calibration print rescue an unknown process? | `uv run python src/pattern_design.py`, then `experiments/step3_calibration.py`, `step3_readout.py` |
| 5 | Can the dose be written, and quickly? | `uv run python experiments/step5_writing_time.py` |
| 6 | What does the network add? | `uv run python src/train.py --steps 30000 --out checkpoints/best_print.pt`, the same with `--minimum-dwell 0.1 --out checkpoints/writable.pt`, then `experiments/step6_network.py` |
| 7 | Final benchmark | `uv run python experiments/step7_benchmark.py tune`, then `freeze`, `official`, `twin`, `unknown`; `step7_report.py`, `step7_extras.py` |

Step 4 of the plan, robust planning, became part of step 3 (`src/robust_solver.py`).

**Fast planning.** The repository holds the final network and everything measured with it: the final evaluation in `results/next/m6/`, the adaptive steps in `results/next/m7/`, figures in `results/figs/next_m6/` and `results/figs/next_m7/`. The hypotheses and their bars, fixed before scoring, are in `results/next/m6/final/hypotheses.json` and `results/next/m7/gate_plan.json`.

| What | Command |
|---|---|
| The network, three training seeds: `checkpoints/next/m2_unet_m_gh_s{0,1,2}.pt` | Already trained; nothing below trains. Each file stores its arguments: `uv run python src/train_points.py --arch unet_m --rounds 3 --epochs 40 --official-share 0.4 --composite-share 0.25 --grating-share 0.15 --hard-share 0.35 --soft-eval --seed <0, 1 or 2> --out <file>` |
| Rebuild every table and figure from the saved scores and times (CPU, under a minute each; no file changes) | Final evaluation, scored once: `uv run python experiments/next_m6_report.py`, then `next_m6_extras.py`. Adaptive steps: `next_m7_adaptive.py choose` (the routing rule; it checks the rule on file), `next_m7_adaptive.py merge` (the timing), `next_m7_report.py gate` and `next_m7_extras.py` (the gate, scored once) |
| Run again (needs a CUDA GPU) | `uv run python experiments/next_m7_gate.py rehearse`: the whole gate on development data, about 1 minute, written to a folder git ignores. `next_m7_adaptive.py score` and `time cpu <core>` (also `gpu1`, `gpu256`; `<core>` is the index of the one core to pin to) score the development data and measure the times again, and replace the saved files; `git checkout results` restores them |

The adaptive gate refuses to score its data a second time. The script that ran the final evaluation also scored the networks that were not chosen. It is kept with them at commit `d407c4b`, together with the scripts and results of the earlier milestones (M0 to M5), the rehearsal outputs and the cluster job scripts: `git checkout d407c4b`.

**Sessions under unknown processes.** Results in `results/unknown/` (`u0` to `u6`), figures in `results/figs/unknown_u*/`, the three calibration networks in `checkpoints/unknown/`. The tests and their bars, fixed before the fresh sessions were drawn, are in `results/unknown/u6/plan.json`. Nothing below trains unless it says so.

| What | Command |
|---|---|
| A session step by step (CPU, about 20 seconds) | [`demo.ipynb`](demo.ipynb) |
| Rebuild the tables and figures of the registered test from the saved scores | `uv run python experiments/unknown_u6_test.py report` (add `rehearsal` for the rehearsal) |
| Rehearse the whole test on development sessions (CUDA GPU, about 45 minutes on an RTX 5060; overwrites `results/unknown/u6/rehearsal/`) | `uv run python experiments/unknown_u6_test.py rehearse` |
| Session 47 of the registered run: its calibrations, and the first workflow with a usable fit (RTX 5060, about 2 minutes) | `uv run python experiments/unknown_u6_posthoc.py` |
| Session time per layout, one CPU thread (about 5 minutes) | `uv run python experiments/unknown_u6_time.py` |
| Where the score goes under an unknown process (CUDA GPU) | `uv run python experiments/unknown_u0_ladder.py` |
| Route and solver under creeping drift | `uv run python experiments/unknown_u1_route.py score`, then `time`, `report` |
| Alignment: evidence, filter sweep, scores, times | `uv run python experiments/unknown_u2_alignment.py prepare`, then `sweep`, `score`, `time`, `report` |
| Calibration: fits compared, times | `uv run python experiments/unknown_u3_calibration.py reference`, then `compare`, `time`, `report` |
| How often a calibration ends away from the best fit (CPU; refuses to overwrite the saved count) | `uv run python experiments/unknown_u3_start.py fit grid` (also `first`, `0`, `1`, `2`), then `report` |
| Train a calibration network (23 minutes on an RTX 5060; replaces the file) | `uv run python src/calibration_network.py --seed 0 --out checkpoints/unknown/calibration_s0.pt` |

The registered run refuses to start again. It ran the code of commit `8d88bed`; its raw outputs are commit `1611985`. The simulated noise depends on the device, so its scores reproduce on the same GPU model (RTX 5060) only.

The confirmation and final tables refuse to run twice, and step 7 refuses to run if the code, the patterns or the networks differ from what was frozen. To reproduce the final tables as they are:

```bash
git checkout 9cce285
rm results/step7/official*.csv results/step7/twin.csv results/step7/unknown.csv
uv run python experiments/step7_benchmark.py official    # then twin, unknown
```

Running `src/pattern_design.py` or `src/train.py` replaces the frozen files, so run `tune` and `freeze` again afterwards.

</details>

## Repository layout

| Path | Content |
|---|---|
| `src/` | The method: twin, calibration, planning, alignment, the two networks |
| `experiments/` | One script per experiment; each writes to `results/` |
| `results/` | Saved scores, tables, figures and exported recipes |
| `checkpoints/`, `configs/` | Trained networks; calibration patterns and frozen settings |
| `TwinLitho/` | The official challenge code (submodule, unchanged) |

<details>
<summary>What each source file does</summary>

| File | What it does |
|---|---|
| `src/baseline.py`, `src/forward_model.py` | Official baselines and forward model in PyTorch, equal to the reference |
| `src/process_model.py` | The same physics with real-valued drift, astigmatism and creep, differentiable in the process |
| `src/losses.py`, `src/margin_solver.py` | Print losses and the accelerated projected gradient solver |
| `src/calibration.py`, `src/pattern_design.py` | Fit a process to one print, and design the pattern to print. The fit can start from a proposal that the coarse grid checks |
| `src/robust_solver.py` | Plan for the expected IoU under noise |
| `src/sparse_dose.py`, `src/digital_twin.py` | Doses the instrument can write, and the official v2.0 recipe in batches |
| `src/alignment.py` | Marks that reveal late drift: solved per layout, or one mark dose per session with a likelihood table; a bank of filters reads a session's marks together |
| `src/network.py`, `src/train.py` | Dose prediction in one pass, trained through the simulator |
| `src/pipeline.py` | All planning steps in one call |
| `src/reality.py` | Processes that break our own assumptions, for stress tests only |
| `src/problems.py`, `src/datasets.py` | Fast planning. Planning problems for the slow instrument and their scores; fixed data splits and generators of unseen shapes |
| `src/fast_solver.py` | The physics solver compiled, with the same arithmetic as `src/pipeline.py`, creeping drift included; every fast-planning method runs on it |
| `src/point_network.py`, `src/train_points.py` | The network that proposes written points, and its training on labels from the full method |
| `src/route.py`, `src/adaptive.py` | The fast route: network, then a short re-solve. The adaptive version: signals after the first round and the rule that decides on a second |
| `src/calibration_network.py` | The network that reads a calibration print and proposes the process, and its training on simulated prints |
| `src/sessions.py`, `src/workflow.py` | Simulated writing sessions under unknown processes (five ways for the sample to move); the session's steps in one place: calibrate from a proposal, mark, read, align |
| `src/stats.py`, `src/timing.py`, `src/pricing.py` | Paired cluster bootstrap; the timing protocol; the planning time of the adaptive route for a given routing, from measured times |

</details>

## License

[MIT](LICENSE). The official TwinLitho code in `TwinLitho/` is a separate project by Dr. Kenan Elibol, also under the MIT license ([`TwinLitho/LICENSE`](https://github.com/KenanElibol/TwinLitho/blob/main/LICENSE)).
