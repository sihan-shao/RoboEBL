# U6: a writing session under unknown processes, the registered run on fresh sessions

128 sessions of 20 layouts, written in a shuffled order; IoU of noisy prints, scored on the 97.6% of pixels away from every arm's mark; intervals are 95%, paired, resampling sessions.

## The registered tests, in their order

| Test | The sample moves | Claim | Bar | Arm minus reference, per training seed | Verdict | Post hoc: without the sessions in which either workflow delivered nothing |
|---|---|---|---|---|---|---|
| T1 | jump | reading the marks of a session together beats reading each alone | lower end above +0.000 | +0.0108 [+0.0095, +0.0123]; +0.0109 [+0.0095, +0.0123]; +0.0108 [+0.0094, +0.0122] | passes | no such session |
| T2 | jump | the fast route is not inferior to the full method, same calibration and alignment | lower end above -0.005 | -0.0025 [-0.0030, -0.0021]; -0.0026 [-0.0031, -0.0022]; -0.0022 [-0.0027, -0.0017] | passes | no such session |
| T3 | jump | the new workflow is not inferior to the first phase's | lower end above -0.005 | +0.0159 [+0.0072, +0.0321]; +0.0158 [+0.0071, +0.0320]; +0.0163 [+0.0075, +0.0324] | passes | without session 47: +0.0084 [+0.0068, +0.0099]; +0.0083 [+0.0067, +0.0098]; +0.0087 [+0.0072, +0.0102] |
| T4 | walk | if the sample keeps walking, reading together still helps | lower end above +0.000 | +0.0072 [+0.0062, +0.0082]; +0.0069 [+0.0059, +0.0079]; +0.0069 [+0.0059, +0.0078] | passes | no such session |
| T5 | independent | if the sample jumps anew before every layout, reading together does not hurt | lower end above -0.002 | -0.0005 [-0.0009, -0.0001]; -0.0005 [-0.0009, -0.0001]; -0.0005 [-0.0009, -0.0002] | passes | no such session |
| T6 | jump | starting the calibration from the network's proposal loses nothing | lower end above -0.002 | +0.0077 [-0.0000, +0.0230]; +0.0077 [-0.0000, +0.0230]; +0.0076 [-0.0001, +0.0229]; fits within 0.5 of the first phase's: 100.0%, 100.0%, 100.0% (needs 99%); Newton steps 3.1, 3.1, 3.1 against 10.0 from the grid | passes | without session 47: +0.0000 [-0.0001, +0.0001]; +0.0001 [-0.0000, +0.0001]; -0.0000 [-0.0001, +0.0001] |
| T7 | jump | the planner network adds to physics at equal time | lower end above +0.000 | +0.0038 [+0.0030, +0.0046]; +0.0037 [+0.0029, +0.0044]; +0.0041 [+0.0033, +0.0049] | passes | no such session |
| T8 | jump | the new workflow prints better than the first phase's | lower end above +0.000 | +0.0159 [+0.0072, +0.0321]; +0.0158 [+0.0071, +0.0320]; +0.0163 [+0.0075, +0.0324] | passes | without session 47: +0.0084 [+0.0068, +0.0099]; +0.0083 [+0.0067, +0.0098]; +0.0087 [+0.0072, +0.0102] |

**Sessions in which a workflow delivered nothing** (its calibration ended outside the physical range, so it had no finite dose; such a session scores 0 for that workflow):

- jump, session 47: first phase: grid fit, mark per layout, full method; new, but grid calibration; no networks: marks together, physics at the route's time
- walk, session 47: first phase: grid fit, mark per layout, full method; new, but grid calibration; no networks: marks together, physics at the route's time
- independent, session 47: first phase: grid fit, mark per layout, full method; new, but grid calibration; no networks: marks together, physics at the route's time

## IoU of every arm

Arms with a network are means over three training seeds, except the full-method arm outside `jump`, which ran one seed.

| Arm | jump | walk | independent | jump, marks counted as errors | wider ranges (jump) |
|---|---|---|---|---|---|
| first-phase workflow: grid calibration, a mark solved and read per layout, full method | 0.8440 | 0.8425 | 0.8435 | 0.8281 | 0.8379 |
| workflow without networks: grid calibration, marks read together, physics at the route's time | 0.8486 | 0.8437 | 0.8387 | 0.8324 | 0.8444 |
| new workflow: network calibration, marks of a session read together, fast route | 0.8600 | 0.8550 | 0.8497 | 0.8436 | 0.8468 |
| new calibration and alignment, full method | 0.8625 | 0.8571 | 0.8519 | 0.8459 | 0.8497 |
| new calibration and alignment, physics at the route's time | 0.8562 | 0.8511 | 0.8461 | 0.8398 | 0.8444 |
| new workflow, but each mark read on its own | 0.8492 | 0.8480 | 0.8502 | 0.8331 | 0.8369 |
| new workflow, but the grid's calibration | 0.8524 | 0.8475 | 0.8422 | 0.8362 | 0.8468 |
| new calibration, no mark, fast route | 0.7723 | 0.7471 | 0.7791 | 0.7722 | 0.7379 |

Post hoc, the same without the sessions in which any workflow delivered nothing (jump: 47; walk: 47; independent: 47):

| Arm | jump | walk | independent | wider ranges (jump) |
|---|---|---|---|---|
| first-phase workflow: grid calibration, a mark solved and read per layout, full method | 0.8507 | 0.8491 | 0.8502 | 0.8379 |
| workflow without networks: grid calibration, marks read together, physics at the route's time | 0.8553 | 0.8503 | 0.8453 | 0.8444 |
| new workflow: network calibration, marks of a session read together, fast route | 0.8591 | 0.8541 | 0.8489 | 0.8468 |
| new calibration and alignment, full method | 0.8616 | 0.8562 | 0.8511 | 0.8497 |
| new calibration and alignment, physics at the route's time | 0.8553 | 0.8503 | 0.8453 | 0.8444 |
| new workflow, but each mark read on its own | 0.8483 | 0.8471 | 0.8494 | 0.8369 |
| new workflow, but the grid's calibration | 0.8591 | 0.8541 | 0.8488 | 0.8468 |
| new calibration, no mark, fast route | 0.7714 | 0.7465 | 0.7785 | 0.7379 |

## The new workflow against two others, however the sample moves (not tested; means over training seeds, the widest interval)

| The sample moves | New minus the first phase's | New minus the workflow without networks | The same without the sessions in which one of the two delivered nothing (post hoc) |
|---|---|---|---|
| jump | +0.0160 [+0.0071, +0.0324] | +0.0114 [+0.0031, +0.0274] | +0.0084 [+0.0067, +0.0102]; +0.0038 [+0.0029, +0.0049] |
| walk | +0.0125 [+0.0040, +0.0284] | +0.0113 [+0.0032, +0.0269] | +0.0050 [+0.0037, +0.0063]; +0.0038 [+0.0030, +0.0047] |
| independent | +0.0062 [-0.0023, +0.0222] | +0.0110 [+0.0029, +0.0266] | -0.0013 [-0.0026, +0.0001]; +0.0036 [+0.0027, +0.0046] |

## More comparisons (not tested)

- Jump, new minus the same without a mark: +0.0877 [+0.0739, +0.1023].
- Jump: the new workflow is ahead of the first phase's in 105 of 128 sessions (104 of the other 127); the median difference per session is +0.0080.
- Jump, with the mark counted as an error: new 0.8436 against the first phase's 0.8281; without session 47: 0.8427 against 0.8347, +0.0081 [+0.0064, +0.0099].
- Independent, the new calibration and alignment with the full method minus the first phase's (one seed, without the lost session): +0.0009 [-0.0002, +0.0020].
- Wider ranges (64 sessions, jump; sessions with nothing delivered: none): new minus the first phase's +0.0089 [+0.0063, +0.0116]; minus each mark alone +0.0099 [+0.0082, +0.0115]; minus physics at the route's time +0.0024 [+0.0010, +0.0037]; minus the grid's calibration +0.0000 [-0.0001, +0.0002]; minus the full method (one seed) -0.0026 [-0.0038, -0.0016].

## Two ways to move that the reading was not chosen on (one training seed, not tested)

| The sample moves | New workflow | Each mark read alone | Difference | Drift error together / alone, pixels |
|---|---|---|---|---|
| late | 0.8604 | 0.8559 | +0.0046 [+0.0037, +0.0055] | 0.091 / 0.123 |
| ramp | 0.8594 | 0.8527 | +0.0067 [+0.0058, +0.0076] | 0.106 / 0.157 |

## By layout family (jump; without session 47, post hoc)

| Family | First phase | New workflow | New, full method |
|---|---|---|---|
| bowtie | 0.9649 | 0.9715 | 0.9717 |
| crosses | 0.7127 | 0.7178 | 0.7210 |
| dots | 0.8481 | 0.8632 | 0.8669 |
| lines | 0.9415 | 0.9525 | 0.9539 |
| rings | 0.7862 | 0.7906 | 0.7946 |

## Calibration and alignment

- The designed ranges, 128 prints: Newton steps 10.0 from the grid, 3.1 from the network's proposal; the grid agreed with 100.0% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.01 above). The first phase's fit always runs 30 steps. Without session 47, whose fit from the grid used all 30 steps without converging: 9.8 steps from the grid.
- Ranges 30% wider, 64 prints: Newton steps 11.0 from the grid, 3.4 from the network's proposal; the grid agreed with 100.0% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.01 above).
- Ranges twice as wide (calibration only), 64 prints: Newton steps 14.7 from the grid, 5.1 from the network's proposal; the grid agreed with 98.4% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.02 above).
- Drift error in pixels (no mark / first phase's mark / new marks each alone / new marks together): jump: 0.519 / no number (0.194 without session 47, post hoc) / 0.192 / 0.101; walk: 0.652 / no number (0.204 without session 47, post hoc) / 0.201 / 0.150; independent: 0.505 / no number (0.193 without session 47, post hoc) / 0.184 / 0.188.
- Writing time of the new workflow against the first phase's (jump): 310 us against 301 us; without session 47, where the first phase wrote nothing: 310 us against 303 us.
- Post hoc, session 47 (NVIDIA GeForce RTX 5060): the first phase's fit ends at an astigmatism of -1.077 with a negative log posterior of 1268.9, and a Newton step would still gain 63: it has not converged. The fits from the networks' proposals end at 341.3, 341.3, 341.3 in 4, 4, 5 steps (astigmatism -0.155). From the grid with the astigmatism kept inside (-1, 1) the fit ends at 341.3: the same optimum.
- The calibration criterion of T6 counts a fit that is not more than 0.5 above the first phase's; the run saved only that one-sided gap. In 1 session the fit from the network's start is far below the first phase's (above). If the other fits are within 0.5 on both sides, 127 of 128 agree two-sided (99.2%); that was not saved and is an inference.
- Post hoc, session 47: with its unconverged fit passed on in the equivalent form the planning model accepts (core 0.366, astigmatism -0.928), the first phase's workflow scores 0.594 there; with the bounded fit it scores 0.938 (both scored away from its own mark only). The new workflow scores 0.977 in the run.

## Time per layout (one thread, AMD EPYC 9174F 16-Core Processor; 12 development sessions; intervals resample sessions)

| Layouts in the session | First phase | Without networks | New workflow | First phase / new |
|---|---|---|---|---|
| 1 | 1759 ms | 500 ms | 363 ms | 4.9 [4.4, 5.3] |
| 5 | 817 ms | 134 ms | 105 ms | 7.8 [7.3, 8.2] |
| 20 | 640 ms | 65 ms | 57 ms | 11.2 [10.9, 11.6] |

In a session of 20 layouts, per layout (calibration / alignment / planning): first phase 59 / 126 / 456 ms; without networks 16 / 15 / 34 ms; new workflow 10 / 15 / 32 ms.
The first phase's workflow is timed with the compiled solver and with this phase's faster Newton step, both of which favour it.
