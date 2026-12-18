# U6: a writing session under unknown processes, the rehearsal on development sessions

64 sessions of 20 layouts, written in a shuffled order; IoU of noisy prints, scored on the 97.6% of pixels away from every arm's mark; intervals are 95%, paired, resampling sessions.

## The registered tests, in their order

| Test | The sample moves | Claim | Bar | Arm minus reference, per training seed | Verdict | Post hoc: without the sessions in which either workflow delivered nothing |
|---|---|---|---|---|---|---|
| T1 | jump | reading the marks of a session together beats reading each alone | lower end above +0.000 | +0.0101 [+0.0083, +0.0119]; +0.0104 [+0.0087, +0.0122]; +0.0099 [+0.0082, +0.0118] | passes | no such session |
| T2 | jump | the fast route is not inferior to the full method, same calibration and alignment | lower end above -0.005 | -0.0025 [-0.0031, -0.0020]; -0.0028 [-0.0035, -0.0021]; -0.0025 [-0.0032, -0.0018] | passes | no such session |
| T3 | jump | the new workflow is not inferior to the first phase's | lower end above -0.005 | +0.0083 [+0.0063, +0.0103]; +0.0081 [+0.0060, +0.0101]; +0.0083 [+0.0062, +0.0104] | passes | no such session |
| T4 | walk | if the sample keeps walking, reading together still helps | lower end above +0.000 | +0.0071 [+0.0059, +0.0083]; +0.0072 [+0.0060, +0.0083]; +0.0072 [+0.0060, +0.0084] | passes | no such session |
| T5 | independent | if the sample jumps anew before every layout, reading together does not hurt | lower end above -0.002 | -0.0003 [-0.0006, -0.0000]; -0.0001 [-0.0004, +0.0002]; -0.0001 [-0.0004, +0.0002] | passes | no such session |
| T6 | jump | starting the calibration from the network's proposal loses nothing | lower end above -0.002 | +0.0001 [+0.0000, +0.0002]; +0.0000 [-0.0001, +0.0001]; +0.0000 [-0.0001, +0.0001]; fits within 0.5 of the first phase's: 100.0%, 100.0%, 100.0% (needs 99%); Newton steps 2.9, 3.0, 3.0 against 9.4 from the grid | passes | no such session |
| T7 | jump | the planner network adds to physics at equal time | lower end above +0.000 | +0.0037 [+0.0024, +0.0049]; +0.0034 [+0.0022, +0.0046]; +0.0037 [+0.0025, +0.0049] | passes | no such session |
| T8 | jump | the new workflow prints better than the first phase's | lower end above +0.000 | +0.0083 [+0.0063, +0.0103]; +0.0081 [+0.0060, +0.0101]; +0.0083 [+0.0062, +0.0104] | passes | no such session |

## IoU of every arm

Arms with a network are means over three training seeds, except the full-method arm outside `jump`, which ran one seed.

| Arm | jump | walk | independent | jump, marks counted as errors | wider ranges (jump) |
|---|---|---|---|---|---|
| first-phase workflow: grid calibration, a mark solved and read per layout, full method | 0.8360 | 0.8317 | 0.8344 | 0.8207 | 0.8429 |
| workflow without networks: grid calibration, marks read together, physics at the route's time | 0.8406 | 0.8358 | 0.8298 | 0.8249 | 0.8504 |
| new workflow: network calibration, marks of a session read together, fast route | 0.8443 | 0.8396 | 0.8333 | 0.8284 | 0.8553 |
| new calibration and alignment, full method | 0.8469 | 0.8418 | 0.8352 | 0.8309 | 0.8585 |
| new calibration and alignment, physics at the route's time | 0.8406 | 0.8358 | 0.8299 | 0.8249 | 0.8506 |
| new workflow, but each mark read on its own | 0.8341 | 0.8324 | 0.8335 | 0.8186 | 0.8435 |
| new workflow, but the grid's calibration | 0.8442 | 0.8396 | 0.8332 | 0.8284 | 0.8551 |
| new calibration, no mark, fast route | 0.7861 | 0.7665 | 0.7735 | 0.7860 | 0.7630 |

## The new workflow against two others, however the sample moves (not tested; means over training seeds, the widest interval)

| The sample moves | New minus the first phase's | New minus the workflow without networks |
|---|---|---|
| jump | +0.0082 [+0.0060, +0.0104] | +0.0036 [+0.0022, +0.0049] |
| walk | +0.0079 [+0.0058, +0.0101] | +0.0037 [+0.0023, +0.0052] |
| independent | -0.0011 [-0.0026, +0.0006] | +0.0035 [+0.0023, +0.0049] |

## More comparisons (not tested)

- Jump, new minus the same without a mark: +0.0581 [+0.0447, +0.0722].
- Jump: the new workflow is ahead of the first phase's in 52 of 64 sessions; the median difference per session is +0.0098.
- Jump, with the mark counted as an error: new 0.8284 against the first phase's 0.8207.
- Independent, the new calibration and alignment with the full method minus the first phase's (one seed): +0.0008 [-0.0006, +0.0021].
- Wider ranges (16 sessions, jump; sessions with nothing delivered: none): new minus the first phase's +0.0124 [+0.0065, +0.0179]; minus each mark alone +0.0118 [+0.0080, +0.0152]; minus physics at the route's time +0.0047 [+0.0016, +0.0085]; minus the grid's calibration +0.0002 [-0.0001, +0.0007]; minus the full method (one seed) -0.0030 [-0.0044, -0.0017].

## Two ways to move that the reading was not chosen on (one training seed, not tested)

| The sample moves | New workflow | Each mark read alone | Difference | Drift error together / alone, pixels |
|---|---|---|---|---|
| late | 0.8440 | 0.8403 | +0.0037 [+0.0028, +0.0046] | 0.087 / 0.112 |
| ramp | 0.8440 | 0.8382 | +0.0058 [+0.0046, +0.0070] | 0.098 / 0.146 |

## By layout family (jump)

| Family | First phase | New workflow | New, full method |
|---|---|---|---|
| bowtie | 0.9620 | 0.9691 | 0.9689 |
| crosses | 0.6811 | 0.6858 | 0.6891 |
| dots | 0.8411 | 0.8556 | 0.8604 |
| lines | 0.9343 | 0.9450 | 0.9464 |
| rings | 0.7617 | 0.7657 | 0.7695 |

## Calibration and alignment

- The designed ranges, 64 prints: Newton steps 9.4 from the grid, 3.0 from the network's proposal; the grid agreed with 100.0% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.01 above). The first phase's fit always runs 30 steps.
- Ranges 30% wider, 16 prints: Newton steps 10.9 from the grid, 3.2 from the network's proposal; the grid agreed with 100.0% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.01 above).
- Ranges twice as wide (calibration only), 16 prints: Newton steps 13.4 from the grid, 5.0 from the network's proposal; the grid agreed with 100.0% of the proposals; fits not more than 0.5 above the first phase's: 100.0% (largest +0.01 above).
- Drift error in pixels (no mark / first phase's mark / new marks each alone / new marks together): jump: 0.430 / 0.193 / 0.188 / 0.097; walk: 0.545 / 0.219 / 0.207 / 0.147; independent: 0.495 / 0.202 / 0.194 / 0.196.
- Writing time of the new workflow against the first phase's (jump): 314 us against 306 us.

## Time per layout (one thread, AMD EPYC 9174F 16-Core Processor; 12 development sessions; intervals resample sessions)

| Layouts in the session | First phase | Without networks | New workflow | First phase / new |
|---|---|---|---|---|
| 1 | 1759 ms | 500 ms | 363 ms | 4.9 [4.4, 5.3] |
| 5 | 817 ms | 134 ms | 105 ms | 7.8 [7.3, 8.2] |
| 20 | 640 ms | 65 ms | 57 ms | 11.2 [10.9, 11.6] |

In a session of 20 layouts, per layout (calibration / alignment / planning): first phase 59 / 126 / 456 ms; without networks 16 / 15 / 34 ms; new workflow 10 / 15 / 32 ms.
The first phase's workflow is timed with the compiled solver and with this phase's faster Newton step, both of which favour it.
