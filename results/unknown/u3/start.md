## How often a fit ends away from the best fit

New development prints (drawn on the CPU), calibration only. Off: more than 0.5 above the best negative log posterior any start reached on that print. Out of range: a fitted astigmatism outside (-1, 1), where the planning model returns no number.

| Prints | Start | Off | Out of range | Not converged in 30 steps | Newton steps | Proposals the grid agreed with |
|---|---|---|---|---|---|---|
| designed (1024) | first phase: grid start, 30 steps | 0 | 0 | - | 30.0 |  |
| designed (1024) | grid start, stopped when converged | 0 | 0 | 0 | 9.8 |  |
| designed (1024) | network start, seed 0 | 0 | 0 | 0 | 2.9 | 100.0% |
| designed (1024) | network start, seed 1 | 0 | 0 | 0 | 2.9 | 100.0% |
| designed (1024) | network start, seed 2 | 0 | 0 | 0 | 2.9 | 100.0% |
| wider (512) | first phase: grid start, 30 steps | 0 | 0 | - | 30.0 |  |
| wider (512) | grid start, stopped when converged | 0 | 0 | 0 | 11.2 |  |
| wider (512) | network start, seed 0 | 0 | 0 | 0 | 3.4 | 100.0% |
| wider (512) | network start, seed 1 | 0 | 0 | 0 | 3.5 | 100.0% |
| wider (512) | network start, seed 2 | 0 | 0 | 0 | 3.5 | 100.0% |

Prints on which a network's start ends off and the grid's does not, and the other way round: designed: seed 0 0 / 0, seed 1 0 / 0, seed 2 0 / 0; wider: seed 0 0 / 0, seed 1 0 / 0, seed 2 0 / 0.
