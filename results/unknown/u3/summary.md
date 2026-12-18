# U3: calibration as 'a network proposes, Newton refines'

Development data: 64 tuning prints and 192 further development prints, each fitted on its own; the reference is today's fit (coarse grid start, 30 Newton steps). The network was trained on simulated prints only (src/calibration_network.py).

| Prints | Fit | Newton steps | Posterior above today's fit: median | largest | Share within 0.5 | Proposals the grid agreed with |
|---|---|---|---|---|---|---|
| tuning | grid start, stopped when converged | 9.6 | +0.000 | +0.010 | 100.0% |  |
| tuning | network start, stopped when converged, seed 0 | 2.9 | +0.001 | +0.009 | 100.0% | 100.0% |
| tuning | network start without the grid's check, seed 0 | 2.9 | +0.001 | +0.009 | 100.0% |  |
| tuning | network start, stopped when converged, seed 1 | 2.9 | +0.001 | +0.009 | 100.0% | 100.0% |
| tuning | network start without the grid's check, seed 1 | 2.9 | +0.001 | +0.009 | 100.0% |  |
| tuning | network start, stopped when converged, seed 2 | 3.0 | +0.000 | +0.008 | 100.0% | 100.0% |
| tuning | network start without the grid's check, seed 2 | 3.0 | +0.000 | +0.008 | 100.0% |  |
| development | grid start, stopped when converged | 9.6 | +0.001 | +0.010 | 100.0% |  |
| development | network start, stopped when converged, seed 0 | 2.9 | +0.001 | +0.010 | 100.0% | 100.0% |
| development | network start without the grid's check, seed 0 | 2.9 | +0.001 | +0.010 | 100.0% |  |
| development | network start, stopped when converged, seed 1 | 2.9 | +0.000 | +0.009 | 100.0% | 100.0% |
| development | network start without the grid's check, seed 1 | 2.9 | +0.000 | +0.009 | 100.0% |  |
| development | network start, stopped when converged, seed 2 | 2.9 | +0.001 | +0.010 | 100.0% | 100.0% |
| development | network start without the grid's check, seed 2 | 2.9 | +0.001 | +0.010 | 100.0% |  |

## Time per print, one CPU thread

| Fit | ms |
|---|---|
| today: grid start, 30 steps | 1539 |
| grid start, stopped when converged | 407 |
| network start, stopped when converged | 236 |
| the network alone | 2 |
| the grid's start alone | 9 |

The network's start makes the fit 6.5 times faster than today's and 1.7 times faster than the same fit from the grid stopped when converged. The coarse grid is built once per calibration pattern (about 3 s), not per session.
