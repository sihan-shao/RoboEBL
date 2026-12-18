# U1: the fast route under unknown processes, with a solver and inputs that follow the creep

Development data: 64 tuning processes x 20 layouts, each process calibrated from one print; noisy prints; 95% intervals resample processes.

## No mark

| Method | IoU | minus the full method | minus physics at the route's time |
|---|---|---|---|
| full method (3,200 steps) | 0.7688 | | |
| physics 500 | 0.7672 | -0.0015 [-0.0023, -0.0008] | |
| physics at the route's time | 0.7656 | -0.0032 [-0.0045, -0.0019] | |
| route, inputs: steady drift, no astigmatism (as in the M6 test) | 0.7661 | -0.0027 [-0.0041, -0.0014] | +0.0005 [-0.0010, +0.0022] |
| route, inputs: creep | 0.7669 | -0.0019 [-0.0028, -0.0009] | +0.0013 [-0.0002, +0.0028] |
| route, inputs: creep and astigmatism | 0.7671 | -0.0016 [-0.0025, -0.0007] | +0.0016 [+0.0001, +0.0032] |
| adaptive route | 0.7673 | -0.0014 [-0.0024, -0.0005] | +0.0018 [+0.0002, +0.0034] |

## Told the late jump

| Method | IoU | minus the full method | minus physics at the route's time |
|---|---|---|---|
| full method (3,200 steps) | 0.8626 | | |
| physics 500 | 0.8598 | -0.0028 [-0.0037, -0.0021] | |
| physics at the route's time | 0.8552 | -0.0074 [-0.0088, -0.0061] | |
| route, inputs: steady drift, no astigmatism (as in the M6 test) | 0.8578 | -0.0048 [-0.0064, -0.0035] | +0.0026 [+0.0013, +0.0040] |
| route, inputs: creep | 0.8599 | -0.0028 [-0.0036, -0.0018] | +0.0047 [+0.0035, +0.0059] |
| route, inputs: creep and astigmatism | 0.8602 | -0.0025 [-0.0032, -0.0016] | +0.0050 [+0.0037, +0.0062] |
| adaptive route | 0.8602 | -0.0024 [-0.0032, -0.0015] | +0.0050 [+0.0037, +0.0062] |

The compiled solver against the reference code on the same problems: IoU 0.7688 against 0.7688; the paired difference is -0.0000 [-0.0000, +0.0000], and 100.0% of layouts differ by less than 0.02.

## Planning time, one CPU thread, one layout

| Method | ms per layout |
|---|---|
| route, creeping process | 35.3 |
| route, steady stand-in | 21.0 |
| physics at the route's time, creeping process | 34.2 |
| physics 500, creeping process | 77.3 |
| full method, creeping process | 463.4 |
| full method, steady stand-in | 344.4 |

Route against the full method under a creeping process: 13.1 times faster [13.0, 13.3].
