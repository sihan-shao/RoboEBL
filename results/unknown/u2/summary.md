# U2: alignment inside the route

Development data: 64 tuning sessions x 20 layouts written in a shuffled order; noisy prints; scored away from both kinds of mark; 95% intervals resample sessions.

Session filter: {'forget': [1.0, 0.8, 0.6], 'restart': [0.0, 0.05, 0.2, 1.0]}, chosen as the smallest mean drift error among settings that read at most 0.005 pixels worse than single marks however the sample moves.

## The sample moves: jump

| Reading | Route | Full method | Route, mark counted as an error |
|---|---|---|---|
| no mark | 0.7669 | 0.7686 | - |
| told where the sample is | 0.8606 | 0.8632 | - |
| solved for every layout (first phase), each mark on its own | 0.8462 | 0.8481 | 0.8305 |
| solved for every layout (first phase), marks of the session together | 0.8575 | 0.8594 | 0.8414 |
| one template per session, each mark on its own | 0.8459 | 0.8478 | 0.8303 |
| one template per session, marks of the session together | 0.8568 | 0.8590 | 0.8409 |

Route: marks together minus each mark on its own (template marks): +0.0109 [+0.0091, +0.0127].
Route: template marks minus marks solved for every layout, each mark on its own: -0.0004 [-0.0018, +0.0011].
Route minus full method, marks together: -0.0022 [-0.0028, -0.0017].

## The sample moves: walk

| Reading | Route | Full method | Route, mark counted as an error |
|---|---|---|---|
| no mark | 0.7440 | 0.7453 | - |
| told where the sample is | 0.8606 | 0.8631 | - |
| solved for every layout (first phase), each mark on its own | 0.8450 | 0.8470 | 0.8294 |
| solved for every layout (first phase), marks of the session together | 0.8518 | 0.8541 | 0.8360 |
| one template per session, each mark on its own | 0.8458 | 0.8478 | 0.8302 |
| one template per session, marks of the session together | 0.8522 | 0.8543 | 0.8364 |

Route: marks together minus each mark on its own (template marks): +0.0064 [+0.0050, +0.0078].
Route: template marks minus marks solved for every layout, each mark on its own: +0.0008 [-0.0003, +0.0018].
Route minus full method, marks together: -0.0021 [-0.0026, -0.0015].

## The sample moves: independent

| Reading | Route | Full method | Route, mark counted as an error |
|---|---|---|---|
| no mark | 0.7780 | 0.7789 | - |
| told where the sample is | 0.8607 | 0.8629 | - |
| solved for every layout (first phase), each mark on its own | 0.8472 | 0.8492 | 0.8316 |
| solved for every layout (first phase), marks of the session together | 0.8476 | 0.8496 | 0.8320 |
| one template per session, each mark on its own | 0.8476 | 0.8495 | 0.8318 |
| one template per session, marks of the session together | 0.8480 | 0.8500 | 0.8323 |

Route: marks together minus each mark on its own (template marks): +0.0005 [-0.0001, +0.0010].
Route: template marks minus marks solved for every layout, each mark on its own: +0.0004 [-0.0008, +0.0016].
Route minus full method, marks together: -0.0020 [-0.0025, -0.0014].
