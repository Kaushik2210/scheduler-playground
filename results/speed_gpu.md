# Scheduling time per slot: GPU (CuPy), NVIDIA GeForce RTX 5060

273 PRBs, full-buffer. Slot budget at 30 kHz SCS = 0.5 ms (the decision is only part of it). 'x budget' = time / 0.5 ms.

| users | PF | x budget | learned MLP | x budget |
|---|---|---|---|---|
| 10 | 0.075 ms | 0.2 | 0.481 ms | 1.0 |
| 50 | 0.040 ms | 0.1 | 0.444 ms | 0.9 |
| 100 | 0.036 ms | 0.1 | 0.476 ms | 1.0 |
| 500 | 0.084 ms | 0.2 | 1.549 ms | 3.1 |
| 1000 | 0.052 ms | 0.1 | 3.017 ms | 6.0 |
| 5000 | 0.216 ms | 0.4 | 16.090 ms | 32.2 |
