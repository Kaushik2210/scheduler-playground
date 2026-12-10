# Scheduling time per slot: CPU (NumPy, single process)

273 PRBs, full-buffer. Slot budget at 30 kHz SCS = 0.5 ms (the decision is only part of it). 'x budget' = time / 0.5 ms.

| users | PF | x budget | learned MLP | x budget |
|---|---|---|---|---|
| 10 | 0.012 ms | 0.0 | 0.731 ms | 1.5 |
| 50 | 0.029 ms | 0.1 | 3.899 ms | 7.8 |
| 100 | 0.058 ms | 0.1 | 7.812 ms | 15.6 |
| 500 | 0.635 ms | 1.3 | 49.293 ms | 98.6 |
| 1000 | 1.514 ms | 3.0 | 91.170 ms | 182.3 |
| 5000 | 12.830 ms | 25.7 | 577.877 ms | 1155.8 |
