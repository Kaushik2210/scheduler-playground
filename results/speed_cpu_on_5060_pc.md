# Scheduling time per slot: CPU (NumPy, single process)

273 PRBs, full-buffer. Slot budget at 30 kHz SCS = 0.5 ms (the decision is only part of it). 'x budget' = time / 0.5 ms.

| users | PF | x budget | learned MLP | x budget |
|---|---|---|---|---|
| 10 | 0.009 ms | 0.0 | 0.355 ms | 0.7 |
| 50 | 0.020 ms | 0.0 | 2.589 ms | 5.2 |
| 100 | 0.035 ms | 0.1 | 5.100 ms | 10.2 |
| 500 | 0.430 ms | 0.9 | 29.771 ms | 59.5 |
| 1000 | 1.127 ms | 2.3 | 87.896 ms | 175.8 |
| 5000 | 14.126 ms | 28.3 | 844.193 ms | 1688.4 |
