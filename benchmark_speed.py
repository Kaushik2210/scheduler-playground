"""How long does one scheduling decision take as the number of users grows?

    python benchmark_speed.py            # CPU (NumPy)
    python benchmark_speed.py --gpu      # needs CuPy and an NVIDIA GPU (NOT YET RUN)

A real scheduler has a hard deadline: at 30 kHz subcarrier spacing a slot is 0.5 ms, and the
scheduling decision is only part of that budget. cuMAC exists because the matrix of
(users x PRBs) metrics gets big: 273 PRBs and hundreds of users per cell.

Times PF (one divide + one argmax over the (N, M) matrix) and the learned MLP scheduler
(5 features, hidden layer of 16, then argmax). Output: results/speed_cpu.md or speed_gpu.md.
"""
import argparse
import time
from pathlib import Path

import numpy as np

SLOT_BUDGET_MS = 0.5       # 30 kHz SCS; 1.0 ms for 15 kHz
RESULTS = Path(__file__).parent / "results"
N_PRBS = 273               # 100 MHz at 30 kHz


def build(xp):
    def pf(rates, avg):
        return xp.argmax(rates / xp.maximum(avg, 1e-9)[:, None], axis=0)

    def learned(rates, avg, mean_rate, w1, b1, w2, b2, wl):
        lr = xp.log(rates + 1e-3)
        la = xp.log(avg + 1e-3)[:, None]
        lm = xp.log(mean_rate + 1e-3)[:, None]
        best = rates.max(axis=0, keepdims=True) + 1e-3
        x = xp.stack([lr - la, xp.broadcast_to(la, lr.shape), lr - lm, lr, rates / best], axis=-1)
        return xp.argmax(xp.tanh(x @ w1 + b1) @ w2 + b2 + x @ wl, axis=0)
    return pf, learned


def time_ms(fn, sync, reps=30):
    for _ in range(3):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - t) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    if a.gpu:
        import cupy as xp
        sync = xp.cuda.Stream.null.synchronize
        label = f"GPU (CuPy), {xp.cuda.runtime.getDeviceProperties(0)['name'].decode()}"
        out = RESULTS / "speed_gpu.md"
    else:
        xp, sync, label, out = np, (lambda: None), "CPU (NumPy, single process)", RESULTS / "speed_cpu.md"

    pf, learned = build(xp)
    rng = np.random.default_rng(0)
    w = [xp.asarray(rng.standard_normal(s) * 0.3) for s in [(5, 16), (16,), (16,), (), (5,)]]
    rows = []
    for n in (10, 50, 100, 500, 1000, 5000):
        rates = xp.asarray(rng.random((n, N_PRBS)) * 5)
        avg = xp.asarray(rng.random(n) + 0.1)
        mean_rate = xp.asarray(rng.random(n) + 0.1)
        t_pf = time_ms(lambda: pf(rates, avg), sync)
        t_ml = time_ms(lambda: learned(rates, avg, mean_rate, *w), sync)
        rows.append((n, t_pf, t_ml))
        print(f"N={n:5d}  PF {t_pf:8.3f} ms   learned {t_ml:8.3f} ms", flush=True)

    md = [f"# Scheduling time per slot: {label}", "",
          f"{N_PRBS} PRBs, full-buffer. Slot budget at 30 kHz SCS = {SLOT_BUDGET_MS} ms (the decision is only part "
          "of it). 'x budget' = time / 0.5 ms.", "",
          "| users | PF | x budget | learned MLP | x budget |", "|---|---|---|---|---|"]
    for n, a_, b_ in rows:
        md.append(f"| {n} | {a_:.3f} ms | {a_ / SLOT_BUDGET_MS:.1f} | {b_:.3f} ms | {b_ / SLOT_BUDGET_MS:.1f} |")
    RESULTS.mkdir(exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
