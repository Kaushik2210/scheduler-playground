"""Slot-by-slot simulation loop and the metrics reported for every scheduler.

Full-buffer traffic: every user always has data. Each slot, the scheduler gives every RB to
exactly one user; the user gets the rate that RB can carry at that moment.

A scheduler is any object with `reset(n_users)` and `schedule(rates, state) -> (M,) int array`,
where `rates` is the (N, M) rate matrix of the current slot and `state` carries the running
averages every scheduler may use.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    avg_tput: np.ndarray      # (N,) exponentially averaged throughput, bits per RB per slot
    mean_rate: np.ndarray     # (N,) exponentially averaged rate the user sees on a typical RB
    t: int = 0


def jain(x: np.ndarray) -> float:
    """Jain's fairness index: 1 when all equal, 1/N when one user gets everything."""
    x = np.asarray(x, dtype=float)
    return float(x.sum() ** 2 / (len(x) * (x ** 2).sum() + 1e-30))


def run(rates: np.ndarray, scheduler, tc: float = 100.0, warmup: int = 100) -> dict:
    """Run one episode. rates: (T, N, M). Returns per-user throughput and summary metrics.

    Throughput is bits/s/Hz averaged over time and over the cell's RBs, so the per-user numbers
    add up to the cell spectral efficiency. `tc` is the averaging window in slots (PF memory).
    """
    n_slots, n_users, n_rbs = rates.shape
    scheduler.reset(n_users)
    state = State(avg_tput=np.full(n_users, 1e-3), mean_rate=rates[0].mean(axis=1) + 1e-3)
    cols = np.arange(n_rbs)
    total = np.zeros(n_users)
    rb_count = np.zeros(n_users)
    a = 1.0 / tc
    for t in range(n_slots):
        r = rates[t]
        state.t = t
        idx = scheduler.schedule(r, state)
        got = np.bincount(idx, weights=r[idx, cols], minlength=n_users) / n_rbs
        state.avg_tput = (1 - a) * state.avg_tput + a * got
        state.mean_rate = (1 - a) * state.mean_rate + a * r.mean(axis=1)
        if t >= warmup:
            total += got
            rb_count += np.bincount(idx, minlength=n_users)
    n_eval = n_slots - warmup
    user = total / n_eval
    return {
        "user_tput": user,
        "rb_share": rb_count / (n_eval * n_rbs),
        "cell_se": float(user.sum()),
        "jain": jain(user),
        "p5": float(np.percentile(user, 5)),
        "log_utility": float(np.log(user + 1e-4).mean()),
    }


def evaluate(scheduler_factory, cfg, seeds, tc: float = 100.0, warmup: int = 100) -> dict:
    """Average the metrics over independent user drops. Returns mean and std per metric, plus the
    per-drop `rows` (columns: cell_se, jain, p5, log_utility) so callers can pair drops."""
    from .channel import make_episode
    rows = []
    for s in seeds:
        rates, _ = make_episode(cfg, s)
        m = run(rates, scheduler_factory(), tc, warmup)
        rows.append([m["cell_se"], m["jain"], m["p5"], m["log_utility"]])
    rows = np.array(rows)
    names = ("cell_se", "jain", "p5", "log_utility")
    out = {"rows": rows}          # per-drop values, in `names` order, for paired comparisons
    for j, name in enumerate(names):
        out[name] = float(rows[:, j].mean())
        out[name + "_std"] = float(rows[:, j].std(ddof=1)) if len(rows) > 1 else 0.0
    return out
