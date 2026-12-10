"""Train the learned scheduler with evolution strategies (no gradients through the simulator).

    python train.py --objective pf          # maximise mean log throughput (what PF is built for)
    python train.py --objective fair --jain-target 0.7

Objectives
    pf    reward = mean over users of log(throughput). PF is close to optimal for this, so a
          learned scheduler that reaches it has rediscovered PF from the features: a sanity check.
    fair  reward = cell spectral efficiency, minus a penalty when Jain's index is below a target.
          No classical scheduler targets a fairness level directly; PF with exponent beta can only
          get there by tuning beta, so this is where learning has a chance to be useful.

ES: each iteration perturbs the parameters with antithetic Gaussian noise, scores every
perturbation on the SAME fresh user drops (common random numbers, which cuts variance), and
moves the parameters along the reward-weighted noise.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from sched.channel import CellConfig, make_episode
from sched.learned import LearnedScheduler, MLP
from sched.sim import run

RESULTS = Path(__file__).parent / "results"


def reward(metrics: dict, objective: str, jain_target: float) -> float:
    if objective == "pf":
        return metrics["log_utility"]
    return metrics["cell_se"] - 5.0 * max(0.0, jain_target - metrics["jain"])


def fitness(theta, episodes, objective, jain_target, hidden):
    sched = LearnedScheduler(theta, hidden)
    return float(np.mean([reward(run(r, sched), objective, jain_target) for r in episodes]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objective", choices=["pf", "fair"], default="pf")
    p.add_argument("--jain-target", type=float, default=0.7)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--pop", type=int, default=16, help="antithetic pairs per iteration")
    p.add_argument("--sigma", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--drops", type=int, default=3, help="user drops per fitness evaluation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    a = p.parse_args()

    cfg = CellConfig(n_slots=300)
    rng = np.random.default_rng(a.seed)
    net = MLP(a.hidden)
    theta = net.init(rng)
    tag = a.tag or (a.objective if a.objective == "pf" else f"fair{a.jain_target:g}")
    log = []
    t0 = time.time()
    for it in range(a.iters):
        # training drops use seeds >= 1000; evaluation in evaluate.py uses seeds < 1000
        episodes = [make_episode(cfg, 1000 + it * a.drops + k)[0] for k in range(a.drops)]
        eps = rng.standard_normal((a.pop, net.n_params))
        plus = np.array([fitness(theta + a.sigma * e, episodes, a.objective, a.jain_target, a.hidden) for e in eps])
        minus = np.array([fitness(theta - a.sigma * e, episodes, a.objective, a.jain_target, a.hidden) for e in eps])
        adv = (plus - minus)
        adv = adv / (adv.std() + 1e-9)
        theta = theta + a.lr * (adv[:, None] * eps).mean(axis=0)      # std-normalised antithetic ES step
        cur = fitness(theta, episodes, a.objective, a.jain_target, a.hidden)
        log.append(cur)
        if it % 5 == 0 or it == a.iters - 1:
            print(f"iter {it:3d}  reward {cur:8.4f}  ({time.time() - t0:5.0f}s)", flush=True)

    RESULTS.mkdir(exist_ok=True)
    LearnedScheduler(theta, a.hidden, name=f"learned ({tag})").save(RESULTS / f"learned_{tag}.npz")
    np.save(RESULTS / f"train_curve_{tag}.npy", np.array(log))
    print("saved", RESULTS / f"learned_{tag}.npz")


if __name__ == "__main__":
    main()
