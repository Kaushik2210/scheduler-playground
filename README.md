# Scheduler playground: who gets the next resource block?

Phase 5 of my NVIDIA Aerial / 6G learning path. A small downlink cell simulator with round
robin, max C/I, proportional fair (PF) and a learned scheduler, compared on cell throughput
and Jain's fairness index. Plus notes on how NVIDIA's [cuMAC](notes/CUMAC_NOTES.md) does it on
a GPU.

Earlier phases:
[ofdm-from-scratch](https://github.com/Kaushik2210/ofdm-from-scratch) ·
[nr-resource-grid](https://github.com/Kaushik2210/nr-resource-grid) ·
[sionna-channel-estimation](https://github.com/Kaushik2210/sionna-channel-estimation) ·
[ldpc-benchmark](https://github.com/Kaushik2210/ldpc-benchmark) ·
[cuda-demapper](https://github.com/Kaushik2210/cuda-demapper)

![Throughput vs fairness](results/frontier.png)

## The problem

Every 0.5 ms the base station hands each resource block (RB) to one user. Giving it to the
user with the best channel moves the most bits, but users far from the antenna then get nothing.

| scheduler | gives each RB to the user with the highest... |
|---|---|
| round robin | (nobody's metric: users take turns) |
| max C/I | `rate` |
| proportional fair | `rate / average throughput so far` |
| PF with exponent | `rate / average^beta`: beta 0 is max C/I, 1 is PF, larger is fairer |
| learned | output of a small network over 5 features of (user, RB) |

## Results

30 random user drops that training never saw, 20 users, 24 RBs. Mean across drops.

| scheduler | cell throughput (bit/s/Hz) | Jain's index | 5th-percentile user |
|---|---|---|---|
| round robin | 0.55 | 0.42 | 0.0032 |
| max C/I | 3.02 | 0.10 | 0.0000 |
| PF | 1.23 | 0.52 | 0.0101 |
| learned, PF objective (seed 0 / 1) | 1.28 / 1.27 | 0.51 / 0.52 | 0.0096 / 0.0094 |
| learned, fairness target 0.7 (seed 0 / 1) | 1.02 / 0.98 | 0.71 / 0.73 | 0.0102 / 0.0117 |

* **Max C/I** gets 2.5x PF's throughput by starving the weak users.
* **Round robin** is beaten by PF on both throughput and fairness.
* **Learned, PF objective:** about 4% more throughput than PF at nearly the same fairness.
  Paired on the same drops: +0.052 ± 0.003 and +0.044 ± 0.003 bit/s/Hz (standard error), for the
  two training seeds. Small, but it reproduces.
* **Learned, fairness target:** trained to keep Jain's index at 0.7, it lands there.

### At equal fairness, who moves more bits?

Comparing a fairer scheduler with PF on throughput alone is unfair, so I swept PF's exponent to
get its whole throughput-vs-fairness curve, and read that curve at the learned scheduler's Jain
index. Throughput gain of the fairness-target model over that curve:

| users | 5 | 10 | 20 (trained here) | 40 | 80 |
|---|---|---|---|---|---|
| seed 0 | +3.8% | +9.4% | +13.6% | +15.9% | +19.6% |
| seed 1 | +4.3% | +8.8% | +13.3% | +16.1% | +21.1% |

The gain holds for user counts it never trained on and grows with more users. My guess is that
the features comparing a user with its own typical channel and with the best user on that RB
matter more when there are more users to choose from. I have not tested that.

![Scaling with users](results/users.png)

Full tables: [results/comparison.md](results/comparison.md).

### Time per decision (CPU, NumPy, 273 PRBs)

| users | PF | learned |
|---|---|---|
| 10 | 0.012 ms | 0.73 ms |
| 100 | 0.058 ms | 7.8 ms |
| 500 | 0.64 ms | 49 ms |
| 1000 | 1.5 ms | 91 ms |

The slot is 0.5 ms. PF in NumPy exceeds it somewhere between 100 and 500 users; this learned
scheduler already exceeds it at 10. So the throughput gain above is not free, and it is the
reason schedulers like cuMAC run on GPUs. `benchmark_speed.py --gpu` runs the same thing with
CuPy; **I have not run it** (no NVIDIA GPU).

## Limits

* A teaching-sized model: single cell, single antenna, no interference, no HARQ or block errors,
  rates from a capped Shannon formula, full-buffer traffic, 24 RB groups.
* Channels are my own (path loss, shadowing, correlated Rayleigh fading), not Sionna or AODT.
  AODT needs a GPU I don't have.
* The baseline family is PF with one exponent. A better hand-designed scheduler could close some
  of the gap.
* Two training seeds per objective.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
python train.py --objective pf                       # 15 to 20 minutes on a laptop CPU
python train.py --objective fair --jain-target 0.7
python evaluate.py                                   # trained models are included; over 10 minutes
python benchmark_speed.py
```

## What I learned

* **PF is not a heuristic you can casually beat.** It is close to optimal for the sum of log
  throughputs, so a learned scheduler gains only a few percent on PF's own goal.
* **Learning helps more when the goal is one the classic formula wasn't designed for**, like
  "hold fairness at 0.7 and move as many bits as possible".
* **Compare at equal fairness.** Throughput alone makes the unfair scheduler look best, and
  fairness alone makes the slow one look best.
* **Compare on the same user drops.** The spread between drops is far bigger than the gap
  between schedulers; paired differences are what show it.
* **Latency is part of the design.** A better metric that misses the slot deadline is useless.
