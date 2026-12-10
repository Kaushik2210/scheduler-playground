"""Compare all schedulers on held-out user drops and write tables and plots to results/.

    python evaluate.py

Evaluation drops use seeds 0..29; training (train.py) only ever sees seeds >= 1000, so the
learned schedulers are scored on cells they have never seen.
"""
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sched.channel import CellConfig
from sched.learned import LearnedScheduler
from sched.schedulers import MaxCI, ProportionalFair, RoundRobin
from sched.sim import evaluate

RESULTS = Path(__file__).parent / "results"
SEEDS = range(30)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def learned_models():
    out = []
    for p in sorted(RESULTS.glob("learned_*.npz")):
        out.append(LearnedScheduler.load(p))
    return out


def fmt(m, key, digits=3):
    return f"{m[key]:.{digits}f} ± {m[key + '_std']:.{digits}f}"


def main():
    cfg = CellConfig()
    models = learned_models()
    contenders = [("round robin", RoundRobin), ("max C/I", MaxCI), ("PF", ProportionalFair)]
    contenders += [(m.name, (lambda m=m: LearnedScheduler(m.theta, m.net.hidden, m.name))) for m in models]

    # ---- 1. main table
    rows = {name: evaluate(f, cfg, SEEDS) for name, f in contenders}
    md = [f"# Scheduler comparison ({len(SEEDS)} held-out user drops, N={cfg.n_users} users, M={cfg.n_rbs} RBs)", "",
          "Mean ± std across drops. SE = cell spectral efficiency (bit/s/Hz). p5 = 5th-percentile user "
          "throughput, the cell edge. Log utility = mean log user throughput (PF's objective).", "",
          "| scheduler | cell SE | Jain | p5 user | log utility |", "|---|---|---|---|---|"]
    for name, m in rows.items():
        md.append(f"| {name} | {fmt(m, 'cell_se')} | {fmt(m, 'jain')} | {fmt(m, 'p5', 4)} | {fmt(m, 'log_utility')} |")

    # ---- 2. throughput-fairness frontier from the PF-exponent family
    beta_rows = {b: evaluate(lambda b=b: ProportionalFair(b), cfg, SEEDS) for b in BETAS}
    md += ["", "## PF exponent sweep (metric = rate / avg^beta)", "",
           "| beta | cell SE | Jain | p5 user | log utility |", "|---|---|---|---|---|"]
    for b, m in beta_rows.items():
        md.append(f"| {b:g} | {fmt(m, 'cell_se')} | {fmt(m, 'jain')} | {fmt(m, 'p5', 4)} | {fmt(m, 'log_utility')} |")

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot([m["jain"] for m in beta_rows.values()], [m["cell_se"] for m in beta_rows.values()],
            "o-", color="0.5", label="PF with exponent beta")
    for b, m in beta_rows.items():
        ax.annotate(f"β={b:g}", (m["jain"], m["cell_se"]), textcoords="offset points", xytext=(5, 4), fontsize=7)
    marks = {"round robin": "s", "max C/I": "^", "PF": "D"}
    for name, m in rows.items():
        ax.scatter(m["jain"], m["cell_se"], s=60, marker=marks.get(name, "*"), zorder=3, label=name)
    ax.set_xlabel("Jain's fairness index (higher = fairer)")
    ax.set_ylabel("cell spectral efficiency (bit/s/Hz)")
    ax.set_title("Throughput vs fairness")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "frontier.png", dpi=150)
    plt.close(fig)

    # ---- 3. scaling with the number of users (also tests learned schedulers on N they never saw)
    ns = (5, 10, 20, 40, 80)
    series = {}
    for name, f in contenders:
        series[name] = [evaluate(f, replace(cfg, n_users=n), range(12)) for n in ns]
    md += ["", "## Number of users (12 drops each)", "", "Cell spectral efficiency (bit/s/Hz); Jain's index in brackets.", "",
           "| scheduler | " + " | ".join(f"N={n}" for n in ns) + " |", "|---|" + "---|" * len(ns)]
    for name, ms in series.items():
        md.append(f"| {name} | " + " | ".join(f"{m['cell_se']:.2f} ({m['jain']:.2f})" for m in ms) + " |")
    if models:
        md += ["", f"Learned schedulers were trained at N={cfg.n_users}; other N tests how far they transfer."]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for name, ms in series.items():
        axs[0].plot(ns, [m["cell_se"] for m in ms], "o-", label=name)
        axs[1].plot(ns, [m["jain"] for m in ms], "o-", label=name)
    axs[0].set_ylabel("cell spectral efficiency (bit/s/Hz)")
    axs[1].set_ylabel("Jain's fairness index")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xlabel("number of users")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    axs[0].set_title("Multi-user diversity: more users, more throughput")
    fig.tight_layout()
    fig.savefig(RESULTS / "users.png", dpi=150)
    plt.close(fig)

    # ---- 4. paired differences vs PF on the same drops (the std across drops is mostly drop-to-drop
    #         variation that cancels when the same cells are compared)
    if models:
        pf_rows = rows["PF"]["rows"]
        md += ["", "## Paired difference vs PF, same 30 drops (mean ± standard error)", "",
               "| scheduler | cell SE | Jain | log utility |", "|---|---|---|---|"]
        for m in models:
            d = rows[m.name]["rows"] - pf_rows
            se = d.std(axis=0, ddof=1) / np.sqrt(len(d))
            md.append(f"| {m.name} | {d[:, 0].mean():+.3f} ± {se[0]:.3f} | {d[:, 1].mean():+.3f} ± {se[1]:.3f} "
                      f"| {d[:, 3].mean():+.3f} ± {se[3]:.3f} |")

    # ---- 5. matched fairness: at the same Jain index, who delivers more throughput?
    fine = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 8.0)
    md += ["", "## Matched fairness: throughput at the same Jain index", "",
           "For each learned scheduler, the PF-exponent curve (beta swept finely, same drops) is interpolated at the "
           "learned scheduler's Jain index. 'gain' = learned SE / curve SE - 1. 30 drops at N=20, 12 otherwise.", "",
           "| scheduler | N | Jain | learned SE | PF-exponent SE at same Jain | gain |", "|---|---|---|---|---|---|"]
    for m in models:
        for n in (5, 10, 20, 40, 80):
            c, sd = replace(cfg, n_users=n), (SEEDS if n == 20 else range(12))
            lm = evaluate(lambda m=m: LearnedScheduler(m.theta, m.net.hidden, m.name), c, sd)
            pts = sorted((evaluate(lambda b=b: ProportionalFair(b), c, sd) for b in fine), key=lambda r: r["jain"])
            js, ses = [r["jain"] for r in pts], [r["cell_se"] for r in pts]
            if not (js[0] <= lm["jain"] <= js[-1]):
                md.append(f"| {m.name} | {n} | {lm['jain']:.2f} | {lm['cell_se']:.2f} | (outside swept range) | n/a |")
                continue
            ref = float(np.interp(lm["jain"], js, ses))
            md.append(f"| {m.name} | {n} | {lm['jain']:.2f} | {lm['cell_se']:.2f} | {ref:.2f} | {lm['cell_se'] / ref - 1:+.1%} |")

    (RESULTS / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
