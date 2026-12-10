import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sched.channel import CellConfig, fading_power, make_episode, snr_to_rate  # noqa: E402
from sched.learned import LearnedScheduler, MLP, features  # noqa: E402
from sched.schedulers import MaxCI, ProportionalFair, RoundRobin  # noqa: E402
from sched.sim import State, evaluate, jain, run  # noqa: E402

CFG = CellConfig(n_users=8, n_rbs=12, n_slots=150)


def state(avg, mean_rate=None, t=0):
    avg = np.asarray(avg, dtype=float)
    return State(avg_tput=avg, mean_rate=avg.copy() if mean_rate is None else mean_rate, t=t)


# ---------------------------------------------------------------- Jain's index
def test_jain_bounds_and_known_values():
    assert jain(np.ones(10)) == pytest.approx(1.0)
    assert jain(np.array([5.0, 0, 0, 0])) == pytest.approx(0.25)
    assert jain(np.array([1.0, 3.0])) == pytest.approx(16 / 20)


def test_jain_is_scale_invariant():
    x = np.random.default_rng(0).random(7)
    assert jain(x) == pytest.approx(jain(100 * x))


# ---------------------------------------------------------------- channel
def test_episode_shape_determinism_and_rate_cap():
    r1, db1 = make_episode(CFG, 3)
    r2, db2 = make_episode(CFG, 3)
    assert r1.shape == (150, 8, 12) and np.array_equal(r1, r2) and np.array_equal(db1, db2)
    assert r1.min() >= 0 and r1.max() <= CFG.rate_cap + 1e-12
    assert not np.array_equal(r1, make_episode(CFG, 4)[0])


def test_fading_has_unit_mean_power_and_requested_time_correlation():
    cfg = CellConfig(n_users=200, n_rbs=8, n_slots=400, rho=0.9)
    p = fading_power(cfg, np.random.default_rng(0))
    assert p.mean() == pytest.approx(1.0, abs=0.05)
    # |h|^2 correlation between slots is rho^2 for complex Gaussian fading
    a, b = p[:-1].ravel() - 1, p[1:].ravel() - 1
    assert np.corrcoef(a, b)[0, 1] == pytest.approx(0.9 ** 2, abs=0.03)


def test_fading_is_constant_inside_a_coherence_block_and_differs_across():
    cfg = CellConfig(n_users=4, n_rbs=8, n_slots=20, coherence_rbs=4)
    p = fading_power(cfg, np.random.default_rng(1))
    assert np.array_equal(p[:, :, 0], p[:, :, 3]) and not np.array_equal(p[:, :, 3], p[:, :, 4])


def test_rate_is_monotone_in_snr():
    s = np.logspace(-2, 4, 50)
    r = snr_to_rate(s, CFG)
    assert (np.diff(r) >= 0).all()


# ---------------------------------------------------------------- schedulers
def test_max_ci_picks_the_best_user_on_every_rb():
    rates = np.random.default_rng(0).random((6, 10))
    assert np.array_equal(MaxCI().schedule(rates, state(np.ones(6))), rates.argmax(axis=0))


def test_pf_beta_zero_equals_max_ci():
    rates = np.random.default_rng(1).random((6, 10))
    st = state(np.random.default_rng(2).random(6) + 0.1)
    assert np.array_equal(ProportionalFair(0.0).schedule(rates, st), MaxCI().schedule(rates, st))


def test_pf_divides_by_average_throughput():
    rates = np.array([[2.0], [1.0]])           # user 0 has the better channel right now
    assert ProportionalFair(1.0).schedule(rates, state([1.0, 1.0]))[0] == 0
    assert ProportionalFair(1.0).schedule(rates, state([10.0, 1.0]))[0] == 1   # but has been served a lot


def test_pf_large_beta_favours_the_least_served_user():
    rates = np.array([[5.0], [1.0]])
    assert ProportionalFair(3.0).schedule(rates, state([2.0, 1.0]))[0] == 1


def test_round_robin_gives_every_user_equal_rbs_over_a_cycle():
    rr, n_rbs, n = RoundRobin(), 12, 8
    rr.reset(n)
    counts = np.zeros(n)
    for t in range(n):                         # 8 slots x 12 RBs = 96 grants = 12 per user
        counts += np.bincount(rr.schedule(np.zeros((n, n_rbs)), state(np.ones(n), t=t)), minlength=n)
    assert (counts == 12).all()


# ---------------------------------------------------------------- simulation accounting
@pytest.mark.parametrize("factory", [RoundRobin, MaxCI, ProportionalFair])
def test_user_throughputs_add_up_to_cell_throughput_and_rb_shares_sum_to_one(factory):
    rates, _ = make_episode(CFG, 5)
    m = run(rates, factory(), warmup=50)
    assert m["rb_share"].sum() == pytest.approx(1.0)
    assert m["cell_se"] == pytest.approx(m["user_tput"].sum())
    assert 1.0 / CFG.n_users - 1e-9 <= m["jain"] <= 1.0 + 1e-9


def test_accounting_matches_a_hand_computed_episode():
    # 2 users, 2 RBs, 3 slots, no warm-up; max C/I; throughput = sum of best rates / (RBs * slots)
    rates = np.array([[[1.0, 4.0], [3.0, 2.0]], [[5.0, 1.0], [2.0, 2.0]], [[1.0, 1.0], [1.0, 6.0]]])
    m = run(rates, MaxCI(), warmup=0)
    best = rates.max(axis=1)                   # (T, M)
    assert m["cell_se"] == pytest.approx(best.sum() / (2 * 3))


def test_max_ci_beats_round_robin_on_throughput_but_not_on_fairness():
    seeds = range(6)
    ci, rr = evaluate(MaxCI, CFG, seeds), evaluate(RoundRobin, CFG, seeds)
    assert ci["cell_se"] > 2 * rr["cell_se"]
    assert ci["jain"] < rr["jain"]


def test_beta_sweep_trades_throughput_for_fairness_monotonically():
    seeds = range(6)
    res = [evaluate(lambda b=b: ProportionalFair(b), CFG, seeds) for b in (0.0, 0.5, 1.0, 2.0)]
    assert all(res[i]["cell_se"] > res[i + 1]["cell_se"] for i in range(3))
    assert all(res[i]["jain"] < res[i + 1]["jain"] for i in range(3))


def test_plain_pf_maximises_log_utility_among_the_beta_family():
    seeds = range(8)
    util = {b: evaluate(lambda b=b: ProportionalFair(b), CFG, seeds)["log_utility"] for b in (0.5, 1.0, 2.0)}
    assert util[1.0] == max(util.values())


# ---------------------------------------------------------------- learned scheduler
def test_features_shape_and_finiteness_even_with_zero_rates():
    f = features(np.zeros((5, 7)), np.zeros(5), np.zeros(5))
    assert f.shape == (5, 7, 5) and np.isfinite(f).all()


def test_mlp_param_count_and_unpack_roundtrip():
    net = MLP(16)
    theta = np.arange(net.n_params, dtype=float)
    parts = net.unpack(theta)
    assert sum(p.size for p in parts) == net.n_params
    assert np.array_equal(np.concatenate([p.ravel() for p in parts]), theta)


def test_learned_scheduler_returns_valid_assignment_and_is_deterministic():
    rates, _ = make_episode(CFG, 2)
    theta = MLP(16).init(np.random.default_rng(0))
    a = run(rates, LearnedScheduler(theta), warmup=50)
    b = run(rates, LearnedScheduler(theta), warmup=50)
    assert np.array_equal(a["user_tput"], b["user_tput"])
    assert a["rb_share"].sum() == pytest.approx(1.0)


def test_a_hand_built_network_can_reproduce_pf():
    """A linear score equal to feature 0 (log rate - log avg) is exactly PF, which shows the
    feature set contains the PF metric and the learned scheduler can in principle match it."""
    net = MLP(16)
    theta = np.zeros(net.n_params)
    parts = net.unpack(theta)
    parts[4][0] = 1.0                                   # linear skip weight on feature 0
    flat = np.concatenate([p.ravel() for p in parts])
    rates, _ = make_episode(CFG, 7)
    learned = run(rates, LearnedScheduler(flat), warmup=50)
    pf = run(rates, ProportionalFair(1.0), warmup=50)
    # identical up to the EPS inside the log features; assignments should agree almost everywhere
    assert np.allclose(learned["user_tput"], pf["user_tput"], rtol=0.05, atol=1e-3)


def test_save_and_load_roundtrip(tmp_path):
    theta = MLP(8).init(np.random.default_rng(3))
    s = LearnedScheduler(theta, hidden=8, name="x")
    s.save(tmp_path / "m.npz")
    t = LearnedScheduler.load(tmp_path / "m.npz")
    assert np.array_equal(t.theta, theta) and t.net.hidden == 8 and t.name == "x"
