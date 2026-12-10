"""A learned scheduler: a tiny MLP scores every (user, RB) pair; each RB goes to the top score.

Same structure as PF (argmax over users of a per-pair metric), but the metric is a learned
function of five features instead of the hand-written rate / avg. That keeps it cheap, makes it
easy to compare with PF, and means any gain has to come from a better metric, not from a more
powerful decision procedure.

Features for user n on RB m (all logs, so they are scale-free):
    0  log rate - log avg_tput      the PF metric
    1  log avg_tput                 how much this user has been served so far
    2  log rate - log mean_rate     how good this RB is for this user compared to its norm
    3  log rate                     absolute quality
    4  rate / best rate on this RB  how close this user is to the best user on this RB

Trained with evolution strategies (see train.py), so no gradients through the simulator.
"""
import numpy as np

EPS = 1e-3
N_FEATURES = 5


def features(rates: np.ndarray, avg_tput: np.ndarray, mean_rate: np.ndarray) -> np.ndarray:
    """rates (N, M) -> features (N, M, 5)."""
    lr = np.log(rates + EPS)
    la = np.log(avg_tput + EPS)[:, None]
    lm = np.log(mean_rate + EPS)[:, None]
    best = rates.max(axis=0, keepdims=True) + EPS
    return np.stack([lr - la, np.broadcast_to(la, lr.shape), lr - lm, lr, rates / best], axis=-1)


class MLP:
    """Features -> score, one hidden tanh layer. Parameters live in one flat vector (for ES)."""

    def __init__(self, hidden: int = 16):
        self.hidden = hidden
        self.sizes = [(N_FEATURES, hidden), (hidden,), (hidden,), (1,), (N_FEATURES,)]
        self.n_params = sum(int(np.prod(s)) for s in self.sizes)

    def unpack(self, theta):
        out, i = [], 0
        for s in self.sizes:
            k = int(np.prod(s))
            out.append(theta[i:i + k].reshape(s))
            i += k
        return out

    def init(self, rng, scale=0.3):
        return scale * rng.standard_normal(self.n_params)

    def score(self, theta, x):
        w1, b1, w2, b2, wl = self.unpack(theta)
        return np.tanh(x @ w1 + b1) @ w2 + b2[0] + x @ wl          # hidden layer + linear skip


class LearnedScheduler:
    def __init__(self, theta: np.ndarray, hidden: int = 16, name: str = "learned"):
        self.net, self.theta, self.name = MLP(hidden), np.asarray(theta, dtype=float), name

    def reset(self, n_users):
        pass

    def schedule(self, rates, state):
        x = features(rates, state.avg_tput, state.mean_rate)
        return np.argmax(self.net.score(self.theta, x), axis=0)

    def save(self, path):
        np.savez(path, theta=self.theta, hidden=self.net.hidden, name=self.name)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["theta"], int(d["hidden"]), str(d["name"]))
