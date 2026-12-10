"""The classic schedulers. Each RB goes to the user with the highest metric on that RB.

    round robin   metric ignores the channel; users take turns, so every user gets the same
                  number of RBs. Fair in resources, wasteful in rate.
    max C/I       metric = rate. Always picks the user who can carry the most bits right now.
                  Highest cell throughput, starves users with poor average channels.
    proportional  metric = rate / (user's average throughput). Serves a user when its channel
    fair (PF)     is good *relative to its own history*. The standard compromise.
    PF with       metric = rate / avg^beta. beta = 0 is max C/I, beta = 1 is PF, larger beta
    exponent      pushes towards equal throughput. One knob that traces the whole
                  throughput-vs-fairness curve, used as the baseline the learned scheduler has
                  to beat.

All of them are array operations over the (N users, M RBs) matrix, which is why moving them to
a GPU is natural: it is an argmax over a matrix.
"""
import numpy as np

EPS = 1e-9


class RoundRobin:
    name = "round robin"

    def reset(self, n_users):
        self.n = n_users

    def schedule(self, rates, state):
        n_rbs = rates.shape[1]
        return (state.t * n_rbs + np.arange(n_rbs)) % self.n


class MaxCI:
    name = "max C/I"

    def reset(self, n_users):
        pass

    def schedule(self, rates, state):
        return np.argmax(rates, axis=0)


class ProportionalFair:
    def __init__(self, beta: float = 1.0):
        self.beta = beta
        self.name = "PF" if beta == 1.0 else f"PF beta={beta:g}"

    def reset(self, n_users):
        pass

    def schedule(self, rates, state):
        weight = np.maximum(state.avg_tput, EPS) ** self.beta
        return np.argmax(rates / weight[:, None], axis=0)


def baselines():
    return [RoundRobin, MaxCI, ProportionalFair]
