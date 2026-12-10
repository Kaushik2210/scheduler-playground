"""A small downlink cell: N users with different average SNRs and time-correlated fading.

The channel is generated for a whole episode at once and returned as achievable rates, an
array of shape (T, N, M): slot t, user n, resource-block group m, in bits/s/Hz.

This is a teaching-sized model, not a 3GPP channel. What it keeps is what a scheduler cares
about: users differ a lot in average quality (path loss, shadowing), and each user's quality
on each RB changes from slot to slot, so there is something to exploit (multi-user diversity)
and something to protect (the weak users).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CellConfig:
    n_users: int = 20
    n_rbs: int = 24              # scheduling units per slot (RB groups), not 273 PRBs
    n_slots: int = 400
    rho: float = 0.9             # fading correlation between consecutive slots (AR(1))
    coherence_rbs: int = 4       # neighbouring RBs inside one block fade together
    snr0_db: float = 25.0        # mean SNR of a user at the reference distance
    pathloss_exp: float = 3.5
    shadow_db: float = 4.0
    min_dist: float = 0.1        # users live between min_dist and 1 (cell radius = 1)
    rate_backoff: float = 0.75   # truncated-Shannon implementation loss
    rate_cap: float = 7.4        # bits/s/Hz, roughly 256-QAM at high code rate


def user_mean_snr_db(cfg: CellConfig, rng: np.random.Generator) -> np.ndarray:
    """Average SNR per user from a random drop in a disc (uniform in area)."""
    d = cfg.min_dist + (1.0 - cfg.min_dist) * np.sqrt(rng.random(cfg.n_users))
    snr = cfg.snr0_db - 10 * cfg.pathloss_exp * np.log10(d / cfg.min_dist)
    return snr + cfg.shadow_db * rng.standard_normal(cfg.n_users)


def fading_power(cfg: CellConfig, rng: np.random.Generator) -> np.ndarray:
    """|h|^2 of unit-mean Rayleigh fading, shape (T, N, M); AR(1) in time, blocky in frequency."""
    n_blocks = -(-cfg.n_rbs // cfg.coherence_rbs)
    shape = (cfg.n_users, n_blocks)

    def cn():
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

    h = cn()
    out = np.empty((cfg.n_slots, cfg.n_users, n_blocks))
    innov = np.sqrt(1.0 - cfg.rho ** 2)
    for t in range(cfg.n_slots):
        out[t] = np.abs(h) ** 2
        h = cfg.rho * h + innov * cn()
    return np.repeat(out, cfg.coherence_rbs, axis=2)[:, :, :cfg.n_rbs]


def snr_to_rate(snr_lin: np.ndarray, cfg: CellConfig) -> np.ndarray:
    return np.minimum(cfg.rate_backoff * np.log2(1.0 + snr_lin), cfg.rate_cap)


def make_episode(cfg: CellConfig, seed: int):
    """One user drop plus its fading. Returns (rates (T,N,M), mean_snr_db (N,))."""
    rng = np.random.default_rng(seed)
    mean_db = user_mean_snr_db(cfg, rng)
    snr = 10 ** (mean_db / 10)[None, :, None] * fading_power(cfg, rng)
    return snr_to_rate(snr, cfg), mean_db
