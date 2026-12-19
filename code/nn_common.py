"""
nn_common.py  -  Thesis V2: shared, framework-free helpers for every neural-network step
                   (data loading, scaling, batching, error measure, paired test, decision rule)

WHY A SEPARATE FILE
    The basic NN, TL-A, TL-B and TL-C must all read data, scale inputs and score predictions in
    exactly the same way; otherwise differences between them could come from bookkeeping instead of
    from the method.  This file holds those shared pieces.  It does not use PyTorch, so every part of
    it can be tested on its own.

CONTENTS
    load_source()        Severson cells: static descriptors, cycle numbers, smoothed capacity (truth)
    Scaler               z-score fitted on training cells only; columns constant in the source -> 0
    make_batch()         padded arrays for a group of cells with N observed cycles each
    rmse_per_cell()      RMSE of Q/Q_nom, only on the scored cycles (after the observed window)
    wilcoxon_greater()   exact one-sided Wilcoxon signed-rank test (paired, per cell)
    seed_rule()          the pre-registered rule: >= 5 % lower median, p < 0.05, in >= 4 of 5 seeds
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "outputs" / "n0_inputs" / "static_inputs.csv"
SEQ = ROOT / "outputs" / "n0_inputs" / "severson_sequences.csv"
SPLIT = ROOT / "outputs" / "sp1_split" / "source_split.csv"
Q_NOM = 1.1
POS_SCALE = 1000.0                       # cycle position input = cycle / 1000 (fixed, not fitted)
N_OBS_LEVELS = (0, 25, 50, 100)          # L0 and the L1 budgets (pre-registration D3)
STATIC_NOPHYS = ["ch_C1", "ch_Q1", "ch_C2", "dis_C1", "dis_C2", "dis_C3", "dis_C4"]   # use case only
SESOI, ALPHA, MIN_SEEDS = 0.05, 0.05, 4  # pre-registered rule (page 10 sec. 8.3 / 8.7)


def running_median(x, w=5):
    """Same smoothing as TW1 (centred, shorter window at the ends)."""
    return pd.Series(np.asarray(x, float)).rolling(w, center=True, min_periods=1).median().to_numpy()


def load_source(static_cols=STATIC_NOPHYS, static_path=STATIC, seq_path=SEQ, split_path=SPLIT):
    """Severson source cells -> dict cell -> {static, cycle, y, role}.  y = smoothed Q / Q_nom."""
    st = pd.read_csv(static_path)
    st = st[st.domain == "Severson"].set_index("cell")
    seq = pd.read_csv(seq_path)
    split = pd.read_csv(split_path).set_index("cell")
    missing = set(split.index) ^ set(st.index)
    if missing:
        raise ValueError(f"split and static table disagree on cells: {sorted(missing)[:5]} ...")
    cells = {}
    for c, g in seq.groupby("cell"):
        g = g.sort_values("cycle")
        if np.any(np.diff(g.cycle) <= 0):
            raise ValueError(f"{c}: cycle numbers not increasing")
        y = running_median(g.q_ah.to_numpy(), 5) / Q_NOM
        if not np.all(np.isfinite(y)) or y.min() < 0.5 or y.max() > 1.2:
            raise ValueError(f"{c}: implausible capacity values")
        cells[c] = dict(static=st.loc[c, static_cols].to_numpy(float), cycle=g.cycle.to_numpy(float),
                        y=y, role=split.loc[c, "role"], batch=st.loc[c, "batch"])
    if set(cells) != set(split.index):
        raise ValueError("sequence table and split disagree on cells")
    return cells


class Scaler:
    """z-score: (x - mean) / std, fitted on TRAINING rows only.  A column that is constant in the
    training data (std = 0, e.g. all Severson discharge stages = 4C) gets std = 1, so it becomes 0 for
    every source cell and (x - mean) in its own unit (C-rate) for a target cell."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean = X.mean(axis=0)
        sd = X.std(axis=0)
        self.constant = sd < 1e-12
        self.std = np.where(self.constant, 1.0, sd)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean) / self.std


def make_batch(cells, names, n_obs, scaler):
    """Padded arrays for the cells `names`, each with n_obs[i] observed cycles.
    Returns static (B, S), seq (B, T, 3) = [position, observed Q/Q_nom or 0, observed flag],
    target (B, T), score_mask (B, T) = real cycle AND not observed (the cycles that are predicted)."""
    T = max(len(cells[c]["y"]) for c in names)
    B = len(names)
    static = scaler.transform(np.stack([cells[c]["static"] for c in names]))
    seq = np.zeros((B, T, 3), np.float32)
    target = np.zeros((B, T), np.float32)
    score = np.zeros((B, T), bool)
    for i, c in enumerate(names):
        y, cyc, n = cells[c]["y"], cells[c]["cycle"], int(n_obs[i])
        L = len(y)
        if n >= L:
            raise ValueError(f"{c}: {n} observed cycles leave nothing to predict")
        seq[i, :L, 0] = cyc / POS_SCALE
        seq[i, L:, 0] = (cyc[-1] + np.arange(1, T - L + 1)) / POS_SCALE   # padding keeps counting
        seq[i, :n, 1] = y[:n]
        seq[i, :n, 2] = 1.0
        target[i, :L] = y
        score[i, n:L] = True
    return static.astype(np.float32), seq, target, score


def rmse_per_cell(pred, target, score):
    """RMSE of Q/Q_nom per cell over the scored cycles only."""
    err = np.where(score, (pred - target) ** 2, 0.0)
    return np.sqrt(err.sum(axis=1) / score.sum(axis=1))


def wilcoxon_greater(d):
    """Exact one-sided Wilcoxon signed-rank test, H1: the median of d is > 0.
    Zeros are dropped; ties get average ranks; the exact null distribution is enumerated
    (2^n sign patterns, fine up to n = 20).  Returns the p-value."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError("exact enumeration limited to n <= 20")
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w_obs = ranks[d > 0].sum()
    signs = np.array(list(product([0, 1], repeat=n)), dtype=float)
    w_null = signs @ ranks
    return float(np.mean(w_null >= w_obs - 1e-9))


def seed_rule(err_base, err_new):
    """Pre-registered rule for ONE seed: the new arm wins if its median per-cell error is >= 5 % lower
    AND the one-sided paired Wilcoxon test gives p < 0.05.  Returns (gain, p, passed)."""
    err_base, err_new = np.asarray(err_base), np.asarray(err_new)
    gain = 1 - np.median(err_new) / np.median(err_base)
    p = wilcoxon_greater(err_base - err_new)
    return float(gain), float(p), bool(gain >= SESOI and p < ALPHA)


def selftest():
    # scaler: fitted on train only, constant columns -> 0 for source, own unit for others
    Xtr = np.array([[1.0, 4.0], [3.0, 4.0]])
    s = Scaler().fit(Xtr)
    assert np.allclose(s.transform(Xtr)[:, 1], 0) and np.allclose(s.transform([[2.0, 2.0]]), [[0.0, -2.0]])
    # batch: masks and padding
    cells = {"a": dict(static=np.array([1.0, 4.0]), cycle=np.arange(2, 12.0), y=np.linspace(1, .9, 10)),
             "b": dict(static=np.array([3.0, 4.0]), cycle=np.arange(2, 8.0), y=np.linspace(1, .95, 6))}
    st, seq, tg, sc = make_batch(cells, ["a", "b"], [3, 0], s)
    assert seq.shape == (2, 10, 3) and sc[0].sum() == 7 and sc[1].sum() == 6 and not sc[1, 6:].any()
    assert seq[0, :3, 2].sum() == 3 and seq[0, 3:, 1].sum() == 0 and seq[1, :, 2].sum() == 0
    assert np.allclose(seq[1, 6:, 0], (7 + np.arange(1, 5)) / POS_SCALE)
    try:
        make_batch(cells, ["b"], [6], s); raise AssertionError("full observation accepted")
    except ValueError:
        pass
    # RMSE only on scored cycles
    pred = tg.copy(); pred[0, :3] += 1.0                     # error only inside the observed window
    assert np.allclose(rmse_per_cell(pred, tg, sc), 0)
    # exact Wilcoxon: 16 cells all improved -> p = 1/65536; symmetric data -> p about 0.5
    assert abs(wilcoxon_greater(np.arange(1, 17)) - 1 / 2 ** 16) < 1e-12
    assert 0.4 < wilcoxon_greater(np.r_[np.arange(1, 9), -np.arange(1, 9)]) < 0.6
    # rule
    base = np.full(16, 0.020); new = base * 0.90
    assert seed_rule(base, new)[2] and not seed_rule(base, base * 0.97)[2]
    print("SELF-TEST nn_common PASSED (scaler, batching and masks, per-cell RMSE, exact Wilcoxon, rule)")


if __name__ == "__main__":
    selftest()
