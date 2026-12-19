"""
tlb_common.py  -  Thesis V2: shared pieces of TL-B (feature alignment with MMD)

WHAT TL-B DOES (engineering view)
    The network is trained on labelled SOURCE cells as before.  At the same time, the internal features of
    the network (the 32 numbers of the last LSTM layer, at each cycle of the observed window) are computed
    for TARGET cells too - this needs only their inputs, no capacity labels - and a penalty pulls the two
    clouds of features together.  The idea: if the network "sees" source and target the same way inside,
    what it learned on the source should carry over.

MMD (maximum mean discrepancy; Gretton et al. 2012, JMLR 13)
    A distance between two clouds of points: compare the average similarity within each cloud with the
    average similarity across the clouds.  Similarity = Gaussian kernel exp(-d^2 / bandwidth).  Several
    bandwidths (0.5x, 1x, 2x the median squared distance) are summed ("multi-kernel", as in DAN, Long et al.
    2015), so no bandwidth has to be tuned.  MMD^2 = 0 when the two clouds have the same distribution.

DECISIONS (user, 19 Dec 2026, 13:30 CET; page 11, TL-B)
    features aligned : last LSTM layer, over the observed window (first N cycles)
    lambda           : chosen from 0.1 / 1 / 10 on half of the pseudo-target cells; the pre-registered
                       B-vs-E rule is tested on the other half
    E                : only if MMD fails the rule ("MMD first")
"""

import numpy as np
import torch
from torch import nn

import nn_common as nc
import nn0_mlp_test as nn0

MMD_POINTS = 512          # feature vectors sampled per domain and step (keeps the kernel matrix small)
BW_FACTORS = (0.5, 1.0, 2.0)


def features_and_output(model, static, seq):
    """Same computation as nn0.SeqNet.forward (plain arm), but also returns the last-layer LSTM features."""
    B, T, _ = seq.shape
    x = torch.cat([static.unsqueeze(1).expand(B, T, static.shape[1]), seq], dim=2)
    out, _ = model.lstm(x)
    return out, model.head(out).squeeze(-1)


def mmd2(a, b, gen=None):
    """Multi-kernel Gaussian MMD^2 (biased estimator) between point clouds a (n x d) and b (m x d)."""
    if a.shape[0] > MMD_POINTS:
        a = a[torch.randperm(a.shape[0], generator=gen, device="cpu")[:MMD_POINTS].to(a.device)]
    if b.shape[0] > MMD_POINTS:
        b = b[torch.randperm(b.shape[0], generator=gen, device="cpu")[:MMD_POINTS].to(b.device)]
    x = torch.cat([a, b], 0)
    d2 = torch.cdist(x, x) ** 2
    med = d2.detach()[d2.detach() > 0].median() if (d2.detach() > 0).any() else torch.tensor(1.0, device=x.device)
    k = sum(torch.exp(-d2 / (f * med)) for f in BW_FACTORS)
    n = a.shape[0]
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def window_features(model, cells, names, n, scaler, device):
    """Last-layer features of the first n cycles of each cell (n observed), flattened to (cells*n) x 32."""
    st, seq, _, _ = nc.make_batch(cells, names, [n] * len(names), scaler)
    f, _ = features_and_output(model, torch.tensor(st, device=device), torch.tensor(seq, device=device))
    return f[:, :n, :].reshape(-1, f.shape[-1])


def train_mmd(seed, cells, train, val, scaler, device, tgt_cells, tgt_names, n_window, lam,
              max_epochs=nn0.MAX_EPOCHS, patience=nn0.PATIENCE):
    """Joint training from scratch: source MSE (random N as in NN-0/NN-1) + lam * MMD^2 between the window
    features of source and target cells.  Early stopping on the source validation cells.  lam = 0 gives
    exactly the plain training recipe (no alignment), so the comparison is paired."""
    nn0.set_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    model = nn0.SeqNet("plain", len(next(iter(cells.values()))["static"]) + nc.n_summary()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=nn0.LR)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), nn0.BATCH):
            names = list(order[i:i + nn0.BATCH])
            st, seq, tg, sc = (torch.tensor(a, device=device)
                               for a in nc.make_batch(cells, names, rng.choice(nc.N_OBS_LEVELS, size=len(names)),
                                                      scaler))
            loss = ((model(st, seq) - tg) ** 2 * sc).sum() / sc.sum()
            if lam > 0:
                tp = list(rng.choice(tgt_names, size=min(nn0.BATCH, len(tgt_names)), replace=False))
                fs = window_features(model, cells, names, n_window, scaler, device)
                ft = window_features(model, tgt_cells, tp, n_window, scaler, device)
                loss = loss + lam * mmd2(fs, ft, gen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), nn0.CLIP)
            opt.step()
        v = nn0.val_error(model, cells, val, scaler, device)
        if v < best - 1e-7:
            best, best_epoch, bad = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"seed {seed} lam {lam}: no finite validation error")
    model.load_state_dict(best_state)
    return model, best_epoch, best


def selftest_mmd():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(300, 4, generator=g)
    b = torch.randn(300, 4, generator=g)
    c = torch.randn(300, 4, generator=g) + 2.0
    same, diff = float(mmd2(a, b, g)), float(mmd2(a, c, g))
    assert 0 <= same < 0.05 < diff, (same, diff)
    m = nn0.SeqNet("plain", 6).eval()          # eval: no dropout, so both computations must agree exactly
    st, seq = torch.randn(2, 6), torch.randn(2, 5, 3)
    f, y = features_and_output(m, st, seq)
    assert f.shape == (2, 5, nn0.HIDDEN) and torch.allclose(y, m(st, seq))   # identical to the network
    print(f"SELF-TEST tlb_common PASSED (MMD same {same:.4f} < different {diff:.4f}; features = network)")
