"""
nn0_mlp_test.py  -  Thesis V2, step 3: is the dense input layer ("MLP") needed? (pre-registered test)

WHY (engineering meaning)
    The basic network must turn a cell's USE CASE (how it is charged and discharged) into its whole
    capacity curve.  Two ways to give the use case to the LSTM are compared on Severson data only:
      plain : the static values are repeated as inputs at every cycle step
      mlp   : one dense layer turns the static values into the LSTM's starting state (once)
    Rule (page 10 sec. 8.3; level decided 18 Dec 2026, 20:37 CET): the dense layer is kept only if,
    at L0 (no observed cycles), its median per-cell RMSE of Q/Q_nom on the 16 validation cells is
    >= 5 % lower, the exact one-sided Wilcoxon test gives p < 0.05, in >= 4 of 5 seeds.
    L1 (N = 100 observed cycles) is reported alongside, not used for the decision.
    Robustness (approved 20:59 CET, reported only): the winning arm is re-run with 16 and 64 units.

DESIGN (approved 18 Dec 2026, 20:59 CET; Notion page 11, NN-0)
    inputs per step : cycle/1000, observed Q/Q_nom (0 if not observed), flag observed (1/0)
    static inputs   : charge C1, Q1, C2 and the four discharge stage C-rates (use case only, no
                      physics; in Severson the discharge columns are constant -> scaled to 0)
    one model for L0 and L1: in training every cell is shown with N in {0, 25, 50, 100} observed
                      cycles (drawn at random each time); the loss counts only the cycles after the
                      observed window (the cycles that must be predicted)
    network         : 2 LSTM layers x 32 units, dropout 0.2 between the layers, one output neuron
    training        : Adam lr 1e-3, batches of 16 cells, gradient clipping at 1.0, max 300 epochs,
                      early stopping (patience 20) on the mean validation error over N = 0/25/50/100
    scaling         : z-score fitted on the 62 training cells only (nn_common.Scaler)
    seeds           : 20261218 ... 20261222

DATA   outputs/n0_inputs/static_inputs.csv, severson_sequences.csv; outputs/sp1_split/source_split.csv
RUN    python code/nn0_mlp_test.py --selftest      (small synthetic check, about 1 minute)
       python code/nn0_mlp_test.py                 (full test; add --cpu to force the processor)
OUT    outputs/nn0_mlp_test/nn0_report.txt, nn0_cells.csv, nn0_settings.json,
       nn0_errors.png, nn0_examples.png
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_common as nc  # noqa: E402

try:
    import torch
    import torch.nn as nn
except ImportError:                                   # explained message instead of a crash
    sys.exit("ERROR: PyTorch is not installed in this environment (pip install torch)")

OUT = nc.ROOT / "outputs" / "nn0_mlp_test"
SEEDS = [20261218, 20261219, 20261220, 20261221, 20261222]
HIDDEN, LAYERS, DROPOUT = 32, 2, 0.2
LR, BATCH, MAX_EPOCHS, PATIENCE, CLIP = 1e-3, 16, 300, 20, 1.0
ROBUST_HIDDEN = (16, 64)
report = []


def log(s=""):
    print(s, flush=True)
    report.append(str(s))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SeqNet(nn.Module):
    """2-layer LSTM with one output neuron per cycle.  arm = 'plain' or 'mlp'."""

    def __init__(self, arm, n_static, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT):
        super().__init__()
        if arm not in ("plain", "mlp"):
            raise ValueError(arm)
        self.arm, self.hidden, self.layers = arm, hidden, layers
        n_in = 3 + (n_static if arm == "plain" else 0)
        # dropout acts BETWEEN the stacked layers, not inside the recurrence (Gal & Ghahramani 2016)
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        if arm == "mlp":
            # dense input layer: static values -> starting hidden state AND cell state of every layer
            self.init = nn.Sequential(nn.Linear(n_static, 2 * layers * hidden), nn.Tanh())
        self.head = nn.Linear(hidden, 1)
        nn.init.constant_(self.head.bias, 0.95)        # start near a typical Q/Q_nom

    def forward(self, static, seq):
        B, T, _ = seq.shape
        if self.arm == "plain":
            x = torch.cat([static.unsqueeze(1).expand(B, T, static.shape[1]), seq], dim=2)
            out, _ = self.lstm(x)
        else:
            s = self.init(static).view(B, 2, self.layers, self.hidden)
            h0 = s[:, 0].permute(1, 0, 2).contiguous()
            c0 = s[:, 1].permute(1, 0, 2).contiguous()
            out, _ = self.lstm(seq, (h0, c0))
        return self.head(out).squeeze(-1)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict(model, cells, names, n_obs, scaler, device):
    st, seq, tg, sc = nc.make_batch(cells, names, n_obs, scaler)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(st, device=device), torch.tensor(seq, device=device)).cpu().numpy()
    return pred, tg, sc


def val_error(model, cells, val, scaler, device):
    """Early-stopping metric: mean over N = 0/25/50/100 of the median per-cell RMSE."""
    return float(np.mean([np.median(nc.rmse_per_cell(*predict(model, cells, val, [n] * len(val),
                                                                   scaler, device)))
                          for n in nc.N_OBS_LEVELS]))


def train_one(arm, hidden, seed, cells, train, val, scaler, device, max_epochs=MAX_EPOCHS):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n_static = len(next(iter(cells.values()))["static"])
    model = SeqNet(arm, n_static, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), BATCH):
            names = list(order[i:i + BATCH])
            n_obs = rng.choice(nc.N_OBS_LEVELS, size=len(names))
            st, seq, tg, sc = nc.make_batch(cells, names, n_obs, scaler)
            st, seq, tg, sc = (torch.tensor(a, device=device) for a in (st, seq, tg, sc))
            pred = model(st, seq)
            loss = ((pred - tg) ** 2 * sc).sum() / sc.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
        v = val_error(model, cells, val, scaler, device)
        if v < best - 1e-7:
            best, best_epoch, bad = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is None:                               # validation error was never finite
        raise RuntimeError(f"{arm} {hidden} units seed {seed}: training produced no finite validation error")
    model.load_state_dict(best_state)
    return model, best_epoch, best


def evaluate(model, cells, val, scaler, device):
    rows = []
    for n in nc.N_OBS_LEVELS:
        pred, tg, sc = predict(model, cells, val, [n] * len(val), scaler, device)
        for c, e in zip(val, nc.rmse_per_cell(pred, tg, sc)):
            rows.append(dict(cell=c, n_obs=n, rmse=float(e)))
    return rows


def run_all(cells, device, seeds=SEEDS, max_epochs=MAX_EPOCHS, robust=True):
    train = sorted(c for c, d in cells.items() if d["role"] == "train")
    val = sorted(c for c, d in cells.items() if d["role"] == "validation")
    scaler = nc.Scaler().fit(np.stack([cells[c]["static"] for c in train]))     # training cells only
    rows, models = [], {}
    configs = [(a, HIDDEN) for a in ("plain", "mlp")]
    for arm, h in configs:
        for seed in seeds:
            t0 = time.time()
            m, ep, v = train_one(arm, h, seed, cells, train, val, scaler, device, max_epochs)
            models[(arm, h, seed)] = m
            rows += [dict(arm=arm, hidden=h, seed=seed, best_epoch=ep, params=n_params(m), **r)
                     for r in evaluate(m, cells, val, scaler, device)]
            log(f"  {arm:5s} {h:3d} units  seed {seed}  best epoch {ep:3d}  val error {v:.4f}  "
                f"({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    decision = decide(df, seeds)
    if robust:
        win = decision["winner"]
        log(f"robustness: winner '{win}' re-run with {ROBUST_HIDDEN} units (reported only)")
        for h in ROBUST_HIDDEN:
            for seed in seeds:
                m, ep, v = train_one(win, h, seed, cells, train, val, scaler, device, max_epochs)
                rows += [dict(arm=win, hidden=h, seed=seed, best_epoch=ep, params=n_params(m), **r)
                         for r in evaluate(m, cells, val, scaler, device)]
                log(f"  {win:5s} {h:3d} units  seed {seed}  best epoch {ep:3d}  val error {v:.4f}")
        df = pd.DataFrame(rows)
    return df, decision, models, scaler, val, train


def decide(df, seeds):
    """Apply the pre-registered rule at L0 (decision) and report L1 = 100 the same way."""
    out = {}
    for n in (0, 100):
        per_seed = []
        for seed in seeds:
            a = df[(df.arm == "plain") & (df.hidden == HIDDEN) & (df.seed == seed) & (df.n_obs == n)]
            b = df[(df.arm == "mlp") & (df.hidden == HIDDEN) & (df.seed == seed) & (df.n_obs == n)]
            a, b = a.set_index("cell").rmse, b.set_index("cell").rmse.reindex(a.set_index("cell").index)
            gain, p, ok = nc.seed_rule(a.to_numpy(), b.to_numpy())
            per_seed.append(dict(seed=seed, plain=float(a.median()), mlp=float(b.median()), gain=gain, p=p, ok=ok))
        out[n] = per_seed
    n_pass = sum(r["ok"] for r in out[0])
    out["n_pass_L0"] = n_pass
    out["winner"] = "mlp" if n_pass >= nc.MIN_SEEDS else "plain"
    return out


def write_report(df, decision, settings):
    log("")
    for n, title in ((0, "L0 (no observed cycles) - DECIDES"), (100, "L1, N = 100 observed cycles - reported only")):
        log(f"{title}: median per-cell RMSE of Q/Q_nom on the 16 validation cells")
        log("   seed       plain      mlp     gain   Wilcoxon p   rule met")
        for r in decision[n]:
            log(f"   {r['seed']}  {r['plain']:.4f}  {r['mlp']:.4f}  {r['gain'] * 100:+6.1f} %  {r['p']:9.4f}   "
                f"{'yes' if r['ok'] else 'no'}")
        log("")
    log(f"DECISION (rule fixed before the run): the dense input layer is "
        f"{'KEPT' if decision['winner'] == 'mlp' else 'NOT kept'} - rule met in {decision['n_pass_L0']} of "
        f"{len(decision[0])} seeds at L0 (needed: {nc.MIN_SEEDS}); basic network = {decision['winner']} LSTM")
    log("")
    log("all levels (median over cells and seeds, RMSE of Q/Q_nom):")
    tab = df.groupby(["arm", "hidden", "n_obs"]).rmse.median().unstack("n_obs")
    log(tab.to_string(float_format=lambda x: f"{x:.4f}"))
    log("")
    log("trainable parameters: " + ", ".join(f"{a} {h} units = {int(p)}" for (a, h), p in
                                             df.groupby(["arm", "hidden"]).params.first().items()))
    log("best epochs: " + ", ".join(f"{a} {h}: {int(g.best_epoch.min())}-{int(g.best_epoch.max())}"
                                     for (a, h), g in df.groupby(["arm", "hidden"])))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nn0_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "nn0_settings.json").write_text(json.dumps(settings, indent=2))
    df.to_csv(OUT / "nn0_cells.csv", index=False)


def figures(df, decision, models, cells, val, scaler, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, n in enumerate((0, 100)):
        groups = [(a, h) for a, h in df[["arm", "hidden"]].drop_duplicates().itertuples(index=False)]
        data = [df[(df.arm == a) & (df.hidden == h) & (df.n_obs == n)].rmse for a, h in groups]
        ax[k].boxplot(data)
        ax[k].set_xticks(range(1, len(groups) + 1))
        ax[k].set_xticklabels([f"{a}\n{h} units" for a, h in groups], fontsize=8)
        ax[k].set_ylabel("RMSE of Q/Q_nom per validation cell (all seeds)")
        ax[k].set_title("L0: no observed cycles (decides)" if n == 0 else "L1: first 100 cycles observed")
    fig.tight_layout(); fig.savefig(OUT / "nn0_errors.png", dpi=150); plt.close(fig)
    seed = SEEDS[0]
    show = val[:4]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for r, n in enumerate((0, 100)):
        for j, c in enumerate(show):
            a = ax[r, j]
            a.plot(cells[c]["cycle"], cells[c]["y"], "k", lw=1.5, label="measured (smoothed)")
            for arm, col in (("plain", "C0"), ("mlp", "C1")):
                pred, tg, sc = predict(models[(arm, HIDDEN, seed)], cells, [c], [n], scaler, device)
                L = len(cells[c]["y"])
                a.plot(cells[c]["cycle"], pred[0, :L], col, lw=1, label=arm)
            if n:
                a.axvline(cells[c]["cycle"][n - 1], color="grey", ls=":", lw=1)
            a.axhline(0.8, color="grey", ls="--", lw=.6)
            a.set_title(f"{c[-6:]} {'L0' if n == 0 else 'L1 N=100'}", fontsize=9)
            a.set_xlabel("cycle")
        ax[r, 0].set_ylabel("Q / Q_nom")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "nn0_examples.png", dpi=150); plt.close(fig)


def synthetic_cells(n_train=24, n_val=8, seed=0):
    """Curves whose life depends on the static value: a learnable toy problem."""
    rng = np.random.default_rng(seed)
    cells = {}
    for i in range(n_train + n_val):
        c1 = rng.uniform(3, 7)
        life = int(300 + 80 * (7 - c1) + rng.normal(0, 10))
        cyc = np.arange(2, life + 2, dtype=float)
        y = 1.0 - 0.2 * (cyc / life) ** 2
        cells[f"s{i:02d}"] = dict(static=np.array([c1, 50.0, 4.0, 4, 4, 4, 4]), cycle=cyc, y=y,
                                  role="train" if i < n_train else "validation", batch="x")
    return cells


def selftest(device):
    cells = synthetic_cells()
    m = SeqNet("plain", 7); m2 = SeqNet("mlp", 7)
    st, seq, tg, sc = nc.make_batch(cells, ["s00", "s01"], [0, 25],
                                    nc.Scaler().fit(np.stack([c["static"] for c in cells.values()])))
    assert m(torch.tensor(st), torch.tensor(seq)).shape == tg.shape
    assert m2(torch.tensor(st), torch.tensor(seq)).shape == tg.shape
    assert abs(n_params(m) - 14113) < 1, n_params(m)          # 2 x 32 units with 10 inputs
    df, dec, models, scaler, val, train = run_all(cells, device, seeds=[1, 2], max_epochs=40, robust=False)
    l0 = df[df.n_obs == 0].groupby("arm").rmse.median()
    set_seed(1)
    untrained = SeqNet("plain", 7).to(device)                   # same structure, no training
    u = float(np.median(nc.rmse_per_cell(*predict(untrained, cells, val, [0] * len(val), scaler, device))))
    assert l0.max() < u, (l0, u)                                 # training really lowered the error
    # scaler must have been fitted on training cells only
    tr_mean = np.stack([cells[c]["static"] for c in train]).mean(axis=0)
    assert np.allclose(scaler.mean, tr_mean)
    print(f"SELF-TEST PASSED (shapes, parameter count 14113, training lowers the L0 error: "
          f"{ {k: round(v, 4) for k, v in l0.to_dict().items()} } vs untrained {u:.4f}; "
          f"scaler fitted on training cells only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.selftest:
        nc.selftest(); selftest(device); return
    for f in (nc.STATIC, nc.SEQ, nc.SPLIT):
        if not f.exists():
            sys.exit(f"ERROR: missing {f} (run n0_build_inputs.py and sp1_source_split.py first)")
    cells = nc.load_source()
    n_tr = sum(d["role"] == "train" for d in cells.values())
    n_va = sum(d["role"] == "validation" for d in cells.values())
    if (n_tr, n_va) != (62, 16):
        sys.exit(f"ERROR: expected 62 training / 16 validation cells, found {n_tr} / {n_va}")
    log(f"nn0 - MLP test | torch {torch.__version__} | device {device} | train {n_tr} / validation {n_va} cells")
    log(f"network: {LAYERS} LSTM layers x {HIDDEN} units, dropout {DROPOUT}; Adam lr {LR}; batch {BATCH}; "
        f"max {MAX_EPOCHS} epochs, patience {PATIENCE}; clip {CLIP}; seeds {SEEDS}")
    log(f"static inputs (use case only): {nc.STATIC_NOPHYS}")
    t0 = time.time()
    df, decision, models, scaler, val, train = run_all(cells, device)
    const = [c for c, k in zip(nc.STATIC_NOPHYS, scaler.constant) if k]
    log(f"columns constant in the training cells (scaled to 0): {const}")
    settings = dict(seeds=SEEDS, hidden=HIDDEN, layers=LAYERS, dropout=DROPOUT, lr=LR, batch=BATCH,
                    max_epochs=MAX_EPOCHS, patience=PATIENCE, clip=CLIP, n_obs_levels=list(nc.N_OBS_LEVELS),
                    static=nc.STATIC_NOPHYS, scaler_mean=scaler.mean.tolist(), scaler_std=scaler.std.tolist(),
                    winner=decision["winner"], n_pass_L0=decision["n_pass_L0"], device=str(device),
                    torch=torch.__version__)
    write_report(df, decision, settings)
    try:
        figures(df, decision, models, cells, val, scaler, device)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    log(f"total time {(time.time() - t0) / 60:.1f} min")
    (OUT / "nn0_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
