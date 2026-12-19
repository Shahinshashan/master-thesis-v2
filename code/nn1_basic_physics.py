"""
nn1_basic_physics.py  -  Thesis V2, step 4: the basic network WITH and WITHOUT physics (L0 / L1 / L2)

WHY (engineering meaning)
    This is the first time the physics enters the neural network.  The basic network (plain 2-layer
    LSTM, 32 units; NN-0) predicts the capacity curve of a HUST cell from its use case.  Three arms
    (pre-registered ablations, page 08 sec. 8) differ ONLY in the network's clock (position input):
        nophys     : clock = cycle / 1000
        phys_P1on  : clock = physics age u = s * Ah_phys(N) / Ah_EOL_ref       (s from P1-P4, w1 'W')
        phys_P1off : same, s from the 30 degC model                              (w1 'W_P1off')
    s = clock factor = sigma_cell / 0.9565 (all four physics steps P1-P4).  Ah_phys(N) is the
    physics-predicted, self-consistent throughput (w1), for Severson AND HUST cells alike.
    For Severson cells: s = s_W (P1 on) or 1.0 (P1 off: reference and cell both at 30 degC).
    Network inputs (deviation 1, 19 Dec 2026, 07:48 CET): charge C1 / Q1 / C2 + clock + observed
    capacity + observed flag.  The discharge enters ONLY through the clock.

LEVELS (design approved 19 Dec 2026, 07:40 / 07:48 CET; Notion page 11, NN-1)
    L0  : trained on the 62 Severson training cells (early stopping on the 16 validation cells);
          HUST test cells predicted from the protocol only
    L1  : the same trained network; + the test cell's own first N = 25 / 50 / 100 cycles
    L2  : pooled training: Severson 62 + k HUST Train cells (k = 1 / 2 / 5 / 10, 10 random draws
          each); early stopping on the 16 Severson validation cells (the other HUST cells are NOT used,
          so a run at level k uses exactly k target cells)
    target only (baseline): network trained on the k HUST cells alone, nophys clock, fixed 340
          LEARNING STEPS (approved 19 Dec 2026, 08:24 CET): no validation cells exist at that level, so
          the length is fixed in advance = NN-0 median best epoch (85) x 4 batches per epoch.  Steps,
          not epochs, because k <= 10 cells give only 1 batch (= 1 step) per epoch.
    seeds 20261218-20261222; draws fixed with seed 20261219 and saved.

CONFIDENTIALITY (user rule, 18 Dec 2026)
    The 22 test cells are only PREDICTED here.  Their sealed curves are never opened; predictions are
    frozen (model weights + predicted end of life, with SHA-256 fingerprints) and scored once, in the
    final evaluation.  Nothing about the life of any HUST cell is printed: the report shows Severson
    validation errors, run counts, and statistics of the PREDICTIONS only.

DATA   outputs/n0_inputs/*, outputs/sp1_split/source_split.csv, outputs/w1_l0/w1_eol.csv,
       outputs/r3_level/r3_qref.csv + r3_anchor.json, outputs/h1_hust/hust_train_full.csv,
       outputs/h1_hust/hust_test_open.csv
RUN    python code/nn1_basic_physics.py --selftest          (mini end-to-end run on synthetic data)
       python code/nn1_basic_physics.py --part l0l1          (15 runs)
       python code/nn1_basic_physics.py --part l2            (600 runs; resumes where it stopped)
       python code/nn1_basic_physics.py --part target        (200 runs; resumes)
       python code/nn1_basic_physics.py --part summary       (report + figures from saved runs)
OUT    outputs/nn1_basic/runs.csv, eol_pred.csv, draws.json, models/*.pt, manifest.json,
       nn1_report.txt, nn1_l0_predictions.png
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_common as nc  # noqa: E402
import nn0_mlp_test as nn0  # noqa: E402  (SeqNet, set_seed, train_one: identical network and recipe)
import tw1_collapse_test as tw1  # noqa: E402
import w1_l0_timewarp as w1  # noqa: E402
import torch  # noqa: E402  (nn0 already stopped with a message if PyTorch is missing)

ROOT = nc.ROOT
OUT = ROOT / "outputs" / "nn1_basic"
W1_EOL = ROOT / "outputs" / "w1_l0" / "w1_eol.csv"
QREF = ROOT / "outputs" / "r3_level" / "r3_qref.csv"
ANCHOR = ROOT / "outputs" / "r3_level" / "r3_anchor.json"
H_TRAIN = ROOT / "outputs" / "h1_hust" / "hust_train_full.csv"
H_OPEN = ROOT / "outputs" / "h1_hust" / "hust_test_open.csv"
ARMS = {"nophys": None, "phys_P1on": "W", "phys_P1off": "W_P1off"}
SEEDS = nn0.SEEDS
K_LEVELS, N_DRAWS, DRAW_SEED = (1, 2, 5, 10), 10, 20261219
TARGET_ONLY_STEPS = 340   # NN-0 median best epoch 85 x 4 batches (62 cells / 16)
HORIZON = 10000      # prediction length in cycles; R1 (physics only) predicted up to ~7,060 cycles
L1_LEVELS = (25, 50, 100)
report = []


def log(s=""):
    print(s, flush=True)
    report.append(str(s))


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- data

def load_physics():
    q = pd.read_csv(QREF)
    qref = w1.make_qref(q.u, q.Q_over_Qnom)
    anc = json.loads(Path(ANCHOR).read_text())
    return qref, float(anc["Ah_EOL_ref"])


def hust_s(arm):
    """Clock factor per HUST channel for a physics arm (from the frozen w1 table)."""
    e = pd.read_csv(W1_EOL)
    d = e[e.variant == ARMS[arm]]
    if len(d) != 77:
        raise ValueError(f"w1_eol.csv: expected 77 rows for variant {ARMS[arm]}, found {len(d)}")
    return dict(zip(d.channel.astype(str), d.s))


def attach_clock(cells, arm, s_of, qref, ah_ref):
    """Add the arm's clock ('pos') to every cell; nophys keeps cycle / 1000 (no 'pos')."""
    out = {}
    names = list(cells)
    if ARMS[arm] is None:
        return {c: {k: v for k, v in cells[c].items() if k != "pos"} for c in names}
    s = np.array([s_of(c) for c in names])
    n_max = int(max(cells[c]["cycle"].max() for c in names))
    u = nc.physics_age(s, n_max, qref, ah_ref)
    for i, c in enumerate(names):
        d = dict(cells[c])
        d["pos"] = u[i, cells[c]["cycle"].astype(int) - 1]
        out[c] = d
    return out


def load_hust_train():
    """HUST Train cells for L2: raw capacity -> smoothed Q/Q_nom up to end of life (TW1 rule)."""
    h = pd.read_csv(H_TRAIN)
    cells = {}
    for ch, g in h.groupby("channel"):
        g = g.sort_values("cycle")
        res = tw1.prepare(g.cycle.to_numpy(float), g.q_ah.to_numpy(float))
        if res is None:
            raise ValueError(f"HUST {ch}: end of life not found (G1 said it should be)")
        keep = g.cycle.to_numpy(float) <= res["n_eol"]
        y = nc.running_median(g.q_ah.to_numpy(float)[keep], 5) / nc.Q_NOM
        cells[str(ch)] = dict(static=np.array([5.0, 80.0, 5.0]), cycle=g.cycle.to_numpy(float)[keep], y=y,
                              role="hust_train", batch="HUST")
    if len(cells) != 55:
        raise ValueError(f"expected 55 HUST Train cells, found {len(cells)}")
    return cells


def load_hust_open():
    """First 100 cycles of the 22 test cells (L1 input only)."""
    h = pd.read_csv(H_OPEN)
    if h.cycle.max() > 100:
        raise ValueError("open test file contains cycles beyond 100 - stop")
    out = {}
    for ch, g in h.groupby("channel"):
        g = g.sort_values("cycle")
        if not np.array_equal(g.cycle.to_numpy(), np.arange(1, 101)):
            raise ValueError(f"test cell {ch}: open part is not cycles 1..100")
        out[str(ch)] = nc.running_median(g.q_ah.to_numpy(float), 5) / nc.Q_NOM   # smoothed inside 1..100 only
    if len(out) != 22:
        raise ValueError(f"expected 22 open test cells, found {len(out)}")
    return out


def draws(train_channels):
    rng = np.random.default_rng(DRAW_SEED)
    pool = sorted(train_channels)
    return {str(k): [sorted(rng.choice(pool, size=k, replace=False).tolist()) for _ in range(N_DRAWS)]
            for k in K_LEVELS}


# ----------------------------------------------------------------------------- prediction

def predict_test(model, scaler, arm, test_ids, s_of, qref, ah_ref, open_y, n_obs, device, horizon=None):
    """Predicted Q/Q_nom for the test cells, cycles 1..horizon. No sealed data involved."""
    horizon = HORIZON if horizon is None else horizon     # read at call time (the self-test shortens it)
    B = len(test_ids)
    cyc = np.arange(1, horizon + 1, dtype=float)
    static = scaler.transform(np.tile([5.0, 80.0, 5.0], (B, 1))).astype(np.float32)
    seq = np.zeros((B, horizon, 3), np.float32)
    if ARMS[arm] is None:
        seq[:, :, 0] = cyc / nc.POS_SCALE
    else:
        seq[:, :, 0] = nc.physics_age([s_of(c) for c in test_ids], horizon, qref, ah_ref)
    for i, c in enumerate(test_ids):
        if n_obs:
            seq[i, :n_obs, 1] = open_y[c][:n_obs]
            seq[i, :n_obs, 2] = 1.0
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(static, device=device), torch.tensor(seq, device=device)).cpu().numpy()
    return cyc, pred


def train_fixed(cells, train, scaler, seed, device, steps=TARGET_ONLY_STEPS):
    """Target-only baseline: same network and recipe, a fixed number of LEARNING STEPS (one step =
    one batch update), because no validation cells exist at this level."""
    nn0.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn0.SeqNet("plain", 3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=nn0.LR)
    done = 0
    while done < steps:
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), nn0.BATCH):
            if done >= steps:
                break
            done += 1
            names = list(order[i:i + nn0.BATCH])
            st, seq, tg, sc = nc.make_batch(cells, names, rng.choice(nc.N_OBS_LEVELS, size=len(names)), scaler)
            st, seq, tg, sc = (torch.tensor(a, device=device) for a in (st, seq, tg, sc))
            loss = ((model(st, seq) - tg) ** 2 * sc).sum() / sc.sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), nn0.CLIP)
            opt.step()
    return model


# ----------------------------------------------------------------------------- bookkeeping

class Store:
    """Saves each finished run at once (weights + rows), so a long part can be resumed."""

    def __init__(self, out):
        self.out = out
        (out / "models").mkdir(parents=True, exist_ok=True)
        self.runs_f, self.eol_f = out / "runs.csv", out / "eol_pred.csv"
        self.done = set(pd.read_csv(self.runs_f).run_id) if self.runs_f.exists() else set()

    def save(self, run_id, model, scaler, run_row, eol_rows):
        p = self.out / "models" / f"{run_id}.pt"
        torch.save(dict(state=model.state_dict(), scaler_mean=scaler.mean, scaler_std=scaler.std), p)
        run_row = dict(run_id=run_id, sha256=sha256(p), **run_row)
        pd.DataFrame([run_row]).to_csv(self.runs_f, mode="a", header=not self.runs_f.exists(), index=False)
        pd.DataFrame(eol_rows).to_csv(self.eol_f, mode="a", header=not self.eol_f.exists(), index=False)
        self.done.add(run_id)


def eol_rows(run_id, arm, level, k, draw, seed, test_ids, cyc, pred, n_obs):
    return [dict(run_id=run_id, arm=arm, level=level, k=k, draw=draw, seed=seed, n_obs=n_obs, channel=c,
                 eol_pred=nc.predicted_eol(cyc, pred[i])) for i, c in enumerate(test_ids)]


# ----------------------------------------------------------------------------- parts

def setup(device, synthetic=None):
    if synthetic is None:
        sev = nc.load_source(static_cols=nc.STATIC_CHARGE)
        st = pd.read_csv(nc.STATIC)
        s_sev = st[st.domain == "Severson"].set_index("cell").s_W.to_dict()
        ht = load_hust_train()
        open_y = load_hust_open()
        test_ids = sorted(open_y)
        qref, ah_ref = load_physics()
        s_hust = {a: hust_s(a) for a in ARMS if ARMS[a]}
    else:
        sev, s_sev, ht, open_y, test_ids, qref, ah_ref, s_hust = synthetic
    for c in test_ids:
        if c in ht:
            raise ValueError(f"test cell {c} also in the Train pool - split broken")

    def s_of_factory(arm):
        def s_of(c):
            if c in s_sev:
                return s_sev[c] if arm == "phys_P1on" else 1.0
            return s_hust[arm][c]
        return s_of
    return sev, ht, open_y, test_ids, qref, ah_ref, s_of_factory


def part_l0l1(ctx, device, store, seeds=SEEDS, max_epochs=nn0.MAX_EPOCHS):
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = ctx
    train = sorted(c for c, d in sev.items() if d["role"] == "train")
    val = sorted(c for c, d in sev.items() if d["role"] == "validation")
    scaler = nc.Scaler().fit(np.stack([sev[c]["static"] for c in train]))
    for arm in ARMS:
        s_of = s_of_f(arm)
        cells = attach_clock(sev, arm, s_of, qref, ah_ref)
        for seed in seeds:
            run_id = f"L0_{arm}_s{seed}"
            if run_id in store.done:
                continue
            t0 = time.time()
            model, ep, v = nn0.train_one("plain", nn0.HIDDEN, seed, cells, train, val, scaler, device, max_epochs)
            rows = []
            for n in (0,) + L1_LEVELS:
                cyc, pred = predict_test(model, scaler, arm, test_ids, s_of, qref, ah_ref, open_y, n, device)
                rows += eol_rows(run_id, arm, "L0" if n == 0 else "L1", 0, -1, seed, test_ids, cyc, pred, n)
            store.save(run_id, model, scaler, dict(arm=arm, level="L0/L1", k=0, draw=-1, seed=seed,
                                                   best_epoch=ep, sev_val_error=v), rows)
            log(f"  {run_id:28s} best epoch {ep:3d}  Severson val error {v:.4f}  ({time.time() - t0:.0f} s)")


def part_l2(ctx, device, store, seeds=SEEDS, ks=K_LEVELS, n_draws=N_DRAWS, max_epochs=nn0.MAX_EPOCHS):
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = ctx
    dr = draws(ht)
    (store.out / "draws.json").write_text(json.dumps(dr, indent=2))
    train0 = sorted(c for c, d in sev.items() if d["role"] == "train")
    val = sorted(c for c, d in sev.items() if d["role"] == "validation")
    for arm in ARMS:
        s_of = s_of_f(arm)
        cells = attach_clock({**sev, **ht}, arm, s_of, qref, ah_ref)
        for k in ks:
            for d, pick in enumerate(dr[str(k)][:n_draws]):
                train = train0 + pick
                scaler = nc.Scaler().fit(np.stack([cells[c]["static"] for c in train]))
                for seed in seeds:
                    run_id = f"L2_{arm}_k{k}_d{d}_s{seed}"
                    if run_id in store.done:
                        continue
                    t0 = time.time()
                    model, ep, v = nn0.train_one("plain", nn0.HIDDEN, seed, cells, train, val, scaler, device,
                                                 max_epochs)
                    cyc, pred = predict_test(model, scaler, arm, test_ids, s_of, qref, ah_ref, open_y, 0, device)
                    store.save(run_id, model, scaler, dict(arm=arm, level="L2", k=k, draw=d, seed=seed,
                                                           best_epoch=ep, sev_val_error=v),
                               eol_rows(run_id, arm, "L2", k, d, seed, test_ids, cyc, pred, 0))
                    log(f"  {run_id:28s} best epoch {ep:3d}  Severson val error {v:.4f}  ({time.time() - t0:.0f} s)")


def part_target(ctx, device, store, seeds=SEEDS, ks=K_LEVELS, n_draws=N_DRAWS, steps=TARGET_ONLY_STEPS):
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = ctx
    dr = draws(ht)
    cells = attach_clock(ht, "nophys", None, qref, ah_ref)
    for k in ks:
        for d, pick in enumerate(dr[str(k)][:n_draws]):
            scaler = nc.Scaler().fit(np.stack([cells[c]["static"] for c in pick]))
            for seed in seeds:
                run_id = f"T_nophys_k{k}_d{d}_s{seed}"
                if run_id in store.done:
                    continue
                t0 = time.time()
                model = train_fixed(cells, pick, scaler, seed, device, steps)
                cyc, pred = predict_test(model, scaler, "nophys", test_ids, None, qref, ah_ref, open_y, 0, device)
                store.save(run_id, model, scaler, dict(arm="target_only", level="L2", k=k, draw=d, seed=seed,
                                                       best_epoch=steps, sev_val_error=np.nan),
                           eol_rows(run_id, "target_only", "L2", k, d, seed, test_ids, cyc, pred, 0))
                log(f"  {run_id:28s} fixed {steps} learning steps  ({time.time() - t0:.0f} s)")


def summary(out, ctx=None, device=None):
    runs, eol = pd.read_csv(out / "runs.csv"), pd.read_csv(out / "eol_pred.csv")
    log("nn1 summary (predictions only; the test cells are scored in the final evaluation)")
    log(f"runs saved: {len(runs)}  ({runs.groupby(['arm', 'level']).size().to_dict()})")
    sv = runs[runs.level == "L0/L1"].groupby("arm").sev_val_error.median()
    log("Severson validation error (L0 training, median over seeds; source data): "
        + ", ".join(f"{a} {v:.4f}" for a, v in sv.items()))
    log("predicted end of life of the 22 test cells, median over seeds (PREDICTIONS, not results):")
    for (arm, lev, n), g in eol[eol.level.isin(["L0", "L1"])].groupby(["arm", "level", "n_obs"]):
        m = g.groupby("channel").eol_pred.median()
        log(f"  {arm:10s} {lev} N={n:3d}: min {m.min():7.0f}  median {m.median():7.0f}  max {m.max():7.0f}  "
            f"spread over cells x{m.max() / m.min():.2f}  censored {int(m.isna().sum())}")
    l0 = eol[(eol.level == "L0") & (eol.arm == "nophys")]
    spread = l0.groupby("seed").eol_pred.agg(lambda x: x.max() - x.min()).max()
    log(f"check: no-physics arm at L0 predicts one curve for all test cells (identical inputs): "
        f"max spread {spread:.3f} cycles -> {'OK' if spread < 1e-6 else 'CHECK'}")
    man = {r.run_id: r.sha256 for r in runs.itertuples()}
    (out / "manifest.json").write_text(json.dumps(dict(
        runs=len(runs), eol_pred_sha256=sha256(out / "eol_pred.csv"), model_sha256=man), indent=2))
    (out / "nn1_report.txt").write_text("\n".join(report), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(7, 4))
        for arm, mk in (("nophys", "o"), ("phys_P1on", "s"), ("phys_P1off", "^")):
            g = eol[(eol.level == "L0") & (eol.arm == arm)].groupby("channel").eol_pred.median()
            ax.plot(range(len(g)), g.to_numpy(), mk, ms=4, label=arm)
        ax.set_xlabel("test cell (index)"); ax.set_ylabel("predicted end of life (cycles)")
        ax.set_title("L0 predictions of the basic network (median over 5 seeds)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "nn1_l0_predictions.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figure not written: {e}")


# ----------------------------------------------------------------------------- self-test

def synthetic_ctx():
    """Small fake world: 'Severson' cells whose life depends on C1, 'HUST' cells whose life depends on s."""
    rng = np.random.default_rng(0)
    sev, s_sev = {}, {}
    for i in range(20):
        c1 = rng.uniform(3, 7); life = int(300 + 60 * (7 - c1))
        cyc = np.arange(2, life + 2, dtype=float)
        sev[f"S{i:02d}"] = dict(static=np.array([c1, 50.0, 4.0]), cycle=cyc, y=1 - 0.2 * (cyc / life) ** 2,
                                role="train" if i < 15 else "validation", batch="x")
        s_sev[f"S{i:02d}"] = 1.0 + rng.normal(0, 0.005)
    ht, s_h = {}, {}
    for i in range(12):
        s = rng.uniform(0.85, 1.1); life = int(400 / s)
        cyc = np.arange(1, life + 1, dtype=float)
        ht[f"T{i}"] = dict(static=np.array([5.0, 80.0, 5.0]), cycle=cyc, y=1 - 0.2 * (cyc / life) ** 2,
                           role="hust_train", batch="HUST")
        s_h[f"T{i}"] = s
    open_y, test_ids = {}, []
    for i in range(4):
        c = f"X{i}"; s = rng.uniform(0.85, 1.1); s_h[c] = s; test_ids.append(c)
        cyc = np.arange(1, 101.0); open_y[c] = 1 - 0.2 * (cyc / (400 / s)) ** 2
    uq = np.linspace(0, 1, 101)
    qref = w1.make_qref(uq, 1 - 0.2 * uq ** 2)
    s_hust = {"phys_P1on": s_h, "phys_P1off": {c: 1.0 for c in s_h}}
    return sev, s_sev, ht, open_y, sorted(test_ids), qref, 400.0, s_hust


def selftest(device):
    import tempfile
    nc.selftest()
    ctx = setup(device, synthetic=synthetic_ctx())
    out = Path(tempfile.mkdtemp())
    store = Store(out)
    part_l0l1(ctx, device, store, seeds=[1], max_epochs=3)
    part_l2(ctx, device, store, seeds=[1], ks=(1, 2), n_draws=1, max_epochs=3)
    part_target(ctx, device, store, seeds=[1], ks=(1,), n_draws=1, steps=3)
    n_before = len(pd.read_csv(out / "runs.csv"))
    part_l0l1(ctx, device, Store(out), seeds=[1], max_epochs=3)                  # resume: nothing new
    assert len(pd.read_csv(out / "runs.csv")) == n_before == 3 + 3 * 2 + 1, n_before
    eol = pd.read_csv(out / "eol_pred.csv")
    assert set(eol.level) == {"L0", "L1", "L2"} and eol.channel.nunique() == 4
    summary(out)
    l0 = eol[(eol.level == "L0") & (eol.arm == "nophys")]
    assert l0.eol_pred.nunique(dropna=False) <= 1                                 # identical inputs
    ck = torch.load(out / "models" / "L0_nophys_s1.pt", weights_only=False)
    assert "state" in ck and len(ck["scaler_mean"]) == 3
    print(f"SELF-TEST PASSED (mini end-to-end: L0/L1, L2 pooled, target only, resume, summary; files in {out})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["l0l1", "l2", "target", "summary"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.selftest:
        global HORIZON
        HORIZON = 1500                                    # short horizon for the mini run
        selftest(device); return
    if not args.part:
        sys.exit("choose --part l0l1 | l2 | target | summary (or --selftest)")
    if args.part == "summary":
        summary(OUT); print(f"\nsaved: {OUT}"); return
    for f in (nc.STATIC, nc.SEQ, nc.SPLIT, W1_EOL, QREF, ANCHOR, H_TRAIN, H_OPEN):
        if not f.exists():
            sys.exit(f"ERROR: missing input {f}")
    log(f"nn1 part {args.part} | torch {torch.__version__} | device {device} | arms {list(ARMS)} | seeds {SEEDS}")
    ctx = setup(device)
    store = Store(OUT)
    t0 = time.time()
    {"l0l1": part_l0l1, "l2": part_l2, "target": part_target}[args.part](ctx, device, store)
    log(f"part {args.part} finished in {(time.time() - t0) / 60:.1f} min; runs saved so far: {len(store.done)}")
    with open(OUT / f"nn1_log_{args.part}.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
