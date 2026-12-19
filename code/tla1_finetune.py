"""
tla1_finetune.py  -  Thesis V2, TL-A main runs: fine-tune the Severson network on target data

WHAT (decisions 19 Dec 2026, 11:35 CET; lengths from tla0, 12:05 CET; page 11, TL-A)
    starting models : the 5 frozen NN-1 L0 models of each arm (nophys, phys_P1on); scaler of the start model
    fine-tuning     : ALL weights + clock multiplier m (prior log m ~ N(0, 0.13)), learning rate 1e-4
    lengths         : fixed from tla0_lengths.json (rehearsal on the HUST Train pool), per arm and level

    L0, physics arm : fine-tuned on PHYSICS-GENERATED curves of the 55 Train protocols
                        y(n) = Q_ref(u_n), u_n = physics age of that protocol (clock factor s from w1),
                        cycles while u <= 1 (the reference end of life) - protocol table only, no HUST capacity
                      mixed 50/50 with the 62 Severson training cells; early stopping on the 16 Severson
                      validation cells (checked every 20 steps, patience 20 checks, max 2000 steps)
    L0, no physics  : nothing to fine-tune on -> identical to NN-1 no-physics L0 (not re-run)
    L1              : per test cell and N = 25/50/100: fine-tuned on the cell's OWN first N cycles, then the
                      rest of its life is predicted with those N cycles observed
    L2              : fine-tuned on the k drawn Train cells (the SAME 10 draws per k as NN-1, draws.json)

    L1 WINDOW (fix, 19 Dec 2026, 12:15 CET): the observed window is smoothed INSIDE the first N cycles only.
    The open test file was smoothed over cycles 1-100 as a whole, so for N < 100 the last two smoothed values
    of the window contained up to 2 later cycles.  Here the raw capacities of cycles 1..N are smoothed again.

OUTPUT (predictions only; test cells are scored once, in the final evaluation)
    outputs/tla/runs.csv, eol_pred.csv, models/*.pt, manifest.json, tla1_report.txt
    Predicted lives are printed for L0 and L1 only.  L2 predictions are NOT printed (the models were
    fine-tuned on Train cells; their predicted lives would reflect Train lifetimes - confidentiality rule).

RUN    python code/tla1_finetune.py --selftest
       python code/tla1_finetune.py --part l0      (5 runs)
       python code/tla1_finetune.py --part l1      (2 arms x 5 seeds x 3 N x 22 cells = 660 short runs)
       python code/tla1_finetune.py --part l2      (2 arms x 5 seeds x 4 k x 10 draws = 400 runs)
       python code/tla1_finetune.py --part summary
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn1_basic_physics as n1  # noqa: E402  (window summary on; loaders, clock, Store, predict_test)
import nn0_mlp_test as nn0  # noqa: E402
import nn_common as nc  # noqa: E402
import tla_common as ta  # noqa: E402
import torch  # noqa: E402

OUT = nc.ROOT / "outputs" / "tla"
LENGTHS = OUT / "tla0_lengths.json"
ARMS = ("nophys", "phys_P1on")
L0_EVERY, L0_PATIENCE, L0_MAX = 20, 20, 2000
report = []


def log(s=""):
    print(s, flush=True)
    report.append(str(s))


# ----------------------------------------------------------------------------- data helpers

def load_open_raw():
    """Raw capacities (Ah) of cycles 1..100 of the 22 test cells (the open part; checked by n1)."""
    h = pd.read_csv(n1.H_OPEN)
    if h.cycle.max() > 100:
        raise ValueError("open test file contains cycles beyond 100 - stop")
    return {str(ch): g.sort_values("cycle").q_ah.to_numpy(float) for ch, g in h.groupby("channel")}


def window(raw, n):
    """Observed window of n cycles, smoothed INSIDE the window only (no later cycle can leak in)."""
    if len(raw) < n:
        raise ValueError(f"only {len(raw)} open cycles, {n} requested")
    return nc.running_median(raw[:n], 5) / nc.Q_NOM


def physics_curves(channels, s_of, qref, ah_ref):
    """Physics-generated curves Q_ref(u) for the given protocols, up to u = 1 (reference end of life)."""
    s = np.array([s_of(c) for c in channels])
    n_max = 20000
    u = nc.physics_age(s, n_max, qref, ah_ref)
    out = {}
    for i, c in enumerate(channels):
        n = int(np.searchsorted(u[i], 1.0, side="right"))
        if n < 10 or n >= n_max:
            raise ValueError(f"physics curve of {c}: end of life at {n} cycles - check the clock")
        out[f"PHYS_{c}"] = dict(static=np.array([5.0, 80.0, 5.0]), cycle=np.arange(1, n + 1, dtype=float),
                                y=qref(np.minimum(u[i, :n], 1.0)), pos=u[i, :n], role="phys", batch="PHYS")
    return out


def lengths():
    if not LENGTHS.exists():
        sys.exit(f"ERROR: {LENGTHS} missing - run tla0_length_rehearsal.py first")
    return json.loads(LENGTHS.read_text())


def start_path(model_dir, arm, seed):
    p = model_dir / f"L0_{arm}_s{seed}.pt"
    if not p.exists():
        sys.exit(f"ERROR: starting model {p} missing")
    return p


# ----------------------------------------------------------------------------- parts

def part_l0(ctx, device, store, model_dir, seeds):
    """Physics arm only: Severson + physics-generated Train-protocol curves, early stopping on Severson val."""
    sev, ht, open_raw, test_ids, qref, ah_ref, s_of_f = ctx
    arm = "phys_P1on"
    s_of = s_of_f(arm)
    sev_c = n1.attach_clock(sev, arm, s_of, qref, ah_ref)
    train = sorted(c for c, d in sev.items() if d["role"] == "train")
    val = sorted(c for c, d in sev.items() if d["role"] == "validation")
    phys = physics_curves(sorted(ht), s_of, qref, ah_ref)
    for seed in seeds:
        run_id = f"TA_L0_{arm}_s{seed}"
        if run_id in store.done:
            continue
        t0 = time.time()
        model, scaler = ta.load_start(start_path(model_dir, arm, seed), device)
        best, best_state, best_step, bad, step = np.inf, None, 0, 0, 0
        v0 = nn0.val_error(model, sev_c, val, scaler, device)
        best, best_state = v0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        opt = torch.optim.Adam(model.parameters(), lr=ta.LR_FT)     # one optimizer for the whole run
        while step < L0_MAX and bad < L0_PATIENCE:
            ta.finetune(model, phys, sorted(phys), scaler, device, L0_EVERY, seed + step, mode="l2",
                        mix=(sev_c, train, nn0.BATCH), opt=opt)
            step += L0_EVERY
            v = nn0.val_error(model, sev_c, val, scaler, device)
            if v < best - 1e-7:
                best, best_step, bad = v, step, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
        model.load_state_dict(best_state)
        cyc, pred = n1.predict_test(model, scaler, arm, test_ids, s_of, qref, ah_ref, {}, 0, device)
        store.save(run_id, model, scaler, dict(arm=arm, level="L0", k=0, draw=-1, seed=seed, best_epoch=best_step,
                                               sev_val_error=best),
                   n1.eol_rows(run_id, arm, "L0", 0, -1, seed, test_ids, cyc, pred, 0))
        log(f"  {run_id:30s} best step {best_step:4d}  Severson val error {v0:.4f} -> {best:.4f}  "
            f"({time.time() - t0:.0f} s)")


def part_l1(ctx, device, store, model_dir, seeds, F):
    sev, ht, open_raw, test_ids, qref, ah_ref, s_of_f = ctx
    for arm in ARMS:
        s_of = s_of_f(arm)
        for seed in seeds:
            start, scaler = ta.load_start(start_path(model_dir, arm, seed), device)
            for n in n1.L1_LEVELS:
                steps = int(F[arm][f"L1_N{n}"])
                for c in test_ids:
                    run_id = f"TA_L1_{arm}_N{n}_{c}_s{seed}"
                    if run_id in store.done:
                        continue
                    y = window(open_raw[c], n)
                    cell = n1.attach_clock({c: dict(static=np.array([5.0, 80.0, 5.0]),
                                                    cycle=np.arange(1, n + 1, dtype=float), y=y)},
                                           arm, s_of, qref, ah_ref)
                    m = ta.fresh_copy(start)
                    ta.finetune(m, cell, [c], scaler, device, steps, seed, mode="l1", n_obs_fixed=0)
                    cyc, pred = n1.predict_test(m, scaler, arm, [c], s_of, qref, ah_ref, {c: y}, n, device)
                    store.save(run_id, m, scaler, dict(arm=arm, level="L1", k=0, draw=-1, seed=seed,
                                                       best_epoch=steps, sev_val_error=np.nan),
                               n1.eol_rows(run_id, arm, "L1", 0, -1, seed, [c], cyc, pred, n))
            log(f"  L1 {arm:10s} seed {seed}: {3 * len(test_ids)} cell fine-tunings done")


def part_l2(ctx, device, store, model_dir, seeds, F, draws_file):
    sev, ht, open_raw, test_ids, qref, ah_ref, s_of_f = ctx
    dr = json.loads(Path(draws_file).read_text())
    for arm in ARMS:
        s_of = s_of_f(arm)
        cells = n1.attach_clock(ht, arm, s_of, qref, ah_ref)
        for seed in seeds:
            start, scaler = ta.load_start(start_path(model_dir, arm, seed), device)
            for k in n1.K_LEVELS:
                steps = int(F[arm][f"L2_k{k}"])
                for d, pick in enumerate(dr[str(k)]):
                    run_id = f"TA_L2_{arm}_k{k}_d{d}_s{seed}"
                    if run_id in store.done:
                        continue
                    t0 = time.time()
                    m = ta.fresh_copy(start)
                    ta.finetune(m, cells, pick, scaler, device, steps, seed, mode="l2")
                    cyc, pred = n1.predict_test(m, scaler, arm, test_ids, s_of, qref, ah_ref, {}, 0, device)
                    store.save(run_id, m, scaler, dict(arm=arm, level="L2", k=k, draw=d, seed=seed,
                                                       best_epoch=steps, sev_val_error=np.nan),
                               n1.eol_rows(run_id, arm, "L2", k, d, seed, test_ids, cyc, pred, 0))
                    log(f"  {run_id:30s} {steps} steps ({time.time() - t0:.0f} s)")


def summary(out):
    runs, eol = pd.read_csv(out / "runs.csv"), pd.read_csv(out / "eol_pred.csv")
    log("TL-A summary (PREDICTIONS only; the test cells are scored in the final evaluation)")
    log(f"runs saved: {len(runs)}  ({runs.groupby(['arm', 'level']).size().to_dict()})")
    l0 = runs[runs.level == "L0"]
    if len(l0):
        log("L0 physics arm, Severson validation error after fine-tuning on physics curves (source data): "
            + " / ".join(f"{v:.4f}" for v in l0.sev_val_error) + "   best steps "
            + " / ".join(str(int(v)) for v in l0.best_epoch))
    log("predicted end of life of the 22 test cells, median over seeds (L0 and L1 only; PREDICTIONS):")
    for (arm, lev, n), g in eol[eol.level.isin(["L0", "L1"])].groupby(["arm", "level", "n_obs"]):
        med = g.groupby("channel").eol_pred.median()
        log(f"  {arm:10s} {lev} N={n:3d}: min {med.min():7.0f}  median {med.median():7.0f}  max {med.max():7.0f}  "
            f"censored predictions {g.eol_pred.isna().mean() * 100:4.1f} %")
    l2 = eol[eol.level == "L2"]
    if len(l2):
        log("L2: predicted lives not printed (confidentiality). Censored share of predictions per arm and k:")
        for (arm, k), g in l2.groupby(["arm", "k"]):
            log(f"  {arm:10s} k={k:2d}: {g.eol_pred.isna().mean() * 100:5.1f} %  ({len(g)} predictions)")
    man = {r.run_id: r.sha256 for r in runs.itertuples()}
    (out / "manifest.json").write_text(json.dumps(dict(
        runs=len(runs), eol_pred_sha256=n1.sha256(out / "eol_pred.csv"), model_sha256=man), indent=2))
    (out / "tla1_report.txt").write_text("\n".join(report), encoding="utf-8")


# ----------------------------------------------------------------------------- setup / self-test

def setup(device):
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = n1.setup(device)
    open_raw = load_open_raw()
    if sorted(open_raw) != test_ids:
        raise ValueError("open raw file and test cells disagree")
    return sev, ht, open_raw, test_ids, qref, ah_ref, s_of_f


def selftest(device):
    import tempfile
    ta.selftest_prior()
    # capacity drops from cycle 30 on: a centred 5-cycle median over cycles 1..100 lets cycles 31-32 pull the
    # value at cycle 30 down; smoothing inside the first 30 cycles cannot see them
    raw = np.r_[np.full(29, 1.10), np.full(71, 1.05)]
    w = window(raw, 30)
    assert np.allclose(w, 1.0)              # smoothed inside the window: the drop at cycle 31 cannot leak in
    assert not np.allclose(nc.running_median(raw, 5)[:30] / nc.Q_NOM, 1.0)   # the old way would have leaked
    syn = n1.synthetic_ctx()
    ctx = n1.setup(device, synthetic=syn)
    sev, ht, open_y, test_ids, qref, ah_ref, s_of_f = ctx
    open_raw = {c: open_y[c] * nc.Q_NOM for c in test_ids}
    ctx2 = (sev, ht, open_raw, test_ids, qref, ah_ref, s_of_f)
    tmp = Path(tempfile.mkdtemp())
    n1.HORIZON = 1500
    n1.part_l0l1(ctx, device, n1.Store(tmp / "start"), seeds=[1], max_epochs=3)
    phys = physics_curves(sorted(ht), s_of_f("phys_P1on"), qref, ah_ref)
    assert all(abs(d["y"][-1] - 0.80) < 0.01 and d["y"][0] > 0.9 for d in phys.values())
    F = {a: {**{f"L1_N{n}": 3 for n in n1.L1_LEVELS}, **{f"L2_k{k}": 3 for k in n1.K_LEVELS}} for a in ARMS}
    dr = {str(k): [sorted(ht)[:k]] for k in n1.K_LEVELS if k <= 2}
    (tmp / "draws.json").write_text(json.dumps(dr))
    old_k = n1.K_LEVELS
    n1.K_LEVELS = (1, 2)
    global L0_MAX, L0_PATIENCE
    L0_MAX, L0_PATIENCE = 40, 2
    try:
        store = n1.Store(tmp / "tla")
        part_l0(ctx2, device, store, tmp / "start" / "models", [1])
        part_l1(ctx2, device, store, tmp / "start" / "models", [1], F)
        part_l2(ctx2, device, store, tmp / "start" / "models", [1], F, tmp / "draws.json")
        n = len(pd.read_csv(tmp / "tla" / "runs.csv"))
        part_l1(ctx2, device, n1.Store(tmp / "tla"), tmp / "start" / "models", [1], F)       # resume
        assert len(pd.read_csv(tmp / "tla" / "runs.csv")) == n == 1 + 2 * 3 * len(test_ids) + 2 * 2
        summary(tmp / "tla")
    finally:
        n1.K_LEVELS = old_k
    e = pd.read_csv(tmp / "tla" / "eol_pred.csv")
    assert set(e.level) == {"L0", "L1", "L2"} and (e[e.level == "L1"].groupby("run_id").size() == 1).all()
    print(f"SELF-TEST tla1 PASSED (L0 physics curves + early stopping, L1 per cell with window fix, L2, resume, "
          f"summary; files in {tmp})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["l0", "l1", "l2", "summary"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.selftest:
        selftest(device); return
    if not args.part:
        sys.exit("choose --part l0 | l1 | l2 | summary (or --selftest)")
    if args.part == "summary":
        summary(OUT); print(f"\nsaved: {OUT}"); return
    F = lengths()
    log(f"tla1 part {args.part} | torch {torch.__version__} | device {device} | lengths {F}")
    t0 = time.time()
    ctx = setup(device)
    store = n1.Store(OUT)
    model_dir = n1.OUT / "models"
    if args.part == "l0":
        part_l0(ctx, device, store, model_dir, n1.SEEDS)
    elif args.part == "l1":
        part_l1(ctx, device, store, model_dir, n1.SEEDS, F)
    else:
        part_l2(ctx, device, store, model_dir, n1.SEEDS, F, n1.OUT / "draws.json")
    log(f"part {args.part} finished in {(time.time() - t0) / 60:.1f} min; runs saved so far: {len(store.done)}")
    (OUT / f"tla1_log_{args.part}.txt").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
