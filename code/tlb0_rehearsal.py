"""
tlb0_rehearsal.py  -  Thesis V2, TL-B step 0: does MMD alignment add value? (pre-registered rehearsal, SOURCE ONLY)

PRE-REGISTERED RULE (page 10 section 8.7, 18 Dec 2026; page 08 section 8)
    pseudo-target : the 20 % of the source cells with the highest modelled charge temperature T_ch_mean
                    (pool v3: 16 of 78)  - a "different use case" inside Severson
    pseudo-source : the other 62 cells
    L1            : first N = 100 cycles of the pseudo-target cells used as UNLABELLED inputs (25 / 50 reported)
    arms          : no alignment (lambda = 0) vs MMD; primary arm with physics (P1 on), no-physics reported; 5 seeds
    MMD adds value if ALL hold: median paired RMSE >= 5 % lower than no alignment; one-sided Wilcoxon p < 0.05;
                    in >= 4 of 5 seeds.   Otherwise E is considered next (user: "MMD first").

DECISIONS (user, 19 Dec 2026, 13:30 CET)
    lambda from 0.1 / 1 / 10, chosen on HALF of the pseudo-target cells (8, 'tune'); the rule is tested on the
    OTHER half (8, 'rule') - so lambda is not chosen and judged on the same cells.  Choice: lowest mean over
    seeds of the median per-cell RMSE at N = 100, per arm.
    features aligned: last LSTM layer over the window.

OTHER FIXED CHOICES (stated before the run)
    pseudo-source split: 50 training / 12 early-stopping cells, random (seed 20261222)
    tune / rule halves: random split of the 16 pseudo-target cells (seed 20261222)
    scoring: per-cell RMSE of Q/Q_nom on the cycles after the window, with the window observed (same as NN-0)
    Only Severson data is used - no HUST file is read.

RUN    python code/tlb0_rehearsal.py --selftest
       python code/tlb0_rehearsal.py              (GPU, about 10-20 min; resumable)
OUT    outputs/tlb/tlb0_scores.csv, tlb0_report.txt, tlb0_sets.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn1_basic_physics as n1  # noqa: E402  (window summary on; clock)
import nn_common as nc  # noqa: E402
import tlb_common as tb  # noqa: E402
import torch  # noqa: E402

OUT = nc.ROOT / "outputs" / "tlb"
ARMS = ("phys_P1on", "nophys")          # primary first
LAMBDAS = (0.0, 0.1, 1.0, 10.0)
N_WINDOW = 100
SPLIT_SEED = 20261222
SHARE_TARGET, N_ES = 0.20, 12
report = []


def log(s=""):
    print(s, flush=True)
    report.append(str(s))


def make_sets(stress):
    """stress: dict cell -> T_ch_mean.  Returns pseudo-target tune/rule halves and pseudo-source train/es."""
    cells = sorted(stress)
    n_t = int(round(SHARE_TARGET * len(cells)))
    ranked = sorted(cells, key=lambda c: (-stress[c], c))
    target = sorted(ranked[:n_t])
    source = sorted(ranked[n_t:])
    rng = np.random.default_rng(SPLIT_SEED)
    perm = list(rng.permutation(target))
    tune, rule = sorted(perm[:n_t // 2]), sorted(perm[n_t // 2:])
    perm_s = list(rng.permutation(source))
    es, train = sorted(perm_s[:N_ES]), sorted(perm_s[N_ES:])
    return dict(tune=tune, rule=rule, train=train, es=es)


def run(sev, s_of_f, qref, ah_ref, sets, device, seeds, out, max_epochs=None):
    out.mkdir(parents=True, exist_ok=True)
    f = out / "tlb0_scores.csv"
    done = set(pd.read_csv(f).job) if f.exists() else set()
    target = sets["tune"] + sets["rule"]
    for arm in ARMS:
        cells = n1.attach_clock(sev, arm, s_of_f(arm), qref, ah_ref)
        scaler = nc.Scaler().fit(np.stack([cells[c]["static"] for c in sets["train"]]))
        for lam in LAMBDAS:
            for seed in seeds:
                job = f"{arm}_lam{lam}_s{seed}"
                if job in done:
                    continue
                t0 = time.time()
                kw = {} if max_epochs is None else dict(max_epochs=max_epochs)
                model, ep, v = tb.train_mmd(seed, cells, sets["train"], sets["es"], scaler, device,
                                            cells, target, N_WINDOW, lam, **kw)
                rows = []
                for n in (25, 50, 100):
                    pred, tg, sc = n1.nn0.predict(model, cells, target, [n] * len(target), scaler, device)
                    for c, e in zip(target, nc.rmse_per_cell(pred, tg, sc)):
                        rows.append(dict(job=job, arm=arm, lam=lam, seed=seed, cell=c,
                                         half="tune" if c in sets["tune"] else "rule", n_obs=n, rmse=float(e),
                                         best_epoch=ep, es_error=v))
                pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
                log(f"  {job:24s} best epoch {ep:3d}  source early-stopping error {v:.4f}  ({time.time() - t0:.0f} s)")


def decide(out, seeds):
    s = pd.read_csv(out / "tlb0_scores.csv")
    log("TL-B rehearsal (SOURCE ONLY): MMD vs no alignment, pseudo-target = hottest-charging 20 % of the source")
    verdicts = {}
    for arm in ARMS:
        a = s[(s.arm == arm) & (s.n_obs == N_WINDOW)]
        tune = a[a.half == "tune"].groupby(["lam", "seed"]).rmse.median().groupby("lam").mean()
        cand = tune.drop(0.0)
        lam = float(cand.idxmin())
        log(f"  {arm}: lambda chosen on the 'tune' half = {lam}  (mean median RMSE: "
            + ", ".join(f"{k}: {v:.4f}" for k, v in tune.items()) + ")")
        wins = 0
        for seed in seeds:
            r = a[a.half == "rule"]
            base = r[(r.lam == 0.0) & (r.seed == seed)].set_index("cell").rmse
            new = r[(r.lam == lam) & (r.seed == seed)].set_index("cell").rmse.reindex(base.index)
            gain = (base.median() - new.median()) / base.median()
            p = nc.wilcoxon_greater((base - new).to_numpy())
            ok = gain >= nc.SESOI and p < nc.ALPHA
            wins += ok
            log(f"     seed {seed}: median RMSE {base.median():.4f} -> {new.median():.4f}  gain {gain * 100:+5.1f} %  "
                f"p = {p:.3f}  {'meets' if ok else 'fails'}")
        verdicts[arm] = dict(lam=lam, seeds_met=int(wins), adds_value=bool(wins >= nc.MIN_SEEDS))
        log(f"     -> MMD {'ADDS VALUE' if wins >= nc.MIN_SEEDS else 'does NOT add value'} "
            f"({wins} of {len(seeds)} seeds; {nc.MIN_SEEDS} needed)")
        for n in (25, 50):
            b = s[(s.arm == arm) & (s.n_obs == n) & (s.half == "rule")]
            g = (b[b.lam == 0.0].groupby("seed").rmse.median() - b[b.lam == lam].groupby("seed").rmse.median()) \
                / b[b.lam == 0.0].groupby("seed").rmse.median()
            log(f"     reported only, N = {n}: gain per seed " + " / ".join(f"{x * 100:+.1f} %" for x in g))
    primary = verdicts[ARMS[0]]["adds_value"]
    log(f"DECISION (primary arm {ARMS[0]}): " + ("MMD stays (TL-B = MMD)." if primary else
        "MMD fails the rule -> next step per section 8.7: test E with the same rule (supervisor to be informed "
        "if E replaces MMD); if E also fails, MMD stays and the negative result is reported."))
    (out / "tlb0_verdict.json").write_text(json.dumps(verdicts, indent=2))
    (out / "tlb0_report.txt").write_text("\n".join(report), encoding="utf-8")
    return verdicts


def selftest(device):
    import tempfile
    tb.selftest_mmd()
    sev, s_sev, ht, open_y, test_ids, qref, ah_ref, s_hust = n1.synthetic_ctx()
    ctx = n1.setup(device, synthetic=(sev, s_sev, ht, open_y, test_ids, qref, ah_ref, s_hust))
    sev, _, _, _, qref, ah_ref, s_of_f = ctx
    stress = {c: float(d["static"][0]) for c, d in sev.items()}       # synthetic stand-in for T_ch_mean
    global N_ES
    N_ES = 3
    sets = make_sets(stress)
    assert len(sets["tune"]) + len(sets["rule"]) == 4 and not set(sets["tune"]) & set(sets["rule"])
    assert not set(sets["train"] + sets["es"]) & set(sets["tune"] + sets["rule"])
    tmp = Path(tempfile.mkdtemp())
    run(sev, s_of_f, qref, ah_ref, sets, device, [1, 2], tmp, max_epochs=2)
    n = len(pd.read_csv(tmp / "tlb0_scores.csv"))
    run(sev, s_of_f, qref, ah_ref, sets, device, [1, 2], tmp, max_epochs=2)          # resume: nothing new
    assert len(pd.read_csv(tmp / "tlb0_scores.csv")) == n == 2 * 4 * 2 * 4 * 3
    v = decide(tmp, [1, 2])
    assert set(v) == set(ARMS) and all(x["lam"] in LAMBDAS[1:] for x in v.values())
    print(f"SELF-TEST tlb0 PASSED (sets disjoint, training with/without MMD, resume, rule; files in {tmp})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if args.selftest:
        selftest(device); return
    log(f"tlb0 | torch {torch.__version__} | device {device} | arms {list(ARMS)} | lambdas {LAMBDAS}")
    t0 = time.time()
    sev = nc.load_source(static_cols=nc.STATIC_CHARGE)
    st = pd.read_csv(nc.STATIC)
    st = st[st.domain == "Severson"].set_index("cell")
    stress = st.loc[sorted(sev), "T_ch_mean"].astype(float).to_dict()
    s_sev = st.s_W.to_dict()
    s_of_f = lambda arm: (lambda c: s_sev[c]) if arm == "phys_P1on" else None   # noqa: E731
    qref, ah_ref = n1.load_physics()
    sets = make_sets(stress)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tlb0_sets.json").write_text(json.dumps(sets, indent=2))
    log(f"pseudo-target: {len(sets['tune'])} tune + {len(sets['rule'])} rule cells (T_ch_mean >= "
        f"{min(stress[c] for c in sets['tune'] + sets['rule']):.2f} degC); pseudo-source: {len(sets['train'])} "
        f"training + {len(sets['es'])} early-stopping cells")
    run(sev, s_of_f, qref, ah_ref, sets, device, n1.SEEDS, OUT)
    log(f"rehearsal finished in {(time.time() - t0) / 60:.1f} min")
    decide(OUT, n1.SEEDS)
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
