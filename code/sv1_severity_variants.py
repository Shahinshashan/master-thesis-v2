"""
sv1_severity_variants.py  -  Thesis V2: Wang severity (W) vs Severson-calibrated severity (S), source only

WHY (engineering meaning)
    The time-warp uses a "clock factor" per cell: how much faster a cell ages per Ah than the
    reference.  Variant W takes it literally from Wang et al. 2011 (physics, no fitting):
        sigma_W = sum |I| * (k_W(C, T) / k_ref)^(1/z) / sum |I|      over the WHOLE cycle
        (k_W = Wang ageing speed at C-rate C and modelled cell temperature T from P1; z = 0.55;
         k_ref = 4C reference discharge; the same rule as P3, now also applied to the charge)
    BC1 showed that the real Severson ageing speed reacts about 50 x more strongly to the
    modelled charge temperature than Wang's Arrhenius term.  Variant S2 therefore keeps Wang's
    RANKING but calibrates the STRENGTH on Severson:
        s_pred = exp(a_batch) * sigma_W ** b        (b fitted; b = 1 would mean Wang is right)
    Variant S1 (diagnostic only) uses the charge-temperature index directly:
        s_pred = exp(a_batch + b * T_ch_mean)
    S1 cannot be used for HUST, whose cells all share the same charge; S2 can (sigma_W is
    computed the same way for HUST cycles).  Baseline 0: s_pred = exp(a_batch) (no physics).
    a_batch = batch level (unexplained offset, TW1), fitted for every variant alike.

TEST (source only). v2 (18 Dec 2026, 11:00 CET): source pool v3 = all 2017 cells of both
      batches minus the 5 paused-and-resumed cells = 79 cells (user decision (a), 10:57 CET).
      v1 used 67 "HUST-like" cells (C2 < 5C); that filter was based on a mapping error (HUST is
      5C to 80 % SOC = 5C(80%)-5C in Severson's notation, KB 182) and is no longer used.
    Leave-one-cell-out: every cell is predicted by a model fitted on the other 66 cells.
    Error per cell e = |ln(s_pred / s_true)|  (0.1 = about 10 % error in ageing speed / life).
DECISION RULE (fixed before the run)
    S2 becomes the primary severity for the HUST time-warp only if its median e is at least 5 %
    lower than that of W AND a one-sided Wilcoxon signed-rank test gives p < 0.05.
    Otherwise W stays primary (physics, pre-registered); S2 is reported as a sensitivity run.
    Both are run on HUST later as pre-registered variants.

DATA   V1 cell files (measured current of cycle ~100), outputs/bc1_batch_check/bc1_cells.csv,
       outputs/p1_thermal/p1_constants.json (via p1c_hust_severity.load_constants)
RUN    python code/sv1_severity_variants.py          (self-test: --selftest)
OUT    outputs/sv1_severity_pool79/sv1_cells.csv, sv1_report.txt, sv1_variants.png
"""

import argparse
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1c_hust_severity as p1c  # noqa: E402
import c_physics_fingerprints as cfp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BC1 = ROOT / "outputs" / "bc1_batch_check" / "bc1_cells.csv"
OUT = ROOT / "outputs" / "sv1_severity_pool79"   # v1 (67 cells) stays in outputs/sv1_severity
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V1\data_processed")
I_MIN_C = 0.05
# 3.6C(80%) / 4C(80%) cells paused at the end of 2017-05-12 and resumed in 2017-06-30
# (data.matr.io batch pages); their capacity rises after the pause -> excluded (decided 10:39 CET)
PAUSED = {"EL150800460486", "EL150800460514", "EL150800460623", "EL150800464865", "EL150800464977"}
N_POOL = 79
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def sigma_cycle(c_rate, k_ref):
    """Wang severity over the whole cycle (charge and discharge), Ah-weighted."""
    temp = cfp.simulate_trace(c_rate)
    on = np.abs(c_rate) > I_MIN_C
    c = np.abs(c_rate[on])
    return float(np.sum(c * (p1c.wang_k(c, temp[on]) / k_ref) ** (1 / p1c.Z)) / np.sum(c))


def wilcoxon_greater(d):
    """One-sided Wilcoxon signed-rank test (H1: median of d > 0), normal approximation with
    tie correction - written out because scipy is not installed in the project environment."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n < 10:
        return np.nan
    r = pd.Series(np.abs(d)).rank().to_numpy()
    w = r[d > 0].sum()
    mu = n * (n + 1) / 4
    _, cnt = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - np.sum(cnt ** 3 - cnt) / 48
    z = (w - mu - 0.5) / sqrt(var)
    return 1 - 0.5 * (1 + erf(z / sqrt(2)))


def design(df, variant):
    """Columns for ln s = X @ beta. Batch intercepts always; plus the physics term."""
    X = pd.get_dummies(df.batch).astype(float)
    if variant == "W":
        return X, np.log(df.sigma_W.to_numpy())          # fixed slope 1 -> offset
    if variant == "S2":
        X = X.assign(log_sigma=np.log(df.sigma_W.to_numpy()))
    if variant == "S1":
        X = X.assign(T=df.T_ch_mean.to_numpy())
    return X, np.zeros(len(df))


def loo(df, variant):
    """Leave-one-cell-out predictions of ln s and the fitted physics slope (median)."""
    y = np.log(df.stretch.to_numpy())
    X, off = design(df, variant)
    X = X.to_numpy()
    pred, slopes = np.empty(len(df)), []
    for i in range(len(df)):
        m = np.arange(len(df)) != i
        beta, *_ = np.linalg.lstsq(X[m], y[m] - off[m], rcond=None)
        pred[i] = X[i] @ beta + off[i]
        if variant in ("S1", "S2"):
            slopes.append(beta[-1])
    return pred, (float(np.median(slopes)) if slopes else np.nan)


def compare(df):
    y = np.log(df.stretch.to_numpy())
    err, slope = {}, {}
    for v in ["0", "W", "S2", "S1"]:
        p, slope[v] = loo(df, v)
        err[v] = np.abs(p - y)
        df[f"pred_{v}"] = np.exp(p)
    log("leave-one-cell-out error e = |ln(s_pred / s_true)| (median; 0.10 = about 10 % in ageing speed)")
    for v, name in [("0", "batch level only (no physics)"), ("W", "Wang severity, literal (b = 1)"),
                    ("S2", "Wang severity, strength calibrated (b fitted)"), ("S1", "charge-temperature index (diagnostic)")]:
        extra = f", fitted slope b {slope[v]:.2f}" if v in ("S1", "S2") else ""
        log(f"  {v:2s} {name:48s} median e {np.median(err[v]):.3f}{extra}")
    within = {b: float(pd.Series(np.log(d.sigma_W)).rank().corr(pd.Series(np.log(d.stretch)).rank()))
              for b, d in df.groupby("batch")}
    log("Spearman(sigma_W, s) within batch: " + ", ".join(f"{b} {r:+.2f}" for b, r in within.items()))
    log(f"spread of ln sigma_W (std) {np.std(np.log(df.sigma_W)):.3f} vs spread of ln s within batch (std) "
        f"{df.groupby('batch').apply(lambda d: np.std(np.log(d.stretch))).mean():.3f}")
    gain = 1 - np.median(err["S2"]) / np.median(err["W"])
    p = wilcoxon_greater(err["W"] - err["S2"])
    log(f"S2 vs W: median error lower by {gain*100:.1f} %, one-sided Wilcoxon p = {p:.4f}")
    for v in ("W", "S2"):
        g = 1 - np.median(err[v]) / np.median(err["0"])
        log(f"  {v} vs no physics: median error lower by {g*100:.1f} %, p = {wilcoxon_greater(err['0'] - err[v]):.4f}")
    primary = "S2" if (gain >= 0.05 and p < 0.05) else "W"
    log(f"DECISION (rule fixed before the run): primary severity for the HUST time-warp = {primary}"
        f"{'' if primary == 'S2' else ' (S2 reported as sensitivity)'}")
    return err, slope, primary


def selftest():
    rng = np.random.default_rng(1)
    n = 60
    sig = np.exp(rng.normal(0, 0.03, n))                          # Wang spread small
    batch = np.where(np.arange(n) < 30, "A", "B")
    s = np.exp(np.where(batch == "A", 0, 0.6) + 8 * np.log(sig) + rng.normal(0, .05, n))   # true b = 8
    df = pd.DataFrame(dict(batch=batch, sigma_W=sig, stretch=s, T_ch_mean=33 + 10 * np.log(sig)))
    global report
    report = []
    err, slope, primary = compare(df)
    assert primary == "S2" and 6 < slope["S2"] < 10, (primary, slope)
    assert wilcoxon_greater(np.r_[np.ones(20), -0.1 * np.ones(5)]) < 0.01
    print("SELF-TEST PASSED (calibrated exponent recovered, decision rule, Wilcoxon)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if not BC1.exists() or not (args.data_dir / "cells").exists():
        sys.exit(f"ERROR: need {BC1} and {args.data_dir / 'cells'}")
    p1c.load_constants()
    cfp.K_HEAT, cfp.R_TH = p1c.K_BASE, p1c.RTH_BASE
    k_ref, t_ref = p1c.reference_speed(cfp.K_HEAT, cfp.R_TH)
    cells = pd.read_csv(BC1)
    found = PAUSED & set(cells.cell.astype(str))
    if found != PAUSED:
        sys.exit(f"ERROR: paused cells not found in {BC1}: {sorted(PAUSED - found)} - check the cell IDs")
    cells = cells[~cells.cell.astype(str).isin(PAUSED)].reset_index(drop=True)
    if len(cells) != N_POOL:
        sys.exit(f"ERROR: expected {N_POOL} cells in the source pool, found {len(cells)}")
    log(f"cells (source pool v3: both 2017 batches minus 5 paused cells): {len(cells)}; k {cfp.K_HEAT:.3f}, R_th {cfp.R_TH:.2f} K/W, "
        f"4C reference T {t_ref:.2f} degC")
    sig = []
    for cid in cells.cell:
        z = np.load(args.data_dir / "cells" / f"{cid}.npz")
        cyc, eol, tr = z["summary_cycle"], z["after_eol"], None
        for want in cfp.CYCLE_CHOICES:
            hit = np.where(cyc == want)[0]
            if len(hit) and not bool(eol[hit[0]]):
                tr = cfp.severson_trace(z, hit[0])
                if tr is not None:
                    break
        sig.append(sigma_cycle(tr, k_ref) if tr is not None else np.nan)
    cells["sigma_W"] = sig
    if cells.sigma_W.isna().any():
        log(f"WARNING: no usable cycle for {cells[cells.sigma_W.isna()].cell.tolist()} - dropped")
        cells = cells.dropna(subset=["sigma_W"]).reset_index(drop=True)
    log(f"sigma_W (whole cycle) min / median / max: {cells.sigma_W.min():.3f} / {cells.sigma_W.median():.3f} / "
        f"{cells.sigma_W.max():.3f}")
    err, slope, primary = compare(cells)
    OUT.mkdir(parents=True, exist_ok=True)
    for v in err:
        cells[f"err_{v}"] = err[v]
    cells.to_csv(OUT / "sv1_cells.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for b, col in zip(sorted(cells.batch.unique()), ["C0", "C1"]):
            d = cells[cells.batch == b]
            ax[0].scatter(d.sigma_W, d.stretch, s=14, color=col, label=b)
        ax[0].set_xscale("log"); ax[0].set_yscale("log")
        ax[0].set_xlabel("Wang severity sigma_W (whole cycle)"); ax[0].set_ylabel("observed stretch s")
        ax[0].legend(fontsize=8)
        ax[1].boxplot([err[v] for v in ["0", "W", "S2", "S1"]])
        ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_xticklabels(["no physics", "W", "S2", "S1"])
        ax[1].set_ylabel("|ln(s_pred / s_true)|, leave-one-out")
        fig.tight_layout(); fig.savefig(OUT / "sv1_variants.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figure not written: {e}")
    (OUT / "sv1_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "sv1_settings.json").write_text(json.dumps(dict(k=cfp.K_HEAT, R_th=cfp.R_TH, R_int=p1c.R_INT,
                                                           primary=primary, slopes=slope), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
