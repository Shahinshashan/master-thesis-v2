"""
bc1_batch_choice_check.py  -  Thesis V2: should the source pool be reduced to batch 2017-05-12?

WHY (engineering meaning)
    TW1 showed: inside batch 2017-05-12 the modelled charge temperature (P1) ranks how fast cells
    age very well (Spearman +0.84), inside 2017-06-30 only weakly (+0.29), and the two batches
    differ by an unexplained factor of about 1.8 in life. Before deciding to drop a batch we check:
      1. Is the difference between the two batch correlations real or chance (bootstrap, Fisher z)?
      2. Is the weak 2017-06-30 signal caused by protocols that HUST does not have?
         Criterion fixed from METADATA (not from results): HUST charges 5C to 80 % SOC, then 1C,
         i.e. a LOW second step. Severson cells with a second step C2 >= 5C (high current late in
         the charge, lithium-plating condition) are not HUST-like.
      3. Does temperature add information beyond the charge rate C1 (partial rank correlation)?
      4. THE KEY TEST - transfer to an unseen batch (a stand-in for HUST, which is a new lab):
         fit  log(s) = a + b * T_ch_mean  on one batch, predict the other batch.
         -> ranking quality (Spearman of predicted vs true) and level error (median ratio).
         If the physics trained on one batch ranks the other batch well, the physics transfers;
         the level error shows the size of the batch/lab offset that only target data can fix.
    s = stretch factor from TW1 (> 1 = ages faster than the median cell).

DATA  outputs/tw1_collapse/tw1_cells_ah.csv, outputs/c_physics_fingerprints/c_fingerprints.csv
RUN   python code/bc1_batch_choice_check.py          (self-test: --selftest)
OUT   outputs/bc1_batch_check/bc1_report.txt, bc1_cells.csv, bc1_transfer.png
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TW1 = ROOT / "outputs" / "tw1_collapse" / "tw1_cells_ah.csv"
FP = ROOT / "outputs" / "c_physics_fingerprints" / "c_fingerprints.csv"
OUT = ROOT / "outputs" / "bc1_batch_check"
B1, B2 = "2017-05-12", "2017-06-30"
C2_HIGH = 5.0          # A: second charge step >= 5C = not HUST-like (HUST: 1C); fixed from metadata
N_BOOT, SEED = 2000, 20261218
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def parse_policy(p):
    """'5.4C(60%)-3C' -> (C1 5.4, Q1 60, C2 3.0). Also handles '4C(31%)-5' (missing C)."""
    m = re.match(r"\s*([\d.]+)C\((\d+)%\)-([\d.]+)", str(p))
    return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (np.nan, np.nan, np.nan)


def spear(a, b):
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    m = a.notna() & b.notna()
    return float(a[m].rank().corr(b[m].rank())) if m.sum() >= 5 else np.nan


def boot_ci(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    vals = [spear(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(N_BOOT))]
    return np.nanpercentile(vals, [2.5, 97.5])


def fisher_diff(r1, n1, r2, n2):
    """Two-sided p-value for the difference of two independent correlations (Fisher z)."""
    from math import atanh, sqrt, erf
    z = (atanh(r1) - atanh(r2)) / sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return z, 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))


def partial_spear(x, y, z):
    """Spearman of x and y after removing the linear effect of z on the ranks."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    res = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def transfer(train, test):
    """Fit log(s) = a + b*T on train, predict test. Returns slope, ranking rho, median level ratio."""
    b, a = np.polyfit(train.T_ch_mean, np.log(train.stretch), 1)
    pred = np.exp(a + b * test.T_ch_mean)
    return float(b), spear(pred, test.stretch), float(np.median(pred / test.stretch)), pred


def analyse(df):
    rng = np.random.default_rng(SEED)
    out = {}
    log(f"cells: {B1} {int((df.batch == B1).sum())}, {B2} {int((df.batch == B2).sum())}; "
        f"HUST-like (C2 < {C2_HIGH}C): {B1} {int(((df.batch == B1) & df.hust_like).sum())}, "
        f"{B2} {int(((df.batch == B2) & df.hust_like).sum())}")
    log()
    log("1-3) Spearman of stretch s with descriptors (bootstrap 95 % CI)")
    for sub_name, sub in [("all cells", df), (f"HUST-like only (C2 < {C2_HIGH}C)", df[df.hust_like])]:
        log(f"  [{sub_name}]")
        for b in (B1, B2):
            d = sub[sub.batch == b]
            for col in ["T_ch_mean", "T_ch_max", "C1"]:
                r = spear(d[col], d.stretch)
                lo, hi = boot_ci(d[col].to_numpy(), d.stretch.to_numpy(), rng)
                out[(sub_name, b, col)] = (r, len(d))
                log(f"    {b} n {len(d):2d}  {col:9s} rho {r:+.2f}  [{lo:+.2f}, {hi:+.2f}]")
            log(f"    {b}        partial rho(T_ch_mean, s | C1) {partial_spear(d.T_ch_mean, d.stretch, d.C1):+.2f}")
        r1, n1 = out[(sub_name, B1, "T_ch_mean")]
        r2, n2 = out[(sub_name, B2, "T_ch_mean")]
        z, p = fisher_diff(r1, n1, r2, n2)
        log(f"    difference of T_ch_mean correlations between batches: z = {z:.2f}, p = {p:.4f}")
    log()
    log("4) transfer to an unseen batch (stand-in for a new lab): fit log(s) = a + b*T_ch_mean")
    res = []
    for sub_name, sub in [("all cells", df), ("HUST-like only", df[df.hust_like])]:
        for tr, te in [(B1, B2), (B2, B1)]:
            slope, rho, lvl, _ = transfer(sub[sub.batch == tr], sub[sub.batch == te])
            res.append(dict(subset=sub_name, train=tr, test=te, slope=slope, rank_rho=rho, level_ratio=lvl))
            log(f"  [{sub_name}] train {tr} -> test {te}: slope b {slope:+.2f} per K, ranking rho {rho:+.2f}, "
                f"median predicted/true speed {lvl:.2f}")
    log("  (ranking rho near the within-batch value = physics transfers; level ratio far from 1 = "
        "offset that only target data can fix)")
    return pd.DataFrame(res)


def selftest():
    rng = np.random.default_rng(0)
    n = 40
    t1, t2 = rng.uniform(32.8, 33.8, n), rng.uniform(32.2, 32.8, n)
    s1 = np.exp(0.8 * (t1 - 33.3) + rng.normal(0, .1, n)) * 0.7
    s2 = np.exp(0.8 * (t2 - 32.5) + rng.normal(0, .1, n)) * 1.2
    df = pd.DataFrame(dict(batch=[B1] * n + [B2] * n, T_ch_mean=np.r_[t1, t2], T_ch_max=np.r_[t1, t2] + 3,
                           C1=rng.uniform(3, 8, 2 * n), stretch=np.r_[s1, s2], hust_like=True))
    global report
    report = []
    res = analyse(df)
    r = res.iloc[0]
    assert r.rank_rho > 0.7, r
    assert r.level_ratio < 0.8, r          # model from B1 under-predicts the faster B2 cells
    assert parse_policy("4C(31%)-5") == (4.0, 31.0, 5.0)
    print("SELF-TEST PASSED (transfer keeps ranking, detects level offset; policy parser ok)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    for p in (TW1, FP):
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")
    t = pd.read_csv(TW1)
    fp = pd.read_csv(FP)
    fp = fp[fp.group == "Severson"][["cell", "T_ch_mean", "T_ch_max", "sigma_dis"]]
    df = t.merge(fp, on="cell", how="left")
    if df.T_ch_mean.isna().any():
        log(f"WARNING: no fingerprint for {df[df.T_ch_mean.isna()].cell.tolist()} - dropped")
        df = df.dropna(subset=["T_ch_mean"])
    pol = df.policy.apply(parse_policy)
    df["C1"], df["Q1"], df["C2"] = [pol.str[i] for i in range(3)]
    df["hust_like"] = df.C2 < C2_HIGH
    OUT.mkdir(parents=True, exist_ok=True)
    res = analyse(df)
    df.to_csv(OUT / "bc1_cells.csv", index=False)
    res.to_csv(OUT / "bc1_transfer.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a_, sub, title in [(ax[0], df, "all cells"), (ax[1], df[df.hust_like], f"HUST-like (C2 < {C2_HIGH}C)")]:
            for b, col in [(B1, "C0"), (B2, "C1")]:
                d = sub[sub.batch == b]
                a_.scatter(d.T_ch_mean, d.stretch, s=14, color=col, label=b)
                bb, aa = np.polyfit(d.T_ch_mean, np.log(d.stretch), 1)
                x = np.linspace(d.T_ch_mean.min(), d.T_ch_mean.max(), 20)
                a_.plot(x, np.exp(aa + bb * x), color=col)
            a_.set_yscale("log"); a_.set_xlabel("modelled mean charge temperature T_ch_mean [°C]")
            a_.set_ylabel("stretch factor s (log)"); a_.set_title(title); a_.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "bc1_transfer.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figure not written: {e}")
    (OUT / "bc1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
