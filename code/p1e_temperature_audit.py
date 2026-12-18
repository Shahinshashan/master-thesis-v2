"""
p1e_temperature_audit.py  -  Thesis V2, physics step P1, check PS4 (temperature data quality)

WHY THIS CHECK (engineering meaning)
    The heat factor k and the thermal resistance R_th of P1 (cell-temperature model) were
    fitted to the MEASURED Severson cell temperatures. If a thermocouple had poor contact,
    fell off, or was switched with a neighbour channel, the fitted k and R_th are wrong.
    Evidence that this happens in Severson:
      - data.matr.io dataset page: thermal contact "can vary substantially", the thermocouple
        "sometimes loses contact during cycling"; batch pages: channels 15/16 switched,
        channels 7 and 21 fell off (2017-06-30), inconsistent chamber temperature (2017-05-12).
      - Severson et al. 2019 (Nature Energy 4, 383-391), Fig. 3 caption: four cells excluded
        because temperature probes lost contact.
      - Lu, Xiong et al. 2022 (Energy Storage Materials 50, 139-151), p. 8: Severson's
        temperature-integral feature removed "because of the abnormal temperature collections
        of some batteries".
    The P1 fit already used only cycles with temp_valid = 1 (V1 rules T1/T2/T2b, 22 Nov 2026).
    This script checks whether ABNORMAL TRACES STILL REMAIN among the fitted cycles, and how much
    the P1 constants would change without them.

WHAT IS CHECKED PER FITTED CYCLE (all thresholds fixed BEFORE the run)
    1. temp_valid flag = 1 (must hold for every fitted cycle; any 0 is a pipeline error)
    2. heat ratio = measured temperature rise during the 4C discharge / adiabatic rise
       (I^2 * R_int * t / (m * cp)). Flag if < 0.25 (same threshold as V1 rule T2b, which sat in a
       natural gap of the data: 0.16 | gap | 0.42).
    3. jumps: any step between two consecutive temperature samples larger than 2.0 K
       (a real cell of 44 J/K heated with < 10 W cannot change 2 K within one sample interval
       of a few seconds; jumps indicate contact loss or a logging glitch).
    4. flat trace: temperature standard deviation during the 4C discharge < 0.15 K
       (V1 rule T1 used T_std < 0.148 degC for "sensor not following the cell").
    5. robust outliers of the fitted values (variant B: R_th, k, fit RMSE): robust z-score
       |z| = 0.6745 * |x - median| / MAD > 3.5 (Iglewicz & Hoaglin 1993, "How to detect and
       handle outliers", ASQC Quality Press).
    6. fitted ambient temperature T_amb more than 3 K from the 30 degC chamber set point
       (Severson chamber 30 degC; 2017-05-12 page notes inconsistent chamber control).
    A CELL is flagged if at least 2 of its fitted cycles are flagged.
    Consistency with P1d: the constants are also recomputed without the two cells that P1d
    already treated as suspect (EL150800460518, EL150800460506; V1 heat ratio 0.42 and 0.54).
    Cross-check with V1: the V1 per-cell temperature table (s2c1c_rule_cells.csv) is joined.

DECISION RULE (pre-stated)
    Recompute the variant-B constants (median k, k p10/p90, median R_th, median R_int) without the
    flagged cycles and cells. If every median changes by less than 5 %, the P1 constants stay
    as they are (P1c showed sigma_cell changes of at most 4.3 % even across the whole k
    p10-p90 range). If any median changes by 5 % or more, P1 is re-run without the flagged
    cells and the chain (P1b, P1c, R1, fingerprints) is repeated.

DATA (read-only)
    <data-dir>/cells/<cell>.npz, <data-dir>/s2c1c_thermal_features.csv   (as in P1)
    outputs/p1_thermal/p1_fits.csv, outputs/p1_thermal/p1_constants.json (P1 results)

HOW TO RUN (VS Code terminal, project .venv active)
    python code/p1e_temperature_audit.py
    optional: --data-dir "D:\\Master's Thesis\\Thesis_V1\\data_processed"
    self-test (no data needed): python code/p1e_temperature_audit.py --selftest
OUTPUT  outputs/p1e_temperature_audit/
    p1e_cycles.csv        one row per fitted cycle with all indicators and flags
    p1e_cells.csv         one row per cell
    p1e_report.txt        summary and decision (also printed)
    p1e_traces_flagged.png   measured temperature of flagged cycles (or the 4 worst ones)
    p1e_indicators.png       heat ratio and robust z-scores of all cycles
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M_KG, CP, NOMINAL_AH, CHAMBER = 0.039, 1127.0, 1.1, 30.0
RATIO_MIN, JUMP_K, FLAT_STD, Z_MAX, TAMB_DEV, CHANGE_MAX = 0.25, 2.0, 0.15, 3.5, 3.0, 0.05
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V1\data_processed")
DEFAULT_V1_RULES = Path(r"D:\Master's Thesis\Thesis_V1\outputs\reports\s2c1c_rule_cells.csv")
# cells already treated as suspect in P1d (17 Dec 2026): weak heating response in V1 (ratio 0.42 / 0.54)
P1D_SUSPECTS = ["EL150800460518", "EL150800460506"]
ROOT = Path(__file__).resolve().parent.parent
P1_OUT = ROOT / "outputs" / "p1_thermal"
OUT = ROOT / "outputs" / "p1e_temperature_audit"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def cycle_arrays(z, idx):
    """Raw t [s], I [A], T [degC] of the idx-th stored cycle (same as in P1)."""
    def seg(name):
        o = z[name + "_offsets"]
        return z[name][o[idx]:o[idx + 1]].astype(float)
    return seg("raw_t") * 60.0, seg("raw_I") * NOMINAL_AH, seg("raw_T")


def trace_indicators(t_s, i_a, temp, r_int):
    """Indicators 2-4 of one cycle. The 4C discharge = samples with I < -3.5 A (4C = -4.4 A)."""
    dis = np.where(i_a < -3.5)[0]
    out = dict(heat_ratio=np.nan, max_jump_K=np.nan, dis_std_K=np.nan, n_dis=int(len(dis)))
    if len(temp) > 1:
        out["max_jump_K"] = float(np.max(np.abs(np.diff(temp))))
    if len(dis) < 5:
        return out
    seg = slice(dis[0], dis[-1] + 1)
    dt = float(t_s[dis[-1]] - t_s[dis[0]])
    i_mean = float(np.mean(np.abs(i_a[seg])))
    adiabatic = i_mean ** 2 * r_int * dt / (M_KG * CP)
    rise = float(temp[dis[-1]] - temp[dis[0]])
    out["heat_ratio"] = rise / adiabatic if adiabatic > 0 else np.nan
    out["dis_std_K"] = float(np.std(temp[seg]))
    return out


def robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def flag_cycles(df):
    """Adds the flag columns (pure function, used by the self-test as well)."""
    df = df.copy()
    df["z_R_th"], df["z_k"], df["z_rmse"] = robust_z(df.R_th), robust_z(df.k), robust_z(df.rmse_K)
    df["f_invalid"] = df.temp_valid != 1
    df["f_ratio"] = df.heat_ratio < RATIO_MIN
    df["f_jump"] = df.max_jump_K > JUMP_K
    df["f_flat"] = df.dis_std_K < FLAT_STD
    df["f_outlier"] = (df[["z_R_th", "z_k", "z_rmse"]].abs() > Z_MAX).any(axis=1)
    df["f_tamb"] = (df.T_amb - CHAMBER).abs() > TAMB_DEV
    fcols = ["f_invalid", "f_ratio", "f_jump", "f_flat", "f_outlier", "f_tamb"]
    df["flagged"] = df[fcols].any(axis=1)
    df["reasons"] = df[fcols].apply(lambda r: ",".join(c[2:] for c in fcols if r[c]), axis=1)
    return df


def constants(b):
    return dict(k=float(b.k.median()), k_p10=float(b.k.quantile(.1)), k_p90=float(b.k.quantile(.9)),
                R_th=float(b.R_th.median()), R_int=float(b.R_int.median()))


def decide(before, after):
    """Relative change of the medians; True = constants stay."""
    ch = {key: abs(after[key] - before[key]) / abs(before[key]) for key in ["k", "R_th", "R_int"]}
    return ch, all(v < CHANGE_MAX for v in ch.values())


def selftest():
    """Synthetic checks of the indicators, the flags and the decision rule."""
    t = np.arange(0, 600, 5.0)
    i = np.where(t < 300, 2.0, -4.4)
    r = 0.0171
    good = 30 + np.cumsum(np.where(i < 0, i ** 2 * r * 5 / (M_KG * CP) * 0.9, 0.0))
    ind = trace_indicators(t, i, good, r)
    assert 0.85 < ind["heat_ratio"] < 0.95, ind
    assert ind["max_jump_K"] < JUMP_K and ind["dis_std_K"] > FLAT_STD
    loose = good.copy(); loose[i < 0] = 30.2                      # sensor off the cell
    ind2 = trace_indicators(t, i, loose, r)
    assert ind2["heat_ratio"] < RATIO_MIN and ind2["dis_std_K"] < FLAT_STD
    spike = good.copy(); spike[80] += 5.0
    assert trace_indicators(t, i, spike, r)["max_jump_K"] > JUMP_K
    rng = np.random.default_rng(1)
    df = pd.DataFrame(dict(cell=[f"c{j // 5}" for j in range(40)], cycle=np.tile([10, 50, 100, 200, 300], 8),
                           temp_valid=1, heat_ratio=rng.uniform(.7, 1.1, 40), max_jump_K=.3, dis_std_K=1.5,
                           R_th=rng.normal(11.4, .8, 40), k=rng.normal(1.44, .1, 40), rmse_K=rng.uniform(.05, .15, 40),
                           T_amb=rng.normal(30, .5, 40), R_int=.0171))
    df.loc[3, "heat_ratio"] = 0.1; df.loc[4, "R_th"] = 40.0
    f = flag_cycles(df)
    assert f.loc[3, "f_ratio"] and f.loc[4, "f_outlier"] and f.flagged.sum() == 2, f[f.flagged]
    b = constants(df)
    assert decide(b, b)[1] and not decide(b, dict(b, k=b["k"] * 1.06))[1]
    print("SELF-TEST PASSED (indicators, flags, robust z, decision rule)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--v1-rules", type=Path, default=DEFAULT_V1_RULES)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    d = args.data_dir
    for p in [d / "cells", d / "s2c1c_thermal_features.csv", P1_OUT / "p1_fits.csv", P1_OUT / "p1_constants.json"]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}  (run p1_thermal_calibration.py first)")
    fits = pd.read_csv(P1_OUT / "p1_fits.csv")
    b = fits[fits.variant == "B"].copy()
    const_json = json.loads((P1_OUT / "p1_constants.json").read_text())
    therm = pd.read_csv(d / "s2c1c_thermal_features.csv", usecols=["output_id", "cycle", "temp_valid"])
    tv = {(r.output_id, int(r.cycle)): int(r.temp_valid) for r in therm.itertuples()}

    rows, traces = [], {}
    for cid, grp in b.groupby("cell"):
        z = np.load(d / "cells" / f"{cid}.npz")
        cyc = z["summary_cycle"]
        for r in grp.itertuples():
            hit = np.where(cyc == r.cycle)[0]
            if len(hit) == 0:
                log(f"WARNING: {cid} cycle {r.cycle} not found in the cell file"); continue
            t_s, i_a, temp = cycle_arrays(z, hit[0])
            ind = trace_indicators(t_s, i_a, temp, r.R_int)
            rows.append(dict(cell=cid, cycle=int(r.cycle), temp_valid=tv.get((cid, int(r.cycle)), -1),
                             R_th=r.R_th, k=r.k, rmse_K=r.rmse_K, T_amb=r.T_amb, R_int=r.R_int, C1=r.C1, **ind))
            traces[(cid, int(r.cycle))] = (t_s / 60.0, temp, i_a)
    cyc_df = flag_cycles(pd.DataFrame(rows))
    cells = (cyc_df.groupby("cell").agg(n_cycles=("cycle", "size"), n_flagged=("flagged", "sum"),
                                        R_th_median=("R_th", "median"), R_th_cv=("R_th", lambda x: x.std() / x.mean()),
                                        k_median=("k", "median"), heat_ratio_median=("heat_ratio", "median"),
                                        reasons=("reasons", lambda x: ";".join(sorted({s for v in x for s in v.split(",") if s}))))
             .reset_index())
    cells["cell_flagged"] = cells.n_flagged >= 2
    if args.v1_rules.exists():                               # cross-check with the V1 temperature rules
        v1 = pd.read_csv(args.v1_rules).set_index("output_id")
        cells = cells.join(v1[["t2", "t1_flagged", "t2b_cycles", "ratio_median", "rho_dT_IR"]]
                           .add_prefix("v1_"), on="cell")
    else:
        log(f"NOTE: V1 rule table not found ({args.v1_rules}) - V1 cross-check skipped")
    cells["p1d_suspect"] = cells.cell.isin(P1D_SUSPECTS)
    OUT.mkdir(parents=True, exist_ok=True)
    cyc_df.to_csv(OUT / "p1e_cycles.csv", index=False)
    cells.to_csv(OUT / "p1e_cells.csv", index=False)

    log(f"P1 calibration audited: {cyc_df.cell.nunique()} cells, {len(cyc_df)} fitted cycles (variant B)")
    log(f"thresholds: heat ratio < {RATIO_MIN}; jump > {JUMP_K} K; discharge std < {FLAT_STD} K; "
        f"robust |z| > {Z_MAX}; |T_amb - 30| > {TAMB_DEV} K; cell flagged if >= 2 flagged cycles")
    log(f"temp_valid != 1 among fitted cycles: {int(cyc_df.f_invalid.sum())}  (must be 0)")
    for c in ["f_ratio", "f_jump", "f_flat", "f_outlier", "f_tamb"]:
        log(f"  cycles flagged by {c[2:]:8s}: {int(cyc_df[c].sum())}")
    log(f"cycles flagged (any reason): {int(cyc_df.flagged.sum())} of {len(cyc_df)}")
    log(f"heat ratio 10/50/90 %: {cyc_df.heat_ratio.quantile([.1, .5, .9]).round(2).tolist()}  (V1: median 0.89)")
    log(f"max jump  10/50/90 %: {cyc_df.max_jump_K.quantile([.1, .5, .9]).round(2).tolist()} K")
    fl = cells[cells.cell_flagged]
    log(f"cells flagged: {len(fl)} -> {fl.cell.tolist()}")
    if len(cyc_df[cyc_df.flagged]):
        log("flagged cycles:")
        for r in cyc_df[cyc_df.flagged].itertuples():
            log(f"  {r.cell} cycle {r.cycle}: {r.reasons}  (ratio {r.heat_ratio:.2f}, jump {r.max_jump_K:.2f} K, "
                f"R_th {r.R_th:.1f}, k {r.k:.2f}, T_amb {r.T_amb:.1f})")

    before = constants(cyc_df)
    keep = cyc_df[~cyc_df.flagged & ~cyc_df.cell.isin(fl.cell)]
    log()
    log(f"constants check (json k {const_json['k']:.3f}, R_th {const_json['R_th']:.2f}):")
    if len(keep) == len(cyc_df):
        log("  nothing flagged -> constants unchanged by definition")
        stay = True
    elif len(keep) < 10:
        log(f"  only {len(keep)} cycles left after exclusion -> P1 must be re-run with more cells (decision: RE-RUN)")
        stay = False
    else:
        after = constants(keep)
        ch, stay = decide(before, after)
        for key in ["k", "k_p10", "k_p90", "R_th", "R_int"]:
            extra = f"  change {ch[key]*100:.1f} %" if key in ch else ""
            log(f"  {key:6s} all: {before[key]:.4g}   without flagged: {after[key]:.4g}{extra}")
        log(f"  cycles kept: {len(keep)} of {len(cyc_df)}, cells kept: {keep.cell.nunique()}")
    # scenario C: also without the cells already treated as suspect in P1d (consistency with P1d)
    keep_c = keep[~keep.cell.isin(P1D_SUSPECTS)]
    if stay and len(keep_c) >= 10 and len(keep_c) < len(keep):
        after_c = constants(keep_c)
        ch_c, stay_c = decide(before, after_c)
        log(f"  also without the P1d suspects {P1D_SUSPECTS}: k {after_c['k']:.4g} ({ch_c['k']*100:.1f} %), "
            f"R_th {after_c['R_th']:.4g} ({ch_c['R_th']*100:.1f} %), R_int {after_c['R_int']:.4g} ({ch_c['R_int']*100:.1f} %), "
            f"cycles {len(keep_c)}")
        stay = stay and stay_c
    if "v1_ratio_median" in cells:
        log()
        log("V1 cross-check (s2c1c, 22 Nov 2026) for the audited cells:")
        for r in cells.itertuples():
            log(f"  {r.cell}: V1 T2 {r.v1_t2}, T1 cycles {r.v1_t1_flagged}, T2b cycles {r.v1_t2b_cycles}, "
                f"V1 heat ratio {r.v1_ratio_median:.2f}, V1 rho(dT,IR) {r.v1_rho_dT_IR:.2f}"
                f"{'  <- P1d suspect' if r.p1d_suspect else ''}{'  <- flagged now' if r.cell_flagged else ''}")
    log(f"DECISION: {'constants STAY (all median changes < 5 %)' if stay else 'RE-RUN P1 without the flagged cells, then P1b/P1c/R1/fingerprints'}")

    try:                                                   # figures must never stop the report
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = cyc_df[cyc_df.flagged]
        if len(show) == 0:
            show = cyc_df.assign(s=cyc_df[["z_R_th", "z_k", "z_rmse"]].abs().max(axis=1)).nlargest(4, "s")
        show = show.head(6)
        fig, axes = plt.subplots(len(show), 1, figsize=(8, 2.2 * len(show)), squeeze=False)
        for ax, r in zip(axes[:, 0], show.itertuples()):
            tm, temp, i_a = traces[(r.cell, r.cycle)]
            ax.plot(tm, temp, lw=1, label="measured T")
            ax.set_ylabel("T [°C]")
            ax2 = ax.twinx(); ax2.plot(tm, i_a, color="0.7", lw=.8); ax2.set_ylabel("I [A]")
            ax.set_title(f"{r.cell} cycle {r.cycle}: {r.reasons or 'not flagged (largest |z|)'}", fontsize=9)
        axes[-1, 0].set_xlabel("time [min]")
        fig.tight_layout(); fig.savefig(OUT / "p1e_traces_flagged.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].scatter(cyc_df.cycle, cyc_df.heat_ratio, c=cyc_df.flagged.map({True: "C3", False: "C0"}), s=14)
        ax[0].axhline(RATIO_MIN, color="C3", ls="--", label=f"threshold {RATIO_MIN}")
        ax[0].set_xlabel("cycle"); ax[0].set_ylabel("heat ratio measured / adiabatic"); ax[0].legend()
        zz = cyc_df[["z_R_th", "z_k", "z_rmse"]]
        ax[1].boxplot([zz[c].dropna() for c in zz.columns])
        ax[1].set_xticks([1, 2, 3]); ax[1].set_xticklabels(["R_th", "k", "fit RMSE"])
        for v in (-Z_MAX, Z_MAX):
            ax[1].axhline(v, color="C3", ls="--")
        ax[1].set_ylabel("robust z-score")
        fig.tight_layout(); fig.savefig(OUT / "p1e_indicators.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    (OUT / "p1e_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
