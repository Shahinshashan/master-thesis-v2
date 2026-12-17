"""
p1d_soc_heat.py  -  Thesis V2, sensitivity (b): heat that rises towards the end of discharge

PURPOSE (engineering meaning)
    P1 (cell-temperature step) uses a CONSTANT heat factor k over the whole discharge.
    The data check of 17 Dec 2026 showed that the real heat rate rises strongly when the
    cell is nearly empty (about 2.5-3x in the last 5 %), because the voltage loss
    (overpotential) grows there (Giammichele et al. 2021, A123 26650 LFP cell).
    This script tests how much that changes sigma (severity of a HUST protocol).

    Part 1 - SHAPE of the heat over the discharge, from Severson SOURCE data only
        For every P1 cycle (2017 batches, the same cells/cycles as P1) the heat
        rate is recovered from the measured temperature with the P1 energy balance:
            q(t) = m*cp*dT/dt + (T - T_amb)/R_th          (R_th, T_amb: P1 variant B fit of that cycle)
        and divided by the heat the calibrated model assumes, k*I^2*R_int:
            f(t) = q(t) / (k * I^2 * R_int)
        f is averaged in 10 depth-of-discharge bins (DoD = share of the charge already
        taken out, 0 = full, 1 = empty) and normalised so that its mean over the 4C
        discharge is exactly 1. The total heat therefore stays as calibrated in P1; only
        its DISTRIBUTION over the discharge changes (more heat near empty, less earlier).

    Part 2 - HUST sigma with this shape (protocol table only, no HUST measurement)
        heat during discharge = k * f(DoD) * I^2 * R_int   (charge unchanged)
        applied to the HUST stages AND to the 4C reference; then sigma as in P1c.

ASSUMPTIONS [A]
    - The shape f(DoD) measured at 4C applies to all discharge rates (1-5C).
    - Sensor lag and the 61 s smoothing shift the measured heat slightly later.
    - Suspect cells (poor thermocouple contact, see P1): EL150800460518, EL150800460506
      are excluded from the shape.

HOW TO RUN (needs p1_thermal_calibration.py and p1c_hust_severity.py in code/,
            and the P1 outputs p1_fits.csv / p1_constants.json)
    python code/p1d_soc_heat.py --selftest
    python code/p1d_soc_heat.py
OUTPUT  outputs/p1d_soc_heat/
    p1d_heat_shape.csv, p1d_sigma.csv, p1d_report.txt, p1d_settings.json,
    p1d_heat_shape.png, p1d_sigma_compare.png, p1d_temperature_examples.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1c_hust_severity as p1c  # noqa: E402
from p1_thermal_calibration import DEFAULT_DATA, NOMINAL_AH  # noqa: E402
from p1c_hust_severity import (DEFAULT_PROT, M_CP, Q_NOM, REF_DISCHARGE, T_CHAMBER, W_STAGE, Z,  # noqa: E402
                               cycle_steps, hust_discharge, wang_k)

BINS = np.linspace(0.0, 1.0, 11)          # 10 depth-of-discharge bins
SMOOTH_S = 61                             # s, moving average for dT/dt
SUSPECT = {"EL150800460518", "EL150800460506"}
N_REPEAT = 10
P1_DIR = Path(__file__).resolve().parent.parent / "outputs" / "p1_thermal"
OUT = Path(__file__).resolve().parent.parent / "outputs" / "p1d_soc_heat"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


# ------------------------------------------------------------ part 1: heat shape from Severson
def cycle_heat_ratio(t_s, i_a, temp, r_int, r_th, t_amb, k):
    """Return (DoD, f) for the 4C constant-current discharge of one cycle."""
    g = np.arange(t_s[0], t_s[-1], 1.0)
    tg, ig = np.interp(g, t_s, temp), np.interp(g, t_s, i_a)
    pad = np.pad(tg, (SMOOTH_S // 2, SMOOTH_S // 2), mode="edge")
    ts = np.convolve(pad, np.ones(SMOOTH_S) / SMOOTH_S, mode="valid")
    q = M_CP * np.gradient(ts) + (ts - t_amb) / r_th
    dis = np.where(ig < -3.5)[0]                    # the 4C step: discharge current above 3.5 A
    if len(dis) < 300:
        return None
    a, b = dis[0], dis[-1]
    i_d = -ig[a:b + 1]
    dod = np.concatenate([[0.0], np.cumsum(i_d[:-1])]) / np.sum(i_d)
    f = q[a:b + 1] / (k * i_d ** 2 * r_int)
    return dod, f


def heat_shape(data_dir, fits, k):
    rows = []
    b = fits[fits.variant == "B"]
    for _, r in b.iterrows():
        if r.cell in SUSPECT:
            continue
        z = np.load(data_dir / "cells" / f"{r.cell}.npz")
        hit = np.where(z["summary_cycle"] == r.cycle)[0]
        if not len(hit):
            continue
        o = z["raw_t_offsets"]
        sl = slice(o[hit[0]], o[hit[0] + 1])
        res = cycle_heat_ratio(z["raw_t"][sl].astype(float) * 60, z["raw_I"][sl].astype(float) * NOMINAL_AH,
                               z["raw_T"][sl].astype(float), r.R_int, r.R_th, r.T_amb, k)
        if res is None:
            continue
        dod, f = res
        idx = np.clip(np.digitize(dod, BINS) - 1, 0, len(BINS) - 2)
        for j in range(len(BINS) - 1):
            if np.any(idx == j):
                rows.append(dict(cell=r.cell, cycle=r.cycle, bin=j, f=float(np.mean(f[idx == j]))))
    df = pd.DataFrame(rows)
    shape = df.groupby("bin").f.agg(["median", lambda s: s.quantile(.1), lambda s: s.quantile(.9), "count"])
    shape.columns = ["f_raw_median", "f_p10", "f_p90", "n"]
    norm = shape.f_raw_median.mean()                 # equal-width bins = equal charge -> plain mean
    shape["f_norm"] = shape.f_raw_median / norm
    shape["dod_from"], shape["dod_to"] = BINS[:-1], BINS[1:]
    return shape.reset_index(), norm, df


# ------------------------------------------------------------ part 2: simulation with f(DoD)
def build_trace(steps):
    """1-s trace of C-rate (charge +, discharge -) and DoD at the start of each second (NaN when not discharging).
    The discharge steps follow each other, so DoD = charge taken out so far / total discharge charge."""
    c_list, d_list = [], []
    dod = 0.0
    total = sum(dur * abs(c) for _, c, dur in steps if c < 0) / 3600.0    # in units of nominal capacity
    for lab, c, dur in steps:
        n = max(int(round(dur)), 1)
        c_list.append(np.full(n, c))
        if c < 0:
            d = dod + np.arange(n) * (-c) / 3600.0 / total
            d_list.append(d)
            dod = d[-1] + (-c) / 3600.0 / total
        else:
            d_list.append(np.full(n, np.nan))
    return np.concatenate(c_list), np.concatenate(d_list)


def labels_of(steps):
    return np.concatenate([np.full(max(int(round(d)), 1), lab, dtype=object) for lab, _, d in steps])


def simulate_shaped(c_rate, dod, f_norm, k, r_th):
    """Same exact step solution as P1c, but the heat factor during discharge is k*f(DoD)."""
    fac = np.ones_like(c_rate)
    m = ~np.isnan(dod)
    if f_norm is not None:
        idx = np.clip(np.digitize(dod[m], BINS) - 1, 0, len(BINS) - 2)
        fac[m] = np.asarray(f_norm)[idx]
    t_ss = T_CHAMBER + k * fac * (c_rate * Q_NOM) ** 2 * p1c.R_INT * r_th
    al = np.exp(-1.0 / (M_CP * r_th))
    temp, out = T_CHAMBER, np.empty(len(c_rate))
    for rep in range(N_REPEAT):
        for j, ts in enumerate(t_ss):
            temp = ts + (temp - ts) * al
            if rep == N_REPEAT - 1:
                out[j] = temp
    return out


def sigma_shaped(c, f_norm, k, r_th, k_ref):
    steps = cycle_steps(hust_discharge(*c))
    cr, dod = build_trace(steps)
    lab = labels_of(steps)
    temp = simulate_shaped(cr, dod, f_norm, k, r_th)
    sig = [(np.mean(wang_k(ci, temp[lab == f"D{i + 1}"])) / k_ref) ** (1 / Z) for i, ci in enumerate(c)]
    return float(W_STAGE @ np.array(sig)), temp, lab


def ref_speed(f_norm, k, r_th):
    steps = cycle_steps(REF_DISCHARGE)
    cr, dod = build_trace(steps)
    temp = simulate_shaped(cr, dod, f_norm, k, r_th)
    lab = labels_of(steps)
    return float(np.mean(wang_k(4.0, temp[lab == "REF"]))), temp, lab


# ------------------------------------------------------------ self-test
def selftest():
    print("SELFTEST")
    k, r_th = 1.45, 10.88
    # 1) f = 1 everywhere must reproduce P1c exactly
    kr_new, _, _ = ref_speed(None, k, r_th)
    kr_old, _ = p1c.reference_speed(k, r_th)
    s_new, _, _ = sigma_shaped((5, 4, 3, 1), None, k, r_th, kr_new)
    _, _, s_old = p1c.protocol_severity((5, 4, 3, 1), k, r_th, kr_old)
    print(f"  f = 1: sigma_cell {s_new:.6f} vs P1c {s_old:.6f}")
    assert abs(s_new - s_old) < 1e-6
    # 2) DoD runs from 0 to 1 over the HUST discharge, stage borders at 0.4 / 0.6 / 0.8
    cr, dod = build_trace(cycle_steps(hust_discharge(5, 4, 3, 1)))
    lab = labels_of(cycle_steps(hust_discharge(5, 4, 3, 1)))
    starts = [np.nanmin(dod[lab == f"D{i}"]) for i in range(1, 5)]
    print(f"  stage start DoD: {np.round(starts, 3)} (expected 0 / 0.4 / 0.6 / 0.8)")
    assert np.allclose(starts, [0, .4, .6, .8], atol=0.01)
    # 3) a shape with the same mean but more heat near empty must make the cell hotter
    #    at the END of the discharge and cooler early in the discharge
    f = np.r_[np.full(8, 0.85), 1.6, 1.6]
    _, t_f, lab = sigma_shaped((4, 4, 4, 4), f, k, r_th, kr_new)
    _, t_1, _ = sigma_shaped((4, 4, 4, 4), None, k, r_th, kr_new)
    d4, d1 = np.where(lab == "D4")[0], np.where(lab == "D1")[0]
    print(f"  end of discharge T with shape {t_f[d4[-1]]:.2f} > without {t_1[d4[-1]]:.2f}; "
          f"end of D1 {t_f[d1[-1]]:.2f} < {t_1[d1[-1]]:.2f}")
    assert t_f[d4[-1]] > t_1[d4[-1]] and t_f[d1[-1]] < t_1[d1[-1]]
    print("SELFTEST PASSED")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--protocols", type=Path, default=DEFAULT_PROT)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    const = p1c.load_constants()
    k, r_th = p1c.K_BASE, p1c.RTH_BASE
    fits_file = P1_DIR / "p1_fits.csv"
    for p in [fits_file, args.data_dir / "cells", args.protocols]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")
    fits = pd.read_csv(fits_file)
    log(f"P1d - SOC-dependent heat; constants k {k:.3f}, R_th {r_th:.2f} K/W, R_int {p1c.R_INT:.5f} Ohm "
        f"(batches {const['batches']})")

    shape, norm, raw = heat_shape(args.data_dir, fits, k)
    log(f"\nPart 1 - heat shape from {raw.cell.nunique()} Severson cells / {raw.groupby(['cell', 'cycle']).ngroups} cycles "
        f"(suspect cells excluded: {sorted(SUSPECT)})")
    log(f"  raw mean of f over the 4C discharge (before normalising) = {norm:.2f}  "
        f"(1.0 would mean the P1 heat level is matched on average)")
    for _, r in shape.iterrows():
        log(f"  DoD {r.dod_from:.1f}-{r.dod_to:.1f}: f = {r.f_norm:.2f}  (raw {r.f_raw_median:.2f}, "
            f"10-90 % {r.f_p10:.2f}-{r.f_p90:.2f}, n {int(r.n)})")
    f_norm = shape.f_norm.values

    prot = pd.read_csv(args.protocols)
    cols = ["C1_100-60pct_C", "C2_60-40pct_C", "C3_40-20pct_C", "C4_20pct-2V_C"]
    kr0, tref0, _ = ref_speed(None, k, r_th)
    kr1, tref1, labr = ref_speed(f_norm, k, r_th)
    log(f"\nPart 2 - reference 4C mean cell T: constant heat {tref0[labr == 'REF'].mean():.2f} degC, "
        f"shaped heat {tref1[labr == 'REF'].mean():.2f} degC")
    rows = []
    for _, r in prot.iterrows():
        c = tuple(float(r[cc]) for cc in cols)
        s0, t0, lab = sigma_shaped(c, None, k, r_th, kr0)
        s1, t1, _ = sigma_shaped(c, f_norm, k, r_th, kr1)
        rows.append(dict(protocol=r.protocol, channel_file=r.channel_file, C1=c[0], C2=c[1], C3=c[2], C4=c[3],
                         sigma_const=s0, sigma_shaped=s1,
                         T_D3_const=t0[lab == "D3"].mean(), T_D3_shaped=t1[lab == "D3"].mean(),
                         T_D4_const=t0[lab == "D4"].mean(), T_D4_shaped=t1[lab == "D4"].mean()))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "p1d_sigma.csv", index=False)
    shape.to_csv(OUT / "p1d_heat_shape.csv", index=False)
    ch = (out.sigma_shaped / out.sigma_const - 1) * 100
    rho = out.sigma_shaped.rank().corr(out.sigma_const.rank())
    log(f"  sigma_cell constant heat: {out.sigma_const.min():.3f} / {out.sigma_const.median():.3f} / {out.sigma_const.max():.3f}")
    log(f"  sigma_cell shaped heat:   {out.sigma_shaped.min():.3f} / {out.sigma_shaped.median():.3f} / {out.sigma_shaped.max():.3f}")
    log(f"  change: median |{ch.abs().median():.1f}| %, max |{ch.abs().max():.1f}| %, Spearman rank agreement {rho:.3f}")
    log(f"  D3 stage mean T change: median {(out.T_D3_shaped - out.T_D3_const).median():+.2f} K; "
        f"D4: {(out.T_D4_shaped - out.T_D4_const).median():+.2f} K")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        mid = (shape.dod_from + shape.dod_to) / 2
        ax.bar(mid, shape.f_norm, width=0.09, alpha=0.7, label="f (normalised, mean = 1)")
        ax.errorbar(mid, shape.f_raw_median / norm, yerr=[(shape.f_raw_median - shape.f_p10) / norm,
                    (shape.f_p90 - shape.f_raw_median) / norm], fmt="none", ecolor="k", capsize=3, label="10-90 % of cycles")
        ax.axhline(1, color="k", ls=":", lw=0.8)
        ax.set_xlabel("depth of discharge (0 = full, 1 = empty)"); ax.set_ylabel("heat relative to constant-k model")
        ax.set_title("P1d: shape of the heat over the 4C discharge (Severson 2017)")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "p1d_heat_shape.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(out.sigma_const, out.sigma_shaped, s=14)
        lim = [min(out.sigma_const.min(), out.sigma_shaped.min()) * 0.98, max(out.sigma_const.max(), out.sigma_shaped.max()) * 1.02]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("sigma_cell, constant heat (P1c base)"); ax.set_ylabel("sigma_cell, shaped heat (P1d)")
        fig.tight_layout(); fig.savefig(OUT / "p1d_sigma_compare.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        c = (5.0, 5.0, 5.0, 1.0)
        for fn, ls, name in [(None, "-", "constant heat"), (f_norm, "--", "shaped heat")]:
            kr = kr0 if fn is None else kr1
            _, t, _ = sigma_shaped(c, fn, k, r_th, kr)
            ax.plot(np.arange(len(t)) / 60, t, ls, label=f"5-5-5-1C, {name}")
            _, tr, _ = ref_speed(fn, k, r_th)
            ax.plot(np.arange(len(tr)) / 60, tr, ls, color="k", lw=0.8, label=f"4C reference, {name}")
        ax.set_xlabel("time in cycle [min]"); ax.set_ylabel("modelled cell T [degC]"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT / "p1d_temperature_examples.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    (OUT / "p1d_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "p1d_settings.json").write_text(json.dumps(dict(data_dir=str(args.data_dir), protocols=str(args.protocols),
        k=k, R_th=r_th, R_int=p1c.R_INT, BINS=BINS.tolist(), SMOOTH_S=SMOOTH_S, SUSPECT=sorted(SUSPECT),
        f_norm=f_norm.tolist(), raw_mean_f=norm), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
