"""
p1b_heat_check.py  -  Thesis V2, physics step P1b (check of the heat factor k)   v1.2 (2017 batches only)

PURPOSE (engineering meaning)
    P1 found that the cell heats up about 1.45 times more than the measured
    pulse resistance predicts (heat factor k = 1.45, variant B). Before using
    variant B for HUST, we check with independent evidence that this extra
    heat is real. Three checks, all on SOURCE data (Severson) only:

    (1) Phase-wise heat factor (temperature):
          m*cp*dT/dt = k_ch*I^2*R_int (charging) + k_dis*I^2*R_int (discharging)
                       - (T - T_amb)/R_th
        If the extra heat came mainly from reversible (entropic) heat, k_ch
        and k_dis would differ strongly, because that heat changes sign with
        the current direction (Bernardi et al. 1985).

    (2) Energy balance over one full cycle (voltage; PRIMARY check):
          heat_irr = integral(V*I dt) - Q_net * U_ref        [J]
          k_E      = heat_irr / integral(I^2 * R_int dt)
        Energy put in while charging minus energy taken out while discharging
        is the energy turned into heat in the cell. Over a full cycle the
        reversible (entropic) heat cancels, because the cell returns to the same
        state. Q_net * U_ref corrects for a small charge imbalance between
        charge and discharge (U_ref = 3.3 V, typical LFP voltage plateau; an
        assumption, its effect is reported).

    (3) Voltage relaxation after the fast charge (voltage; SECONDARY check):
          R_inst  = (V_before - V_first_rest_sample) / I_before
          R_relax = (V_before - V_end_of_rest)      / I_before
        R_inst is the fast part of the loss (ohmic + part of charge transfer).
        R_relax includes the slow diffusion part. This shows the overpotential
        at the END of the charge step, not its average, so it is not directly
        comparable with k.

ACCEPTANCE RULE (fixed 17 Dec 2026, before running on the full sample)
    Rule 1: median k_ch > 1 and median k_dis > 1.
    Rule 2: median k_E lies within the P1 range of k (10-90 %, read from p1_constants.json).
    Both pass   -> variant B is physically supported (k = extra heat from slow losses).
    k_E > 1.82  -> the real heat is even larger than the thermal fit says; the cell's
                   effective heat capacity then includes its holder; k is reported as
                   an empirical factor, variant B is still used for the temperature.
    k_E < 1.11  -> the extra temperature rise is not explained by extra heat;
                   variant B is questioned (sensor or model problem).

DATA (read-only): same V1 processed files and the same cells/cycles as P1
    (seed 20261217, 24 cells, cycles 10/50/100/200/300) so the results are comparable.
    Needs p1_thermal_calibration.py in the same folder (reuses its thermal model).

HOW TO RUN (VS Code terminal, project .venv active)
    python code/p1b_heat_check.py --selftest     (checks the maths on synthetic data)
    python code/p1b_heat_check.py
OUTPUT  outputs/p1b_heat_check/
    p1b_cycles.csv, p1b_report.txt, p1b_settings.json,
    p1b_k_comparison.png, p1b_kE_vs_kB.png, p1b_relaxation_example.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_thermal_calibration import (CP, DEFAULT_DATA, M_KG, NOMINAL_AH,  # noqa: E402
                                    RTH_GRID, SOURCE_BATCHES, fit_cycle, select_cells,
                                    simulate_basis)

U_REF = 3.3                    # V, typical LFP plateau (assumption, used only for the small Q_net correction)
K_RANGE_P1 = (1.11, 1.82)      # replaced at run time by the 10-90 % of k in p1_constants.json
REST_MIN_S = 50.0              # a rest shorter than this is not used for relaxation (2018 batch: ~10 s)
I_ZERO_A = 0.011               # |I| below 0.01 C (= 0.011 A) counts as "no current"
TRAPZ = getattr(np, "trapezoid", None) or np.trapz   # numpy >= 2 renamed trapz
OUT = Path(__file__).resolve().parent.parent / "outputs" / "p1b_heat_check"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


# ------------------------------------------------------------ check 1: phase-wise k
def fit_phase_k(t_s, i_a, temp, r_int):
    """Like P1 variant B, but with separate heat factors for charging and discharging.
    The model is linear in the heat input, so the heat curve is split into a
    charge part and a discharge part (same R_th, same T_amb)."""
    best = None
    i_ch = np.where(i_a > 0, i_a, 0.0)
    i_dis = np.where(i_a < 0, i_a, 0.0)
    for r_th in RTH_GRID:
        a, b, c_ch = simulate_basis(t_s, i_ch, r_int, r_th)
        _, _, c_dis = simulate_basis(t_s, i_dis, r_int, r_th)
        X = np.column_stack([b, c_ch, c_dis])
        y = temp - temp[0] * a
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rmse = float(np.sqrt(np.mean((X @ coef - y) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = dict(r_th=float(r_th), t_amb=float(coef[0]), k_ch=float(coef[1]),
                        k_dis=float(coef[2]), rmse=rmse)
    return best


# ------------------------------------------------------------ check 2: energy balance
def energy_k(t_s, i_a, v, r_int, u_ref=U_REF):
    """Heat from the cycle's energy balance divided by the heat the pulse resistance predicts."""
    e_net = float(TRAPZ(v * i_a, t_s))          # J; charge counted positive
    q_net = float(TRAPZ(i_a, t_s))              # A*s; charge left in the cell after the cycle
    heat_irr = e_net - q_net * u_ref               # J
    joule_pulse = float(TRAPZ(i_a ** 2 * r_int, t_s))
    return dict(heat_irr_J=heat_irr, joule_pulse_J=joule_pulse, q_net_As=q_net,
                k_E=heat_irr / joule_pulse,
                k_E_sens=abs(q_net) * 0.1 / joule_pulse)   # change of k_E if U_ref is off by 0.1 V


# ------------------------------------------------------------ check 3: relaxation
def relaxation(t_s, i_a, v):
    """First rest (>= 6 samples without current) that directly follows charging."""
    z = np.abs(i_a) < I_ZERO_A
    for i in range(1, len(i_a) - 6):
        if z[i:i + 6].all() and i_a[i - 1] > 1.0:
            j = i
            while j < len(i_a) and z[j]:
                j += 1
            rest = t_s[j - 1] - t_s[i]
            if rest < REST_MIN_S:
                return None
            ib, vb = i_a[i - 1], v[i - 1]
            # v1.1 (17 Dec 2026): the LAST sample of the rest is an artefact in the Severson
            # data (voltage dips ~70 mV with I = 0, just before the 1C step starts; checked on
            # 3 cells). Drop trailing samples that fall more than 20 mV below the previous one.
            end = j - 1
            while end > i + 1 and v[end - 1] - v[end] > 0.02:
                end -= 1
            return dict(rest_s=float(t_s[end] - t_s[i]), I_before_A=float(ib),
                        R_inst=float((vb - v[i]) / ib), R_relax=float((vb - v[end]) / ib),
                        curve=(t_s[i - 1:end + 1] - t_s[i], v[i - 1:end + 1]))
    return None


# ------------------------------------------------------------ self-test on synthetic data
def selftest():
    print("SELFTEST (synthetic cycle with known answers)")
    rng = np.random.default_rng(0)
    t = np.arange(0, 3600, 5.0)
    i = np.where(t < 900, 5.0, np.where(t < 1200, 0.0, np.where(t < 2100, -4.4, 0.0)))
    r_int, r_th = 0.017, 12.0
    # phase-wise k: true k_ch = 1.3, k_dis = 1.6
    a, b, c_ch = simulate_basis(t, np.where(i > 0, i, 0), r_int, r_th)
    _, _, c_dis = simulate_basis(t, np.where(i < 0, i, 0), r_int, r_th)
    temp = 30 * a + 30 * b + 1.3 * c_ch + 1.6 * c_dis + rng.normal(0, 0.05, len(t))
    f = fit_phase_k(t, i, temp, r_int)
    print(f"  phase k: true 1.30/1.60 -> fitted {f['k_ch']:.2f}/{f['k_dis']:.2f}, R_th {f['r_th']:.1f} (true 12)")
    assert abs(f["k_ch"] - 1.3) < 0.1 and abs(f["k_dis"] - 1.6) < 0.1
    # energy balance: V = U_ocv + 1.5 * R_int * I  ->  k_E must be 1.5 (charge balanced)
    i2 = np.where(t < 900, 4.4, np.where(t < 1200, 0.0, np.where(t < 2100, -4.4, 0.0)))
    v = U_REF + 1.5 * r_int * i2
    e = energy_k(t, i2, v, r_int)
    print(f"  energy k: true 1.50 -> {e['k_E']:.3f}")
    assert abs(e["k_E"] - 1.5) < 0.02
    # relaxation: instant jump 2*R_int*I, total 3*R_int*I
    i3 = np.where(t < 600, 5.0, 0.0)
    v3 = np.where(t < 600, 3.5, 3.5 - 5.0 * r_int * (2 + 1 - np.exp(-(t - 600) / 30)))
    k_art = np.searchsorted(t, 1195)          # artefact: dip of 70 mV in the last rest sample
    i3[k_art + 1:] = 1.1; v3 = v3.copy(); v3[k_art] -= 0.07
    r = relaxation(t, i3, v3)
    print(f"  relaxation: true R_inst {2*r_int*1000:.0f} mOhm, R_relax {3*r_int*1000:.0f} mOhm -> "
          f"{r['R_inst']*1000:.1f} / {r['R_relax']*1000:.1f} mOhm")
    assert abs(r["R_inst"] - 2 * r_int) < 1e-3 and abs(r["R_relax"] - 3 * r_int) < 1e-3
    print("SELFTEST PASSED")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--cycles", type=int, nargs="+", default=[10, 50, 100, 200, 300])
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--batches", nargs="+", default=SOURCE_BATCHES)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    global K_RANGE_P1
    cfile = Path(__file__).resolve().parent.parent / "outputs" / "p1_thermal" / "p1_constants.json"
    if not cfile.exists():
        sys.exit(f"ERROR: {cfile} not found - run p1_thermal_calibration.py first")
    const = json.loads(cfile.read_text())
    K_RANGE_P1 = (round(const["k_p10"], 2), round(const["k_p90"], 2))

    d = args.data_dir
    for p in [d / "cells", d / "s2c1c_thermal_features.csv"]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")
    therm = pd.read_csv(d / "s2c1c_thermal_features.csv", usecols=["output_id", "cycle", "temp_valid"])
    valid = set(map(tuple, therm[therm.temp_valid == 1][["output_id", "cycle"]].values))
    _, chosen = select_cells(d, args.batches, args.cells, args.seed)   # same draw as P1
    log(f"P1b heat check - batches {args.batches}, cells {len(chosen)} (seed {args.seed}, same as P1); cycles {args.cycles}")
    log(f"m*cp = {M_KG*CP:.1f} J/K; U_ref = {U_REF} V; P1 k range = {K_RANGE_P1}")

    rows, relax_example = [], None
    for cid in chosen:
        z = np.load(d / "cells" / f"{cid}.npz")
        batch = json.loads(str(z["meta_json"])).get("source", "?")[:10]
        cyc = z["summary_cycle"]
        for want in args.cycles:
            hit = np.where(cyc == want)[0]
            if len(hit) == 0 or (cid, want) not in valid or bool(z["after_eol"][hit[0]]):
                continue
            idx = hit[0]

            def seg(name):
                o = z[name + "_offsets"]
                return z[name][o[idx]:o[idx + 1]].astype(float)
            t_s, i_a, v, temp = seg("raw_t") * 60, seg("raw_I") * NOMINAL_AH, seg("raw_V"), seg("raw_T")
            r_int = float(z["summary_IR"][idx])
            if len(t_s) < 100 or not np.isfinite(r_int) or r_int <= 0 or np.any(np.diff(t_s) > 120):
                continue
            fb = fit_cycle(t_s, i_a, temp, r_int, free_k=True)      # P1 variant B, for comparison
            fp = fit_phase_k(t_s, i_a, temp, r_int)
            en = energy_k(t_s, i_a, v, r_int)
            rx = relaxation(t_s, i_a, v)
            rows.append(dict(cell=cid, batch=batch, cycle=want, R_int=r_int,
                             k_B=fb["k"], R_th_B=fb["r_th"], rmse_B=fb["rmse"],
                             k_ch=fp["k_ch"], k_dis=fp["k_dis"], R_th_phase=fp["r_th"], rmse_phase=fp["rmse"],
                             heat_irr_J=en["heat_irr_J"], joule_pulse_J=en["joule_pulse_J"],
                             q_net_As=en["q_net_As"], k_E=en["k_E"], k_E_sens_0p1V=en["k_E_sens"],
                             C_eff_JK=en["k_E"] * M_KG * CP / fb["k"] if fb["k"] > 0 else np.nan,
                             rest_s=rx["rest_s"] if rx else np.nan,
                             R_inst_ratio=rx["R_inst"] / r_int if rx else np.nan,
                             R_relax_ratio=rx["R_relax"] / r_int if rx else np.nan))
            if rx and relax_example is None and want == 100:
                relax_example = (cid, want, r_int, rx)
    if not rows:
        sys.exit("ERROR: no cycle could be analysed - check the data directory.")
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "p1b_cycles.csv", index=False)

    def q(s):
        return s.quantile([.1, .5, .9]).round(2).tolist()
    log(f"\nanalysed: {len(df)} cycles from {df.cell.nunique()} cells")
    log(f"(1) phase-wise heat factor  10/50/90 %:  k_ch {q(df.k_ch)}   k_dis {q(df.k_dis)}")
    log(f"    (P1 variant B in the same cycles: k {q(df.k_B)})")
    log(f"(2) energy balance          10/50/90 %:  k_E {q(df.k_E)}")
    log(f"    heat per cycle [J]: measured {q(df.heat_irr_J)}  vs  pulse-resistance heat {q(df.joule_pulse_J)}")
    log(f"    uncertainty of k_E if U_ref is off by 0.1 V (median): {df.k_E_sens_0p1V.median():.3f}")
    log(f"    implied effective heat capacity C_eff = k_E/k_B * m*cp  [J/K]: {q(df.C_eff_JK)} "
        f"(cell alone {M_KG*CP:.1f})")
    r = df.dropna(subset=["R_inst_ratio"])
    log(f"(3) relaxation after fast charge ({len(r)} cycles with rest >= {REST_MIN_S:.0f} s):")
    log(f"    R_inst/R_pulse {q(r.R_inst_ratio)}   R_relax/R_pulse {q(r.R_relax_ratio)}   rest [s] {q(r.rest_s)}")
    log("\nper batch (medians):")
    log(df.groupby("batch")[["k_B", "k_ch", "k_dis", "k_E", "R_relax_ratio"]].median().round(2).to_string())

    rule1 = df.k_ch.median() > 1 and df.k_dis.median() > 1
    kE = df.k_E.median()
    rule2 = K_RANGE_P1[0] <= kE <= K_RANGE_P1[1]
    log(f"\nRule 1 (both phase-wise k > 1): {'PASS' if rule1 else 'FAIL'}")
    log(f"Rule 2 (median k_E = {kE:.2f} within {K_RANGE_P1}): {'PASS' if rule2 else 'FAIL'}")
    if rule1 and rule2:
        log("=> variant B physically supported.")
    elif kE > K_RANGE_P1[1]:
        log("=> real heat is larger than the thermal fit; k is an empirical factor, variant B kept for temperature.")
    else:
        log("=> extra temperature rise NOT explained by extra heat; variant B questioned.")

    # ------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        data = [df.k_B, df.k_ch, df.k_dis, df.k_E]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks([1, 2, 3, 4], ["k (P1, B)", "k charge", "k discharge", "k_E energy"])
        ax.axhspan(*K_RANGE_P1, color="tab:green", alpha=0.15, label="P1 range of k (10-90 %)")
        ax.axhline(1, color="k", lw=0.8, ls=":", label="k = 1 (pulse resistance only)")
        ax.set_ylabel("heat factor [-]"); ax.legend(fontsize=8)
        ax.set_title("P1b: heat factor from temperature vs energy balance")
        fig.tight_layout(); fig.savefig(OUT / "p1b_k_comparison.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 5))
        for b, g in df.groupby("batch"):
            ax.scatter(g.k_B, g.k_E, s=12, label=b)
        lim = [0, max(df.k_B.max(), df.k_E.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=0.8, label="k_E = k (temperature)")
        ax.set_xlabel("k from temperature fit (P1 variant B)"); ax.set_ylabel("k_E from energy balance")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "p1b_kE_vs_kB.png", dpi=150); plt.close(fig)

        if relax_example:
            cid, cy, r_int, rx = relax_example
            tt, vv = rx["curve"]
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(tt, vv, ".-", ms=3)
            ax.set_xlabel("time after charge current stops [s]"); ax.set_ylabel("voltage [V]")
            ax.set_title(f"{cid}, cycle {cy}: R_inst = {rx['R_inst']*1000:.1f} mOhm, "
                         f"R_relax = {rx['R_relax']*1000:.1f} mOhm, R_pulse = {r_int*1000:.1f} mOhm", fontsize=9)
            fig.tight_layout(); fig.savefig(OUT / "p1b_relaxation_example.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")

    (OUT / "p1b_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "p1b_settings.json").write_text(json.dumps(dict(vars(args), data_dir=str(d), U_REF=U_REF,
                                                           K_RANGE_P1=K_RANGE_P1, REST_MIN_S=REST_MIN_S), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
