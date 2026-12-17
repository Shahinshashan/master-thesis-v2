"""
p1c_hust_severity.py  -  Thesis V2, physics steps P1-P4 applied to the 77 HUST protocols

PURPOSE (engineering meaning)
    For every HUST discharge protocol we compute, from the PROTOCOL ALONE
    (no HUST measurement is read):
      P1  cell temperature during each discharge stage (thermal model, variant B
          as calibrated on Severson in P1/P1b)
      P2  ageing speed of each stage, Wang et al. (2011), Table 3:
              k_W(C, T) = B(C) * exp[(-31700 + 370.3*C) / (R*T)]
      P3  stage severity relative to the Severson reference (4C full discharge):
              sigma_i = [ mean k_W(C_i, T(t)) / mean k_W(4, T_ref(t)) ]^(1/0.55)
      P4  severity of the whole protocol (share of charge moved per stage):
              sigma_cell = 0.4*sigma_1 + 0.2*sigma_2 + 0.2*sigma_3 + 0.2*sigma_4
    sigma_cell = 1: ages per Ah like the reference; > 1 faster; < 1 slower.

    The same calculation is repeated with changed inputs (sensitivity), to show
    how much the result depends on the uncertain temperature model:
      base        k, R_th = P1 variant B medians        (read from p1_constants.json)
      k_low/high  k = P1 10 / 90 % values
      Rth_low/high R_th x 0.7 / x 1.3                     (other lab, other holder)
      P1_off      cell temperature = chamber 30 degC everywhere (no thermal model)

CYCLE PROFILE (Ma et al. 2022, Methods; SI Fig. S2)  [F] unless marked
    charge   5C 0->80 % SOC, 1C 80 % SOC -> 3.6 V, CV to C/20
             [A] modelled as 1C 80->100 % SOC; the CV taper (low current) is neglected
    discharge C1 100->60 %, C2 60->40 %, C3 40->20 %, C4 = 1C 20 % -> 2 V
             [A] C4 modelled as 20 -> 0 % SOC
    rest     30 s between any two steps [F]
    chamber  30 degC [F]
    Reference cycle: same charge and rests, then 4C from 100 to 0 % SOC
    (Severson discharge). Each cycle is repeated 10 times so the temperature
    reaches its repeating (periodic) state; the last cycle is used.

CONSTANTS (stated explicitly)
    m*cp = 0.039 kg * 1127 J/(kg K) = 43.95 J/K     (datasheet; Bryden et al. 2018)
    R_int = median Severson IR over the P1 cycles (2017 batches; p1_constants.json) [A: no ageing]
    B(C) linearly interpolated between Wang's C/2, 2C, 6C, 10C values [A]
    z = 0.55, R = 8.314 J/(mol K)

DATA  hust_cell_protocols.csv (from Ma 2022 SI Table S1; contains NO cycle life)

HOW TO RUN (VS Code terminal, project .venv active)
    python code/p1c_hust_severity.py --selftest
    python code/p1c_hust_severity.py --protocols "D:\\Master's Thesis\\Thesis_V2\\target_hust\\hust_cell_protocols.csv"
OUTPUT  outputs/p1c_hust_severity/
    p1c_sigma.csv, p1c_report.txt, p1c_settings.json,
    p1c_sigma_by_protocol.png, p1c_sensitivity.png, p1c_temperature_examples.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M_CP = 0.039 * 1127.0          # J/K
Q_NOM = 1.1                    # Ah; 1C = 1.1 A
R_INT = 0.0168                 # Ohm
T_CHAMBER = 30.0               # degC
REST_S = 30.0                  # s
Z = 0.55
R_GAS = 8.314
WANG_C = np.array([0.5, 2.0, 6.0, 10.0])
WANG_B = np.array([31630.0, 21681.0, 12934.0, 15512.0])
W_STAGE = np.array([0.4, 0.2, 0.2, 0.2])
DT = 1.0                       # s, time step of the simulation
N_CYCLES = 10
VARIANTS = {                   # name: (k, R_th)
    "base": (1.45, 10.88),
    "k_low": (1.11, 10.88),
    "k_high": (1.82, 10.88),
    "Rth_low": (1.45, 10.88 * 0.7),
    "Rth_high": (1.45, 10.88 * 1.3),
    "P1_off": (None, None),
}
CONSTANTS_FILE = Path(__file__).resolve().parent.parent / "outputs" / "p1_thermal" / "p1_constants.json"
DEFAULT_PROT = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\hust_cell_protocols.csv")
OUT = Path(__file__).resolve().parent.parent / "outputs" / "p1c_hust_severity"
report = []


def load_constants(path=None):
    """Read k, R_th, R_int (P1 variant B medians, 2017 batches) from p1_constants.json and
    rebuild the run list. Changes the module values used by all functions below."""
    global R_INT, VARIANTS, K_BASE, RTH_BASE
    path = Path(path or CONSTANTS_FILE)
    if not path.exists():
        sys.exit(f"ERROR: {path} not found - run p1_thermal_calibration.py first")
    c = json.loads(path.read_text())
    R_INT, K_BASE, RTH_BASE = c["R_int"], c["k"], c["R_th"]
    VARIANTS = {
        "base": (K_BASE, RTH_BASE),
        "k_low": (c["k_p10"], RTH_BASE),
        "k_high": (c["k_p90"], RTH_BASE),
        "Rth_low": (K_BASE, RTH_BASE * 0.7),
        "Rth_high": (K_BASE, RTH_BASE * 1.3),
        "P1_off": (None, None),
    }
    return c


K_BASE, RTH_BASE = 1.45, 10.88     # defaults for the self-test only; main() reads p1_constants.json


def log(s=""):
    print(s)
    report.append(str(s))


# ------------------------------------------------------------ P2: Wang ageing speed
def wang_k(c_rate, t_degc):
    """Wang 2011 Table 3 ageing-speed term (without Ah^z). T in degC -> K."""
    b = np.interp(c_rate, WANG_C, WANG_B)
    return b * np.exp((-31700.0 + 370.3 * c_rate) / (R_GAS * (np.asarray(t_degc) + 273.15)))


# ------------------------------------------------------------ cycle profile
def cycle_steps(discharge):
    """List of (label, C-rate with sign, duration s). discharge = list of (label, C, SOC share)."""
    steps = [("ch_5C", 5.0, 0.8 * 3600 / 5.0), ("rest", 0.0, REST_S),
             ("ch_1C", 1.0, 0.2 * 3600 / 1.0), ("rest", 0.0, REST_S)]
    for label, c, share in discharge:
        steps += [(label, -c, share * 3600 / c), ("rest", 0.0, REST_S)]
    return steps


def hust_discharge(c1, c2, c3, c4):
    return [("D1", c1, 0.4), ("D2", c2, 0.2), ("D3", c3, 0.2), ("D4", c4, 0.2)]


REF_DISCHARGE = [("REF", 4.0, 1.0)]


# ------------------------------------------------------------ P1: temperature
def simulate(steps, k, r_th):
    """Exact solution of m*cp*dT/dt = k*I^2*R_int - (T - T_amb)/R_th, stepped every DT seconds,
    repeated N_CYCLES times; returns time, label and temperature of the LAST cycle."""
    labels, temps, times = [], [], []
    temp = T_CHAMBER
    if k is None:                                   # P1 switched off
        for lab, c, dur in steps:
            n = max(int(round(dur / DT)), 1)
            labels += [lab] * n
            temps += [T_CHAMBER] * n
        return np.arange(len(temps)) * DT, np.array(labels), np.array(temps)
    tau = M_CP * r_th
    al = np.exp(-DT / tau)
    for cyc in range(N_CYCLES):
        last = cyc == N_CYCLES - 1
        for lab, c, dur in steps:
            t_ss = T_CHAMBER + k * (c * Q_NOM) ** 2 * R_INT * r_th   # steady temperature at this current
            for _ in range(max(int(round(dur / DT)), 1)):
                temp = t_ss + (temp - t_ss) * al
                if last:
                    labels.append(lab)
                    temps.append(temp)
    return np.arange(len(temps)) * DT, np.array(labels), np.array(temps)


# ------------------------------------------------------------ P3/P4: severity
def reference_speed(k, r_th):
    _, lab, temp = simulate(cycle_steps(REF_DISCHARGE), k, r_th)
    m = lab == "REF"
    return float(np.mean(wang_k(4.0, temp[m]))), float(np.mean(temp[m]))


def protocol_severity(c, k, r_th, k_ref):
    """c = (C1, C2, C3, C4). Returns stage mean temperatures, stage sigmas and sigma_cell."""
    _, lab, temp = simulate(cycle_steps(hust_discharge(*c)), k, r_th)
    t_stage, sig = [], []
    for i, ci in enumerate(c):
        m = lab == f"D{i + 1}"
        t_stage.append(float(temp[m].mean()))
        sig.append((float(np.mean(wang_k(ci, temp[m]))) / k_ref) ** (1 / Z))
    return np.array(t_stage), np.array(sig), float(W_STAGE @ np.array(sig))


# ------------------------------------------------------------ self-test
def selftest():
    print("SELFTEST")
    # 1) P1 off: a 4-4-4-4 protocol is the reference except for 3 extra 30 s rests -> sigma = 1 exactly
    kr, _ = reference_speed(None, None)
    _, s, sc = protocol_severity((4, 4, 4, 4), None, None, kr)
    print(f"  P1 off, 4-4-4-4C: sigma_cell = {sc:.4f} (expected 1.0000)")
    assert abs(sc - 1) < 1e-9
    # 2) P1 on: 4-4-4-4C differs from the reference only by short rests -> sigma close to 1
    kr, tref = reference_speed(1.45, 10.88)
    _, s, sc = protocol_severity((4, 4, 4, 4), 1.45, 10.88, kr)
    print(f"  P1 on,  4-4-4-4C: sigma_cell = {sc:.3f} (expected about 1; reference mean T {tref:.1f} degC)")
    assert abs(sc - 1) < 0.05
    # 3) steady state of the thermal model: constant current long enough -> T = T_amb + k I^2 R R_th
    _, lab, temp = simulate([("x", -2.0, 4000.0)], 1.45, 10.88)
    exp_t = T_CHAMBER + 1.45 * (2.2 ** 2) * R_INT * 10.88
    print(f"  steady T at 2C: {temp[-1]:.3f} degC (expected {exp_t:.3f})")
    assert abs(temp[-1] - exp_t) < 0.01
    # 4) Wang term at the table points
    print("  Wang B at 0.5/2/6/10C reproduced:", np.allclose(np.interp(WANG_C, WANG_C, WANG_B), WANG_B))
    print("SELFTEST PASSED")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", type=Path, default=DEFAULT_PROT)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.protocols.exists():
        sys.exit(f"ERROR: not found: {args.protocols}")
    const = load_constants()
    prot = pd.read_csv(args.protocols)
    cols = ["C1_100-60pct_C", "C2_60-40pct_C", "C3_40-20pct_C", "C4_20pct-2V_C"]
    if any(c not in prot.columns for c in cols) or len(prot) != 77:
        sys.exit("ERROR: protocol table does not have the expected 77 rows / C1-C4 columns")
    log(f"P1c - HUST severity from protocols only; {len(prot)} protocols")
    log(f"P1 constants from p1_constants.json (batches {const['batches']}): k {K_BASE:.3f}, "
        f"k 10-90 % {const['k_p10']:.2f}-{const['k_p90']:.2f}, R_th {RTH_BASE:.2f} K/W")
    log(f"constants: m*cp {M_CP:.2f} J/K, R_int {R_INT:.5f} Ohm, T_chamber {T_CHAMBER} degC, rest {REST_S} s, z {Z}")

    out = prot[["protocol", "channel_file"] + cols].copy()
    for name, (k, r_th) in VARIANTS.items():
        k_ref, t_ref = reference_speed(k, r_th)
        log(f"variant {name:8s}: k = {k}, R_th = {r_th if r_th is None else round(r_th, 2)} K/W, "
            f"reference (4C) mean cell T = {t_ref:.2f} degC")
        sig_cell, t_all, s_all = [], [], []
        for _, row in prot.iterrows():
            t_st, s_st, sc = protocol_severity(tuple(float(row[c]) for c in cols), k, r_th, k_ref)
            sig_cell.append(sc); t_all.append(t_st); s_all.append(s_st)
        out[f"sigma_cell_{name}"] = sig_cell
        if name == "base":
            t_all, s_all = np.array(t_all), np.array(s_all)
            for i in range(4):
                out[f"T_D{i + 1}_degC"] = t_all[:, i]
                out[f"sigma_D{i + 1}"] = s_all[:, i]
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "p1c_sigma.csv", index=False)

    b = out.sigma_cell_base
    log(f"\nbase: sigma_cell min / median / max = {b.min():.3f} / {b.median():.3f} / {b.max():.3f}")
    log(f"base: stage temperatures [degC] min / max: "
        + ", ".join(f"D{i+1} {out[f'T_D{i+1}_degC'].min():.1f}-{out[f'T_D{i+1}_degC'].max():.1f}" for i in range(4)))
    log("\nsensitivity vs base  (median |change| %, max |change| %, Spearman rank correlation)")
    for name in VARIANTS:
        if name == "base":
            continue
        v = out[f"sigma_cell_{name}"]
        ch = (v / b - 1).abs() * 100
        rho = v.rank().corr(b.rank())          # Spearman = correlation of ranks (no scipy needed)
        log(f"  {name:8s}: {ch.median():5.1f} %  {ch.max():5.1f} %  rho = {rho:.3f}")

    # ------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        o = out.sort_values("sigma_cell_base").reset_index(drop=True)
        sens = o[[f"sigma_cell_{n}" for n in VARIANTS if n not in ("base", "P1_off")]]
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(o))
        ax.fill_between(x, sens.min(axis=1), sens.max(axis=1), color="tab:blue", alpha=0.2,
                        label="range k 10-90 %, R_th +-30 %")
        ax.plot(x, o.sigma_cell_base, "o-", ms=3, color="tab:blue", label="base (variant B)")
        ax.plot(x, o.sigma_cell_P1_off, "x", ms=4, color="tab:orange", label="P1 off (30 degC)")
        ax.axhline(1, color="k", lw=0.8, ls=":")
        ax.set_xlabel("HUST protocol, sorted by base sigma_cell"); ax.set_ylabel("sigma_cell [-]")
        ax.set_title("P1c: severity of the 77 HUST discharge protocols relative to Severson (4C)")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "p1c_sigma_by_protocol.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 5))
        for n, mk in [("P1_off", "x"), ("k_low", "."), ("k_high", "."), ("Rth_low", "+"), ("Rth_high", "+")]:
            ax.scatter(out.sigma_cell_base, out[f"sigma_cell_{n}"], s=14, marker=mk, label=n)
        lim = [out.filter(like="sigma_cell").min().min() * 0.95, out.filter(like="sigma_cell").max().max() * 1.05]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("sigma_cell, base"); ax.set_ylabel("sigma_cell, variant"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "p1c_sensitivity.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        lo, hi = o.iloc[0], o.iloc[-1]
        for row, name in [(lo, "lowest sigma"), (hi, "highest sigma")]:
            c = tuple(float(row[cc]) for cc in cols)
            t, _, temp = simulate(cycle_steps(hust_discharge(*c)), K_BASE, RTH_BASE)
            ax.plot(t / 60, temp, label=f"{name}: {'-'.join(f'{v:g}' for v in c)}C")
        t, _, temp = simulate(cycle_steps(REF_DISCHARGE), K_BASE, RTH_BASE)
        ax.plot(t / 60, temp, "k--", label="reference: 4C discharge")
        ax.set_xlabel("time in cycle [min]"); ax.set_ylabel("modelled cell T [degC]"); ax.legend(fontsize=8)
        ax.set_title("P1c: modelled cell temperature over one cycle (base)")
        fig.tight_layout(); fig.savefig(OUT / "p1c_temperature_examples.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")

    (OUT / "p1c_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "p1c_settings.json").write_text(json.dumps(dict(
        protocols=str(args.protocols), M_CP=M_CP, R_INT=R_INT, T_CHAMBER=T_CHAMBER, REST_S=REST_S, Z=Z,
        WANG_C=WANG_C.tolist(), WANG_B=WANG_B.tolist(), W_STAGE=W_STAGE.tolist(), DT=DT, N_CYCLES=N_CYCLES,
        VARIANTS={k: list(v) for k, v in VARIANTS.items()}), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
