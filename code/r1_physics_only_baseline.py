"""
r1_physics_only_baseline.py  -  Thesis V2, route R1: physics-only prediction for the 77 HUST cells

PURPOSE (engineering meaning)
    How good is the physics ON ITS OWN, without any machine learning and
    without any HUST measurement? We use Wang et al. (2011), Table 3, in its
    ABSOLUTE form (literature constants, no fitting) to predict the capacity
    curve and the cycle life of every HUST protocol. This is the "physics only"
    reference that every NN / TL model is later compared with.

    Wang Table 3 [1]:   Q_loss[%] = B(C) * exp[(-31700 + 370.3*C)/(R*T)] * Ah^0.55
                        Ah = cycle number x DOD x 2      (2 Ah = Wang's full cell capacity)

    Multi-stage HUST discharge (same rule as P3/P4, equal-loss throughput summation):
        k_i    = mean over stage i of  B(C_i)*exp[(-31700+370.3*C_i)/(R*T(t))]   (T from P1)
        k_eff  = [ sum_i w_i * k_i^(1/z) ]^z ,  w = 0.4/0.2/0.2/0.2
        Q_loss(N) = k_eff * (N * DOD * 2)^z ,  DOD = 1.0 (100 % SOC -> 2 V)
        Q(N)/Q_nom = 1 - Q_loss(N)/100 ;  end of life (EOL) when Q/Q_nom = 0.80 (decision D2)
        N_EOL = (20 / k_eff)^(1/z) / 2

ASSUMPTIONS (stated explicitly)
    [A] Ageing per equivalent full cycle transfers from Wang's 2 Ah 26650 cell to the
        1.1 Ah 18650 cell (Ah scaled by 2/1.1 through the "x 2" in Wang's Ah definition).
    [A] Initial capacity = nominal 1.1 Ah.
    [A] Wang's cells were charged at C/2 or 2C [1]; HUST charges at 5C. Fast-charge
        damage is therefore NOT in this model -> R1 is expected to be optimistic.
    [A] B(C) linearly interpolated between Wang's C/2, 2C, 6C, 10C values.
    Temperature: P1 variant B (base) and, as ablation, P1 off (30 degC).

    The predictions are written now, BEFORE any HUST capacity data is opened, and are
    only compared with HUST data in the evaluation after the pre-registration.

HOW TO RUN (needs p1c_hust_severity.py in the same folder)
    python code/r1_physics_only_baseline.py --selftest
    python code/r1_physics_only_baseline.py
OUTPUT  outputs/r1_physics_only/
    r1_predictions.csv (EOL cycle per protocol), r1_curves.csv (Q/Q_nom every 50 cycles),
    r1_report.txt, r1_settings.json, r1_curves.png, r1_eol_by_protocol.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1c_hust_severity as p1c  # noqa: E402
from p1c_hust_severity import (DEFAULT_PROT, W_STAGE, Z, cycle_steps,  # noqa: E402
                               hust_discharge, simulate, wang_k)

DOD = 1.0
WANG_FULL_AH = 2.0          # "Ah = cycle number x DOD x 2" (Wang Table 3)
EOL_LOSS = 20.0             # % (EOL = 80 % of nominal, decision D2)
N_MAX = 20000
VARIANTS = {"base": (1.45, 10.88), "P1_off": (None, None)}   # base replaced from p1_constants.json in main()
OUT = Path(__file__).resolve().parent.parent / "outputs" / "r1_physics_only"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def k_eff_protocol(c, k, r_th):
    """Equal-loss combination of the four stage ageing speeds (same rule as P3/P4)."""
    _, lab, temp = simulate(cycle_steps(hust_discharge(*c)), k, r_th)
    k_st = np.array([np.mean(wang_k(ci, temp[lab == f"D{i + 1}"])) for i, ci in enumerate(c)])
    return float((W_STAGE @ k_st ** (1 / Z)) ** Z), k_st


def q_curve(k_eff, n):
    return 1.0 - k_eff * (n * DOD * WANG_FULL_AH) ** Z / 100.0


def n_eol(k_eff):
    return (EOL_LOSS / k_eff) ** (1 / Z) / (DOD * WANG_FULL_AH)


def selftest():
    print("SELFTEST")
    # single-stage protocol: k_eff must equal the stage k
    _, lab, temp = simulate(cycle_steps(hust_discharge(3, 3, 3, 3)), None, None)
    ke, ks = k_eff_protocol((3, 3, 3, 3), None, None)
    print(f"  equal stages: k_eff {ke:.5f} vs stage k {ks[0]:.5f}")
    assert abs(ke - ks[0]) / ks[0] < 1e-9
    # EOL formula consistent with the curve
    ne = n_eol(ke)
    print(f"  Q/Q_nom at N_EOL = {q_curve(ke, ne):.6f} (expected 0.800000)")
    assert abs(q_curve(ke, ne) - 0.8) < 1e-9
    # Wang check at a Table-1-like point: C/2, 25 degC, Ah 2000 -> Q_loss
    ql = wang_k(0.5, 25.0) * 2000 ** Z
    print(f"  Wang C/2, 25 degC, 2000 Ah: Q_loss = {ql:.2f} %  (plausibility only)")
    print("SELFTEST PASSED")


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
    p1c.load_constants()
    VARIANTS["base"] = (p1c.K_BASE, p1c.RTH_BASE)
    prot = pd.read_csv(args.protocols)
    cols = ["C1_100-60pct_C", "C2_60-40pct_C", "C3_40-20pct_C", "C4_20pct-2V_C"]
    if any(c not in prot.columns for c in cols) or len(prot) != 77:
        sys.exit("ERROR: protocol table does not have the expected 77 rows / C1-C4 columns")
    log(f"R1 physics-only (Wang 2011 absolute) - {len(prot)} HUST protocols; no HUST measurement read")
    log(f"P1 constants: k {p1c.K_BASE:.3f}, R_th {p1c.RTH_BASE:.2f} K/W, R_int {p1c.R_INT:.5f} Ohm")
    log(f"Ah = N x DOD({DOD}) x {WANG_FULL_AH}; EOL at {EOL_LOSS} % loss; z = {Z}")

    pred = prot[["protocol", "channel_file"] + cols].copy()
    grid = np.arange(0, 10001, 50)
    curves = []
    for name, (k, r_th) in VARIANTS.items():
        ke = [k_eff_protocol(tuple(float(r[c]) for c in cols), k, r_th)[0] for _, r in prot.iterrows()]
        pred[f"k_eff_{name}"] = ke
        pred[f"N_EOL_{name}"] = [n_eol(x) for x in ke]
        for p, x in zip(prot.protocol, ke):
            curves.append(pd.DataFrame({"protocol": p, "variant": name, "cycle": grid, "Q_rel": q_curve(x, grid)}))
        e = pred[f"N_EOL_{name}"]
        log(f"{name:7s}: predicted EOL cycles min / median / max = {e.min():.0f} / {e.median():.0f} / {e.max():.0f}")
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / "r1_predictions.csv", index=False)
    pd.concat(curves).to_csv(OUT / "r1_curves.csv", index=False)
    rho = pred.N_EOL_base.rank().corr(pred.N_EOL_P1_off.rank())
    log(f"rank agreement of EOL, base vs P1_off (Spearman): {rho:.3f}")
    log("NOTE: Wang cells were charged at C/2 or 2C; fast-charge damage is not in R1 -> expected optimistic.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        o = pred.sort_values("N_EOL_base")
        for p in [o.protocol.iloc[0], o.protocol.iloc[len(o) // 2], o.protocol.iloc[-1]]:
            r = o[o.protocol == p].iloc[0]
            ax.plot(grid, q_curve(r.k_eff_base, grid),
                    label=f"#{p}: {'-'.join(f'{r[c]:g}' for c in cols)}C")
        ax.axhline(0.8, color="k", ls=":", lw=0.8, label="EOL 80 %")
        ax.set_xlabel("cycle"); ax.set_ylabel("Q / Q_nom (predicted)"); ax.set_ylim(0.6, 1.01)
        ax.set_title("R1 physics only (Wang 2011, absolute): shortest, median, longest life", fontsize=10)
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "r1_curves.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(np.arange(len(o)), o.N_EOL_base, "o-", ms=3, label="base (P1 on)")
        ax.plot(np.arange(len(o)), o.N_EOL_P1_off, "x", ms=4, label="P1 off (30 degC)")
        ax.set_xlabel("HUST protocol, sorted by base prediction"); ax.set_ylabel("predicted EOL cycle")
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "r1_eol_by_protocol.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    (OUT / "r1_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "r1_settings.json").write_text(json.dumps(dict(protocols=str(args.protocols), DOD=DOD,
        WANG_FULL_AH=WANG_FULL_AH, EOL_LOSS=EOL_LOSS, Z=Z, VARIANTS={k: list(v) for k, v in VARIANTS.items()}),
        indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
