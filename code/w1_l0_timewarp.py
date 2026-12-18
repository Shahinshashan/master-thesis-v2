"""
w1_l0_timewarp.py  -  Thesis V2: physics-only L0 prediction (time-warp) for all 77 HUST protocols

WHY (engineering meaning)
    At L0 (early design stage) no HUST capacity data may be used.  The physics still gives a full
    predicted capacity curve for every HUST discharge protocol:
        Q_HUST(N) = Q_ref( s * Ah(N) )                                      (pre-registration, sec. 7)
    * Q_ref  : reference curve from R-3 = TW1 master shape over u = Ah / Ah_EOL_ref, level 513 Ah
    * s      : "clock factor" of the protocol = how much faster (s > 1) or slower (s < 1) than the
               reference cells the protocol ages per Ah of throughput
    * Ah(N)  : charge throughput up to cycle N (TW1 definition: cumulative discharge capacity)

    Why Ah(N) is integrated from the prediction itself:
    The measured throughput of a HUST cell is not allowed at L0.  The throughput therefore has to be
    built cycle by cycle from the predicted capacity: every cycle the cell delivers Q_n, which adds
    to Ah, which moves the cell further along the reference curve.  This is the only self-consistent
    way to apply the time-warp without target data; it does not change the method.
        Ah_n = Ah_(n-1) + Q_n ,   Q_n = 1.1 Ah * Q_ref_rel( s * Ah_n / Ah_EOL_ref )
    (Q_n appears on both sides because the TW1 axis includes the current cycle; solved by a few
     fixed-point iterations per cycle.)

VARIANTS (all pre-registered; no HUST data enter any of them)
    W       primary  : s = sigma_cell / sigma_dis_ref            (R-1; sigma_dis_ref = 0.9565, R-3)
    S2      sensitiv.: s = (sigma_cell / sigma_dis_ref) ** b       (b = Severson-fitted slope, SV1, 78 cells)
    W_P1off ablation : s = sigma_cell_P1_off / 1.0                 (P1 off = cell held at 30 degC; the
                       Severson reference at 30 degC then has sigma_dis = 1 by construction [A])
    sigma_cell = Wang severity of the 4-stage HUST discharge (P1-P4, script p1c_hust_severity.py),
    computed from the protocol table only.

OUTPUT (predictions only - no HUST measurement is read)
    outputs/w1_l0/w1_curves.csv      protocol, channel, variant, cycle, Q_pred_ah, Ah_pred
    outputs/w1_l0/w1_eol.csv         per protocol and variant: sigma_cell, s, predicted EOL cycle
    outputs/w1_l0/w1_manifest.json   SHA-256 fingerprints -> predictions frozen before any model run
    outputs/w1_l0/w1_report.txt, w1_curves.png, w1_eol_by_protocol.png
RUN    python code/w1_l0_timewarp.py            (self-test: --selftest)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
P1C = ROOT / "outputs" / "p1c_hust_severity" / "p1c_sigma.csv"
QREF = ROOT / "outputs" / "r3_level" / "r3_qref.csv"
ANCHOR = ROOT / "outputs" / "r3_level" / "r3_anchor.json"
SV1 = ROOT / "outputs" / "sv1_severity_pool78" / "sv1_settings.json"
PROTO = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\hust_cell_protocols.csv")
OUT = ROOT / "outputs" / "w1_l0"
Q_NOM, EOL_REL = 1.1, 0.80
N_MAX = 100000                    # safety stop (cycles); a curve that never reaches EOL is an error
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def make_qref(u, q_rel):
    """Reference curve as a function: Q/Q_nom at stretched position u (0..1)."""
    u, q_rel = np.asarray(u, float), np.asarray(q_rel, float)
    if np.any(np.diff(u) <= 0) or abs(u[0]) > 1e-9 or abs(u[-1] - 1) > 1e-9:
        raise ValueError("Q_ref must be given on an increasing u grid from 0 to 1")
    if abs(q_rel[-1] - EOL_REL) > 1e-6:
        raise ValueError("Q_ref must end at Q/Q_nom = 0.80 (end of life) at u = 1")
    return lambda x: np.interp(x, u, q_rel)


def warp_curve(s, ah_eol_ref, qref, iters=4):
    """Self-consistent predicted curve for clock factor s. Returns cycle, Q (Ah), Ah, EOL cycle."""
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"clock factor s must be positive, got {s}")
    q_list, ah_list, ah = [], [], 0.0
    for n in range(1, N_MAX + 1):
        q = Q_NOM * qref(min(s * ah / ah_eol_ref, 1.0))         # first guess: previous throughput
        for _ in range(iters):                                   # include the current cycle (TW1 axis)
            q = Q_NOM * qref(min(s * (ah + q) / ah_eol_ref, 1.0))
        ah += q
        q_list.append(q); ah_list.append(ah)
        if s * ah >= ah_eol_ref:                                 # reached u = 1, i.e. Q = 0.88 Ah
            # fractional end-of-life cycle by linear interpolation of u between the last two cycles
            u_prev = s * (ah - q) / ah_eol_ref
            u_now = s * ah / ah_eol_ref
            n_eol = (n - 1) + (1 - u_prev) / (u_now - u_prev)
            return np.arange(1, n + 1), np.array(q_list), np.array(ah_list), float(n_eol)
    raise RuntimeError(f"curve did not reach end of life within {N_MAX} cycles (s = {s})")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selftest():
    u = np.linspace(0, 1, 101)
    qrel = 1.0 - 0.2 * u ** 3                                    # starts at 1.0, ends at 0.80
    qref = make_qref(u, qrel)
    c1, q1, a1, n1 = warp_curve(1.0, 500.0, qref)
    c2, q2, a2, n2 = warp_curve(2.0, 500.0, qref)
    # twice the clock factor -> half the throughput to EOL -> about half the cycles
    assert abs(a1[-1] - 500) < 1.2 and abs(a2[-1] - 250) < 1.2, (a1[-1], a2[-1])
    assert 0.48 < n2 / n1 < 0.52, n2 / n1
    # monotone fade, ends at 0.88 Ah
    assert np.all(np.diff(q1) <= 1e-12) and abs(q1[-1] - 0.88) < 0.01
    # throughput axis = cumulative sum of the predicted capacity (TW1 definition)
    assert np.allclose(np.cumsum(q1), a1)
    for bad in (0.0, -1.0, np.nan):
        try:
            warp_curve(bad, 500.0, qref); raise AssertionError("bad s accepted")
        except ValueError:
            pass
    try:
        make_qref(u, qrel + 0.01); raise AssertionError("bad Q_ref accepted")
    except ValueError:
        pass
    print("SELF-TEST PASSED (time-warp scaling, monotone fade, TW1 throughput axis, input checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", type=Path, default=PROTO)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    for f in (P1C, QREF, ANCHOR, SV1, args.protocols):
        if not Path(f).exists():
            sys.exit(f"ERROR: missing input {f}")
    sig = pd.read_csv(P1C)
    need = {"protocol", "channel_file", "sigma_cell_base", "sigma_cell_P1_off"}
    if not need <= set(sig.columns) or len(sig) != 77:
        sys.exit(f"ERROR: {P1C} must have 77 rows and columns {sorted(need)}")
    proto = pd.read_csv(args.protocols)[["protocol", "channel_file", "data_attribute_Ma2022"]]
    sig = sig.merge(proto, on=["protocol", "channel_file"], how="left", validate="one_to_one")
    if sig.data_attribute_Ma2022.isna().any():
        sys.exit("ERROR: protocol / channel mismatch between p1c_sigma.csv and the protocol table")
    q = pd.read_csv(QREF)
    qref = make_qref(q.u, q.Q_over_Qnom)
    anc = json.loads(Path(ANCHOR).read_text())
    ah_eol_ref, sig_ref = float(anc["Ah_EOL_ref"]), float(anc["sigma_dis_ref"])
    b = float(json.loads(Path(SV1).read_text())["slopes"]["S2"])
    log("w1 - physics-only L0 time-warp predictions for the 77 HUST protocols (no HUST data used)")
    log(f"  Q_ref: TW1 master shape, level Ah_EOL_ref = {ah_eol_ref:.1f} Ah (R-3); sigma_dis_ref = {sig_ref:.4f} (R-1)")
    log(f"  S2 exponent b = {b:.3f} (SV1, 78 Severson cells)")
    variants = {
        "W": sig.sigma_cell_base / sig_ref,
        "S2": (sig.sigma_cell_base / sig_ref) ** b,
        "W_P1off": sig.sigma_cell_P1_off / 1.0,
    }
    curves, eol = [], []
    for v, s_all in variants.items():
        for (_, r), s in zip(sig.iterrows(), s_all):
            c, qp, ah, n_eol = warp_curve(float(s), ah_eol_ref, qref)
            curves.append(pd.DataFrame(dict(protocol=r.protocol, channel=r.channel_file, variant=v,
                                            cycle=c, Q_pred_ah=qp, Ah_pred=ah)))
            eol.append(dict(protocol=r.protocol, channel=r.channel_file, data_attribute=r.data_attribute_Ma2022,
                            variant=v, C1=r["C1_100-60pct_C"], C2=r["C2_60-40pct_C"], C3=r["C3_40-20pct_C"],
                            C4=r["C4_20pct-2V_C"], sigma_cell=(r.sigma_cell_P1_off if v == "W_P1off"
                                                               else r.sigma_cell_base),
                            s=float(s), N_EOL_pred=n_eol, Ah_EOL_pred=ah_eol_ref / float(s)))
    curves, eol = pd.concat(curves), pd.DataFrame(eol)
    log("")
    log("predicted end of life (cycles) per variant - min / median / max over the 77 protocols:")
    for v, d in eol.groupby("variant", sort=False):
        log(f"  {v:8s} s {d.s.min():.3f}-{d.s.max():.3f}  ->  N_EOL {d.N_EOL_pred.min():.0f} / "
            f"{d.N_EOL_pred.median():.0f} / {d.N_EOL_pred.max():.0f}  (spread x{d.N_EOL_pred.max() / d.N_EOL_pred.min():.2f})")
    w = eol[eol.variant == "W"].set_index("protocol")
    for v in ("S2", "W_P1off"):
        o = eol[eol.variant == v].set_index("protocol")
        rho = w.N_EOL_pred.rank().corr(o.N_EOL_pred.rank())
        log(f"  rank agreement of protocols, W vs {v}: Spearman {rho:+.3f}")
    log("  [these are predictions; their accuracy is unknown until the test cells are unsealed]")
    OUT.mkdir(parents=True, exist_ok=True)
    curves.to_csv(OUT / "w1_curves.csv", index=False)
    eol.to_csv(OUT / "w1_eol.csv", index=False)
    (OUT / "w1_manifest.json").write_text(json.dumps(dict(
        frozen="predictions fixed before any model is trained; compare fingerprints before scoring",
        inputs=dict(p1c_sigma=sha256(P1C), r3_qref=sha256(QREF), r3_anchor=sha256(ANCHOR), sv1_settings=sha256(SV1)),
        outputs=dict(w1_curves=sha256(OUT / "w1_curves.csv"), w1_eol=sha256(OUT / "w1_eol.csv")),
        b_S2=b, Ah_EOL_ref=ah_eol_ref, sigma_dis_ref=sig_ref), indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        cw = curves[curves.variant == "W"]
        sw = w.s
        cmap = plt.get_cmap("viridis")
        for p, g in cw.groupby("protocol"):
            ax[0].plot(g.cycle, g.Q_pred_ah, lw=.7,
                       color=cmap((sw[p] - sw.min()) / max(sw.max() - sw.min(), 1e-9)))
        ax[0].axhline(0.88, color="k", ls="--", lw=.8)
        ax[0].set_xlabel("cycle"); ax[0].set_ylabel("predicted capacity (Ah)")
        ax[0].set_title("W: predicted curves (colour = clock factor s)")
        for v, mk in (("W", "o"), ("S2", "s"), ("W_P1off", "^")):
            d = eol[eol.variant == v].sort_values("protocol")
            ax[1].plot(d.protocol, d.N_EOL_pred, mk, ms=3, label=v)
        ax[1].set_xlabel("HUST protocol number"); ax[1].set_ylabel("predicted end of life (cycles)")
        ax[1].set_title("L0 physics-only prediction per protocol"); ax[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "w1_curves.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figure not written: {e}")
    (OUT / "w1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
