"""
c_physics_fingerprints.py  -  Thesis V2, physics input for TL-C (instance weighting)

PURPOSE (engineering meaning)
    TL-C gives each Severson (source) cell a weight: cells that "live like" the
    HUST target cell count more. In V2 this similarity is PHYSICS-BASED
    (Bauer & Inkermann 2025: similarity from common model equations and the
    influencing factors; no target lifetime data needed).
    Every cell - Severson and HUST - is run through the SAME physics model
    (P1 thermal model, variant B; P2/P3 Wang severity) and described by a
    "physics fingerprint":
        f1  T_ch_mean   mean modelled cell temperature while charging      [degC]
        f2  T_ch_max    maximum modelled cell temperature while charging   [degC]
        f3  T_dis_mean  mean modelled cell temperature while discharging   [degC]
        f4  sigma_dis   discharge severity vs the 4C reference (P3/P4):
                        sigma = sum_t |I_t| * (k_W(C_t, T_t)/k_ref)^(1/z) / sum_t |I_t|
                        (Ah-weighted, so it works for measured, non-constant currents)
    Distance between a Severson cell j and a HUST cell h:
        d_jh = Euclidean distance of the fingerprints after scaling each feature by
               its standard deviation over all Severson + HUST cells
    The weights themselves (kernel width h) are fixed later in the pre-registration;
    here only fingerprints and distances are produced, plus diagnostics.

INPUTS (no HUST measurement is read)
    Severson: measured current of one cycle per cell (cycle 100, else the nearest
              usable cycle) from the V1 cell files -> source data only
    HUST:     protocol table (C1-C4) -> idealised cycle as in P1c (Ma 2022 Methods)
    Same constants for both (from p1_constants.json: P1 variant B medians, 2017 batches),
    m*cp = 43.95 J/K, one R_int for all cells (one value for all cells, so the fingerprint reflects the
    PROTOCOL, not cell-to-cell scatter), chamber 30 degC, 10 repeated cycles.

HOW TO RUN (needs p1c_hust_severity.py in the same folder)
    python code/c_physics_fingerprints.py --selftest
    python code/c_physics_fingerprints.py
OUTPUT  outputs/c_physics_fingerprints/
    c_fingerprints.csv, c_distances.csv (Severson cells x 77), c_report.txt, c_settings.json,
    c_fingerprint_scatter.png, c_distance_heatmap.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1c_hust_severity as p1c  # noqa: E402
from p1_thermal_calibration import SOURCE_BATCHES  # noqa: E402
from p1c_hust_severity import (DEFAULT_PROT, M_CP, Q_NOM, T_CHAMBER, Z,  # noqa: E402
                               cycle_steps, hust_discharge, reference_speed, wang_k)

K_HEAT, R_TH = 1.45, 10.88      # self-test defaults; main() reads p1_constants.json
N_REPEAT = 10
CYCLE_CHOICES = [100, 90, 110, 80, 120, 70, 130, 60, 150, 50]
I_MIN_C = 0.05            # |C-rate| below this counts as rest
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V1\data_processed")
FEATURES = ["T_ch_mean", "T_ch_max", "T_dis_mean", "sigma_dis"]
OUT = Path(__file__).resolve().parent.parent / "outputs" / "c_physics_fingerprints"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


# ------------------------------------------------------------ physics on a 1-s current trace
def simulate_trace(c_rate):
    """Thermal model (P1, variant B) for a 1-s current trace in C-rate units, repeated N_REPEAT
    times so the temperature is periodic; returns the temperature of the last repeat."""
    al = np.exp(-1.0 / (M_CP * R_TH))
    t_ss = T_CHAMBER + K_HEAT * (c_rate * Q_NOM) ** 2 * p1c.R_INT * R_TH
    temp, out = T_CHAMBER, np.empty(len(c_rate))
    for rep in range(N_REPEAT):
        for j, ts in enumerate(t_ss):
            temp = ts + (temp - ts) * al
            if rep == N_REPEAT - 1:
                out[j] = temp
    return out


def fingerprint(c_rate, k_ref):
    temp = simulate_trace(c_rate)
    ch, dis = c_rate > I_MIN_C, c_rate < -I_MIN_C
    c_dis = -c_rate[dis]
    sig = np.sum(c_dis * (wang_k(c_dis, temp[dis]) / k_ref) ** (1 / Z)) / np.sum(c_dis)
    return dict(T_ch_mean=float(temp[ch].mean()), T_ch_max=float(temp[ch].max()),
                T_dis_mean=float(temp[dis].mean()), sigma_dis=float(sig))


def steps_to_trace(steps):
    """(label, C-rate with sign: + charge / - discharge, duration s) -> 1-s trace."""
    return np.concatenate([np.full(max(int(round(d)), 1), c) for _, c, d in steps])


def hust_trace(c):
    # cycle_steps stores discharge C-rates negative already
    return steps_to_trace(cycle_steps(hust_discharge(*c)))


def severson_trace(z, idx):
    """Measured current of one stored cycle on a 1-s grid (zero-order hold). None if a gap > 120 s."""
    o = z["raw_t_offsets"]
    t = z["raw_t"][o[idx]:o[idx + 1]].astype(float) * 60.0
    i = z["raw_I"][o[idx]:o[idx + 1]].astype(float)          # already in C-rate units
    if len(t) < 100 or np.any(np.diff(t) > 120) or np.any(np.diff(t) < 0):
        return None
    grid = np.arange(0.0, t[-1], 1.0)
    return i[np.searchsorted(t, grid, side="right") - 1]


# ------------------------------------------------------------ self-test
def selftest():
    print("SELFTEST")
    k_ref, _ = reference_speed(K_HEAT, R_TH)
    # 1) the HUST trace reproduces the P1c durations: 5C charge 576 s, 1C 720 s, rests 30 s
    tr = hust_trace((4, 4, 4, 4))
    exp_len = 576 + 720 + 6 * 30 + 0.4 * 3600 / 4 + 3 * 0.2 * 3600 / 4
    print(f"  trace length {len(tr)} s (expected {exp_len:.0f})")
    assert abs(len(tr) - exp_len) <= 6
    # 2) the reference profile itself must give sigma_dis = 1 (same formula as P3)
    ref = steps_to_trace(cycle_steps([("REF", 4.0, 1.0)]))
    f = fingerprint(ref, k_ref)
    print(f"  reference profile: sigma_dis = {f['sigma_dis']:.4f} (expected about 1; Jensen effect only)")
    assert abs(f["sigma_dis"] - 1) < 0.01
    # 3) ZOH resampling of a synthetic "measured" cycle: 5C for 120 s, then -4C for 180 s
    t_min = np.r_[np.arange(0, 120, 5), np.arange(120, 300, 5)] / 60.0
    i_c = np.r_[np.full(24, 5.0), np.full(36, -4.0)]
    i_c = np.r_[i_c, np.zeros(76)]; t_min = np.r_[t_min, (300 + np.arange(76) * 5) / 60.0]
    zz = {"raw_t_offsets": np.array([0, len(t_min)]), "raw_t": t_min, "raw_I": i_c}
    s = severson_trace(zz, 0)
    print(f"  ZOH: s of 5C {np.sum(s == 5.0)} (expected 120), s of -4C {np.sum(s == -4.0)} (expected 180)")
    assert np.sum(s == 5.0) == 120 and np.sum(s == -4.0) == 180
    print("SELFTEST PASSED")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--protocols", type=Path, default=DEFAULT_PROT)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--batches", nargs="+", default=SOURCE_BATCHES)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    global K_HEAT, R_TH
    p1c.load_constants()
    K_HEAT, R_TH = p1c.K_BASE, p1c.RTH_BASE
    for p in [args.data_dir / "cells", args.protocols]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")
    k_ref, t_ref = reference_speed(K_HEAT, R_TH)
    log(f"C physics fingerprints - batches {args.batches}; k {K_HEAT:.3f}, R_th {R_TH:.2f} K/W, "
        f"R_int {p1c.R_INT:.5f} Ohm (all cells), "
        f"reference 4C mean T {t_ref:.2f} degC")

    rows = []
    for f in sorted((args.data_dir / "cells").glob("*.npz")):
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        if meta.get("source", "")[:10] not in args.batches:
            continue                                   # 2018 batch excluded (decision 17 Dec 2026)
        cyc, eol = z["summary_cycle"], z["after_eol"]
        used, tr = None, None
        for want in CYCLE_CHOICES:
            hit = np.where(cyc == want)[0]
            if len(hit) and not bool(eol[hit[0]]):
                tr = severson_trace(z, hit[0])
                if tr is not None:
                    used = want
                    break
        if tr is None:
            log(f"  WARNING: {f.stem}: no usable cycle, skipped")
            continue
        rows.append(dict(group="Severson", cell=f.stem, batch=meta.get("source", "?")[:10],
                         policy=meta.get("policy", "?"), cycle_used=used, **fingerprint(tr, k_ref)))
    prot = pd.read_csv(args.protocols)
    cols = ["C1_100-60pct_C", "C2_60-40pct_C", "C3_40-20pct_C", "C4_20pct-2V_C"]
    for _, r in prot.iterrows():
        c = tuple(float(r[cc]) for cc in cols)
        rows.append(dict(group="HUST", cell=str(r.channel_file), batch="HUST",
                         policy="-".join(f"{v:g}" for v in c) + "C", cycle_used=np.nan,
                         **fingerprint(hust_trace(c), k_ref)))
    fp = pd.DataFrame(rows)
    sev, hus = fp[fp.group == "Severson"].reset_index(drop=True), fp[fp.group == "HUST"].reset_index(drop=True)
    log(f"fingerprints: {len(sev)} Severson cells, {len(hus)} HUST protocols")

    log("\nfeature ranges (min / median / max)")
    for g, d in [("Severson", sev), ("HUST", hus)]:
        log(f"  {g}: " + "; ".join(f"{c} {d[c].min():.2f}/{d[c].median():.2f}/{d[c].max():.2f}" for c in FEATURES))

    scale = fp[FEATURES].std(ddof=0).replace(0, 1.0)
    xs, xh = (sev[FEATURES] / scale).values, (hus[FEATURES] / scale).values
    diff2 = (xs[:, None, :] - xh[None, :, :]) ** 2               # 124 x 77 x 4
    dist = np.sqrt(diff2.sum(axis=2))
    share_ch = np.median(diff2[:, :, :2].sum(axis=2) / diff2.sum(axis=2))
    log(f"\nmedian share of the squared distance from the CHARGE features (f1, f2): {share_ch:.2f}")

    # do different HUST cells prefer different Severson cells?
    ranks = pd.DataFrame(dist).rank(axis=0)
    cm = ranks.corr().values
    pair = cm[np.triu_indices(len(hus), 1)]
    log(f"Spearman between the Severson rankings of two HUST cells: median {np.median(pair):.3f}, "
        f"min {pair.min():.3f}  (close to 1 = every HUST cell prefers the same Severson cells)")
    top10 = np.argsort(dist, axis=0)[:10]
    cnt = pd.Series(top10.ravel()).value_counts()
    log("Severson cells most often among the 10 nearest (count out of 77 HUST cells):")
    for j, n in cnt.head(10).items():
        log(f"  {sev.cell[j]} {sev.policy[j]:28s} {n}")
    h_med = float(np.median(dist))
    w = np.exp(-dist ** 2 / (2 * h_med ** 2))
    ess = w.sum(axis=0) ** 2 / (w ** 2).sum(axis=0)
    log(f"PROVISIONAL (kernel width = median distance {h_med:.2f}, to be fixed in the pre-registration): "
        f"effective number of source cells per HUST cell min/median/max = {ess.min():.0f}/{np.median(ess):.0f}/{ess.max():.0f}")

    OUT.mkdir(parents=True, exist_ok=True)
    fp.to_csv(OUT / "c_fingerprints.csv", index=False)
    pd.DataFrame(dist, index=sev.cell, columns=hus.cell).to_csv(OUT / "c_distances.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        for g, d, mk in [("Severson", sev, "o"), ("HUST", hus, "x")]:
            axs[0].scatter(d.T_ch_mean, d.T_ch_max, s=14, marker=mk, label=g)
            axs[1].scatter(d.T_dis_mean, d.sigma_dis, s=14, marker=mk, label=g)
        axs[0].set_xlabel("T_ch_mean [degC]"); axs[0].set_ylabel("T_ch_max [degC]"); axs[0].set_title("charge part")
        axs[1].set_xlabel("T_dis_mean [degC]"); axs[1].set_ylabel("sigma_dis [-]"); axs[1].set_title("discharge part")
        for a in axs:
            a.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / "c_fingerprint_scatter.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        order_s, order_h = np.argsort(sev.T_ch_mean.values), np.argsort(hus.sigma_dis.values)
        im = ax.imshow(dist[order_s][:, order_h], aspect="auto", cmap="viridis")
        ax.set_xlabel("HUST protocol (sorted by sigma_dis)"); ax.set_ylabel("Severson cell (sorted by T_ch_mean)")
        fig.colorbar(im, label="physics distance [-]")
        fig.tight_layout(); fig.savefig(OUT / "c_distance_heatmap.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    (OUT / "c_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "c_settings.json").write_text(json.dumps(dict(data_dir=str(args.data_dir), protocols=str(args.protocols),
        K_HEAT=K_HEAT, R_TH=R_TH, R_INT=p1c.R_INT, batches=args.batches, N_REPEAT=N_REPEAT, CYCLE_CHOICES=CYCLE_CHOICES,
        FEATURES=FEATURES, scale=scale.to_dict()), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
