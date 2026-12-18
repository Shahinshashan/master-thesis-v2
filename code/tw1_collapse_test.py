"""
tw1_collapse_test.py  -  Thesis V2, check PS2: does the time-warp assumption hold on Severson?

WHY THIS CHECK (engineering meaning)
    Our physics predicts a HUST capacity curve by STRETCHING a Severson reference curve along
    the throughput axis:   Q_HUST(N) = Q_ref( sigma_rel * Ah(N) )   (page 08 section 7).
    This is only valid if capacity curves of differently stressed cells have the SAME SHAPE and
    differ only in how fast they run through it (one stretch factor per cell).
    Literature support: Zhou et al. 2022 (Green Energy Intell. Transp. 1, 100008) transfer a
    base curve by input/output shift and scale, C_new(x) = rho1*C_old(rho0*x + lam0) + lam1, and
    observe on Severson/Attia LFP cells that a long-lived cell near end of life "ages close to"
    a short-lived cell near its knee. Tang et al. 2020 (IEEE TTE 6(2), 363) use the same kind of
    slope-and-bias correction. Nobody has tested it as a stretch-only assumption for our use.
    This script tests it on the 84 Severson 2017 SOURCE cells only (no HUST capacity data,
    Correction A: no target degradation data in the design phase).

METHOD
    1. Each cell: discharge capacity Q(N) [Ah] up to end of life (first cycle below 0.88 Ah;
       batch 2017-05-12 stopped AT 0.88 Ah without a recorded value below it, so there the end of
       life is the end of the record, extrapolated from the last 20 cycles - fix of 18 Dec 2026),
       spikes removed by a 5-cycle running median. Throughput axis Ah(N) = cumulative
       discharge capacity. (Also done on the cycle axis N for comparison.)
    2. Stretch-only collapse: u = Ah / Ah_EOL (each cell's own end-of-life throughput).
       If the shape is universal, all curves y(u) = Q/1.1 Ah lie on one master curve.
    3. Master curve = median of the OTHER cells (leave-one-out, so a cell is never compared
       with itself). Per cell:
         RMSE_warp   = RMSE between the cell and the master on the stretched axis u (0..1)
         RMSE_nowarp = RMSE between the cell and the master on the UNstretched axis, using the
                       median end-of-life throughput of the other cells (= one fixed curve for all)
         RMSE_warp_offset = as RMSE_warp after removing the cell's initial-capacity offset
                            (diagnostic: how much of the residual is only the starting capacity)
    4. Knee position u_knee: point of maximum distance of the curve above the straight
       chord from start to end of life (Satopaa et al. 2011, "Kneedle", ICDCS Workshops).
       Universal shape -> similar u_knee for all cells (small coefficient of variation).
    5. Physics link: stretch factor s = median Ah_EOL / Ah_EOL(cell) (> 1 = ages faster than
       the median). Spearman rank correlation of s with charge descriptors (C1, Q1, C2) and the
       physics fingerprints (T_ch_mean, T_ch_max, T_dis_mean, sigma_dis from c_fingerprints.csv),
       over all cells AND within each batch (P1 showed a batch effect, Simpson's paradox).
    6. Measurement noise of Q: median over cells of std(Q - 21-cycle running median).

ACCEPTANCE CRITERIA (fixed BEFORE the run; proposed 18 Dec 2026, see Notion page 09)
    A1  median RMSE_warp            <= 1.0 % of Q_nom (11 mAh)
    A2  median RMSE_warp / RMSE_nowarp <= 0.5   (stretching removes at least half the error)
    A3  coefficient of variation of u_knee <= 0.10
    All three met -> time-warp assumption SUPPORTED on the source; otherwise PARTLY or NOT
    supported, and the residual shape difference is reported as a limitation / a reason for
    the delta-learning variant (NN corrects the stretched physics curve).

DATA (read-only): <data-dir>/cells/*.npz (summary_cycle, summary_QDischarge, segment, meta_json),
    <data-dir>/s2c2_features.csv (C1, Q1, C2), outputs/c_physics_fingerprints/c_fingerprints.csv
HOW TO RUN   python code/tw1_collapse_test.py      (self-test: --selftest)
OUTPUT  outputs/tw1_collapse/
    tw1_cells_ah.csv / _cycle.csv, tw1_master_ah.csv / _cycle.csv, tw1_correlations.csv, tw1_report.txt,
    tw1_curves_raw_vs_stretched.png, tw1_residuals.png, tw1_stretch_vs_physics.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NOMINAL_AH, EOL_AH = 1.1, 0.88
SOURCE_BATCHES = ["2017-05-12", "2017-06-30"]
U = np.linspace(0, 1, 101)
A1_MAX, A2_MAX, A3_MAX = 0.010, 0.5, 0.10
END_TOL = 0.005        # Ah: record counts as ending at end of life if a last value is within 5 mAh of 0.88 Ah
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V1\data_processed")
ROOT = Path(__file__).resolve().parent.parent
FP = ROOT / "outputs" / "c_physics_fingerprints" / "c_fingerprints.csv"
OUT = ROOT / "outputs" / "tw1_collapse"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


def running_median(x, w):
    return pd.Series(x).rolling(w, center=True, min_periods=1).median().to_numpy()


def prepare(cycle, q):
    """Smoothed curve up to end of life. Returns cycle, Q, Ah axis, Ah_EOL, N_EOL or None."""
    order = np.argsort(cycle)
    cycle, q = np.asarray(cycle, float)[order], np.asarray(q, float)[order]
    ok = np.isfinite(q) & (q > 0)
    cycle, q = cycle[ok], q[ok]
    qs = running_median(q, 5)
    ah = np.cumsum(qs)
    below = np.where(qs < EOL_AH)[0]
    if len(below) and below[0] >= 10:                           # recorded crossing of 0.88 Ah
        j = below[0]
        f = (qs[j - 1] - EOL_AH) / (qs[j - 1] - qs[j])        # linear interpolation of the crossing
        ah_eol = ah[j - 1] + f * (ah[j] - ah[j - 1])
        n_eol = cycle[j - 1] + f * (cycle[j] - cycle[j - 1])
        end, how = j + 1, "crossing"
    elif len(q) >= 30 and q[-5:].min() <= EOL_AH + END_TOL:
        # test stopped AT end of life (2017-05-12: last Q 0.880-0.883 Ah, none below 0.88; Severson's
        # label = last cycle + 1). End of life = linear extrapolation of the last 20 cycles to 0.88 Ah.
        slope = np.polyfit(cycle[-20:], qs[-20:], 1)[0]
        if slope >= 0:
            return None
        n_eol = cycle[-1] + max(0.0, (qs[-1] - EOL_AH) / -slope)
        ah_eol = ah[-1] + (n_eol - cycle[-1]) * EOL_AH
        cycle, qs, ah = np.r_[cycle, n_eol], np.r_[qs, EOL_AH], np.r_[ah, ah_eol]
        end, how = len(cycle), "end_of_record"
    else:
        return None
    noise = float(np.std(q[:min(end, len(q))] - running_median(q[:min(end, len(q))], 21)))
    return dict(cycle=cycle[:end], q=qs[:end], ah=ah[:end], ah_eol=ah_eol, n_eol=n_eol, noise=noise, eol_how=how)


def on_grid(x, y, xmax):
    """y interpolated on u*xmax for u in U (NaN beyond the data)."""
    return np.interp(U * xmax, x, y, right=np.nan)


def knee(y):
    """Kneedle: point of maximum distance ABOVE the chord from y[0] to y[-1] on the u grid
    (LFP curves fade slowly first and fast after the knee, so they lie above the chord)."""
    chord = y[0] + (y[-1] - y[0]) * U
    return float(U[int(np.nanargmax(y - chord))])


def collapse(curves, axis="ah"):
    """Leave-one-out stretch test. curves: dict id -> prepare() output."""
    ids = list(curves)
    x_eol = {c: curves[c][axis + "_eol" if axis == "ah" else "n_eol"] for c in ids}
    x = {c: curves[c][axis] if axis == "ah" else curves[c]["cycle"] for c in ids}
    y_u = {c: on_grid(x[c], curves[c]["q"] / NOMINAL_AH, x_eol[c]) for c in ids}
    rows = []
    for c in ids:
        others = [o for o in ids if o != c]
        master = np.nanmedian(np.vstack([y_u[o] for o in others]), axis=0)
        med_eol = float(np.median([x_eol[o] for o in others]))
        rmse_w = float(np.sqrt(np.nanmean((y_u[c] - master) ** 2)))
        off = y_u[c] - (y_u[c][0] - master[0])
        rmse_wo = float(np.sqrt(np.nanmean((off - master) ** 2)))
        # no stretch: the cell's own axis compared with the master placed at the median EOL
        xs = np.linspace(0, min(x_eol[c], med_eol), 101)
        y_cell = np.interp(xs, x[c], curves[c]["q"] / NOMINAL_AH)
        y_mast = np.interp(xs / med_eol, U, master)
        rmse_nw = float(np.sqrt(np.mean((y_cell - y_mast) ** 2)))
        rows.append(dict(cell=c, x_eol=x_eol[c], stretch=med_eol / x_eol[c], rmse_warp=rmse_w,
                         rmse_warp_offset=rmse_wo, rmse_nowarp=rmse_nw, u_knee=knee(y_u[c])))
    master_all = np.nanmedian(np.vstack([y_u[c] for c in ids]), axis=0)
    return pd.DataFrame(rows), master_all, y_u


def verdict(t):
    a1 = t.rmse_warp.median() <= A1_MAX
    a2 = (t.rmse_warp / t.rmse_nowarp).median() <= A2_MAX
    a3 = t.u_knee.std() / t.u_knee.mean() <= A3_MAX
    n = int(a1) + int(a2) + int(a3)
    return a1, a2, a3, {3: "SUPPORTED", 2: "PARTLY SUPPORTED", 1: "PARTLY SUPPORTED", 0: "NOT SUPPORTED"}[n]


def spearman(a, b):
    m = a.notna() & b.notna()
    if m.sum() < 5:
        return np.nan, int(m.sum())
    return float(a[m].rank().corr(b[m].rank())), int(m.sum())


def synth_curve(life, shape_knee=0.75, rng=None):
    """Synthetic LFP-like curve: slow linear fade, then accelerated fade after the knee."""
    n = np.arange(1, int(life * 1.15))
    u = n / life
    q = 1.08 - 0.06 * u - 0.6 * np.clip(u - shape_knee, 0, None) ** 2 / (1 - shape_knee) ** 2 * 0.25
    if rng is not None:
        q = q + rng.normal(0, 0.002, len(q))
    return n.astype(float), q


def selftest():
    rng = np.random.default_rng(3)
    same = {f"s{i}": prepare(*synth_curve(life, 0.75, rng)) for i, life in enumerate(rng.uniform(400, 1500, 20))}
    t, _, _ = collapse(same)
    a1, a2, a3, v = verdict(t)
    assert v == "SUPPORTED", (t.describe(), v)
    diff = {f"d{i}": prepare(*synth_curve(life, kn, rng))
            for i, (life, kn) in enumerate(zip(rng.uniform(400, 1500, 20), rng.uniform(0.3, 0.9, 20)))}
    t2, _, _ = collapse(diff)
    assert not verdict(t2)[2], "knee CV should fail for different shapes"
    assert t2.rmse_warp.median() > t.rmse_warp.median()
    n, q = synth_curve(800, 0.75, rng)
    stop = np.where(q < EOL_AH)[0][0]
    c3 = prepare(n[:stop], q[:stop])                            # record stops just before 0.88 Ah
    assert c3 is not None and c3["eol_how"] == "end_of_record" and abs(c3["n_eol"] - n[stop]) < 5, c3["n_eol"]
    print(f"SELF-TEST PASSED (same shape: RMSE_warp {t.rmse_warp.median()*100:.2f} %, knee CV "
          f"{t.u_knee.std()/t.u_knee.mean():.3f}; different shapes: knee CV {t2.u_knee.std()/t2.u_knee.mean():.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    d = args.data_dir
    if not (d / "cells").exists():
        sys.exit(f"ERROR: not found: {d / 'cells'}")
    curves, meta, skipped = {}, {}, []
    for p in sorted((d / "cells").glob("*.npz")):
        z = np.load(p)
        m = json.loads(str(z["meta_json"]))
        batch = m.get("source", "")[:10]
        if batch not in SOURCE_BATCHES:
            continue
        c = prepare(z["summary_cycle"], z["summary_QDischarge"])
        if c is None:
            skipped.append(p.stem); continue
        curves[p.stem] = c
        merged = bool("segment" in z.files and np.any(z["segment"] > 0))
        meta[p.stem] = dict(batch=batch, policy=m.get("policy", ""), merged=merged, eol_how=c["eol_how"])
    if len(curves) < 10:
        sys.exit(f"ERROR: only {len(curves)} usable cells")
    how = pd.Series({c: v["eol_how"] for c, v in curves.items()})
    log(f"Severson 2017 cells used: {len(curves)} (end of life by recorded crossing: {int((how == 'crossing').sum())}, "
        f"by end of record within {END_TOL*1000:.0f} mAh of 0.88 Ah: {int((how == 'end_of_record').sum())}); "
        f"skipped: {skipped}")
    noise = float(np.median([c["noise"] for c in curves.values()]))
    log(f"capacity measurement noise (median std around 21-cycle running median): {noise*1000:.2f} mAh "
        f"= {noise/NOMINAL_AH*100:.2f} % of Q_nom")
    OUT.mkdir(parents=True, exist_ok=True)

    results = {}
    for axis in ["ah", "cycle"]:
        t, master, y_u = collapse(curves, axis)
        t = t.assign(**{k: [meta[c][k] for c in t.cell] for k in ["batch", "policy", "merged", "eol_how"]})
        results[axis] = (t, master, y_u)
        a1, a2, a3, v = verdict(t)
        log()
        log(f"axis = {'throughput Ah(N)' if axis == 'ah' else 'cycle N'}")
        log(f"  RMSE_warp   median {t.rmse_warp.median()*100:.2f} % of Q_nom  (10/90 %: "
            f"{t.rmse_warp.quantile(.1)*100:.2f} / {t.rmse_warp.quantile(.9)*100:.2f})   A1 <= {A1_MAX*100:.1f} %: {a1}")
        log(f"  RMSE_nowarp median {t.rmse_nowarp.median()*100:.2f} %;  ratio warp/nowarp median "
            f"{(t.rmse_warp/t.rmse_nowarp).median():.2f}   A2 <= {A2_MAX}: {a2}")
        log(f"  RMSE_warp after removing initial-capacity offset: median {t.rmse_warp_offset.median()*100:.2f} %")
        log(f"  knee position u_knee: mean {t.u_knee.mean():.3f}, CV {t.u_knee.std()/t.u_knee.mean():.3f}   A3 <= {A3_MAX}: {a3}")
        log(f"  end-of-life spread: {t.x_eol.min():.0f} - {t.x_eol.max():.0f} ({'Ah' if axis == 'ah' else 'cycles'})")
        for b in SOURCE_BATCHES:
            tb = t[t.batch == b]
            log(f"    batch {b}: n {len(tb)}, RMSE_warp median {tb.rmse_warp.median()*100:.2f} %, "
                f"knee CV {tb.u_knee.std()/tb.u_knee.mean():.3f}")
        if t.merged.any():
            tm = t[~t.merged]
            log(f"    without the {int(t.merged.sum())} merged (paused and resumed) cells: RMSE_warp median "
                f"{tm.rmse_warp.median()*100:.2f} %, knee CV {tm.u_knee.std()/tm.u_knee.mean():.3f}")
        odd = t[t.u_knee < 0.6]
        if len(odd):
            log(f"    cells with an early knee (u_knee < 0.6): {[(c[-6:], p) for c, p in zip(odd.cell, odd.policy)]}")
        log(f"  VERDICT ({axis}): {v}")
        t.to_csv(OUT / f"tw1_cells_{axis}.csv", index=False)
        pd.DataFrame({"u": U, "Q_over_Qnom": master}).to_csv(OUT / f"tw1_master_{axis}.csv", index=False)

    # physics link of the stretch factor (throughput axis)
    t = results["ah"][0].set_index("cell")
    feats = pd.DataFrame(index=t.index)
    pol_p = d / "s2c2_features.csv"
    if pol_p.exists():
        pol = pd.read_csv(pol_p, usecols=["output_id", "C1", "Q1", "C2"]).groupby("output_id").first()
        feats = feats.join(pol)
    if FP.exists():
        fp = pd.read_csv(FP)
        fp = fp[fp.group == "Severson"].set_index("cell")[["T_ch_mean", "T_ch_max", "T_dis_mean", "sigma_dis"]]
        feats = feats.join(fp)
    else:
        log(f"NOTE: {FP} not found - physics fingerprints skipped")
    corr = []
    log()
    log("Spearman rank correlation of the stretch factor s (> 1 = ages faster) with descriptors:")
    for col in feats.columns:
        r_all, n_all = spearman(t.stretch, feats[col])
        line = dict(feature=col, rho_all=r_all, n=n_all)
        for b in SOURCE_BATCHES:
            m = t.batch == b
            line[f"rho_{b}"] = spearman(t.stretch[m], feats[col][m])[0]
        corr.append(line)
        log(f"  {col:11s} all {r_all:+.2f} (n {n_all})   within 2017-05-12 {line['rho_2017-05-12']:+.2f}   "
            f"within 2017-06-30 {line['rho_2017-06-30']:+.2f}")
    pd.DataFrame(corr).to_csv(OUT / "tw1_correlations.csv", index=False)

    try:                                                   # figures must never stop the report
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t_ah, master, y_u = results["ah"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for c, cv in curves.items():
            col = "C0" if meta[c]["batch"] == SOURCE_BATCHES[0] else "C1"
            ax[0].plot(cv["ah"], cv["q"] / NOMINAL_AH, color=col, lw=.6, alpha=.6)
            ax[1].plot(U, y_u[c], color=col, lw=.6, alpha=.6)
        ax[1].plot(U, master, color="k", lw=2, label="master (median)")
        ax[0].set_xlabel("throughput Ah(N) [Ah]"); ax[0].set_ylabel("Q / Q_nom")
        ax[0].set_title("raw (blue 2017-05-12, orange 2017-06-30)")
        ax[1].set_xlabel("stretched axis u = Ah / Ah_EOL"); ax[1].set_title("stretched (one factor per cell)")
        ax[1].legend()
        fig.tight_layout(); fig.savefig(OUT / "tw1_curves_raw_vs_stretched.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].hist(t_ah.rmse_warp * 100, bins=20, alpha=.7, label="stretched")
        ax[0].hist(t_ah.rmse_nowarp * 100, bins=20, alpha=.7, label="not stretched")
        ax[0].axvline(A1_MAX * 100, color="C3", ls="--", label="A1 limit")
        ax[0].set_xlabel("RMSE to master [% of Q_nom]"); ax[0].set_ylabel("cells"); ax[0].legend()
        ax[1].hist(t_ah.u_knee, bins=20); ax[1].set_xlabel("knee position u_knee"); ax[1].set_ylabel("cells")
        fig.tight_layout(); fig.savefig(OUT / "tw1_residuals.png", dpi=150); plt.close(fig)

        cols = [c for c in ["C1", "T_ch_mean", "T_ch_max", "sigma_dis"] if c in feats.columns]
        if cols:
            fig, axes = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.4), squeeze=False)
            for ax_, col in zip(axes[0], cols):
                for b, colr in zip(SOURCE_BATCHES, ["C0", "C1"]):
                    m = t.batch == b
                    ax_.scatter(feats[col][m], t.stretch[m], s=12, color=colr, label=b)
                ax_.set_xlabel(col); ax_.set_ylabel("stretch factor s")
            axes[0, 0].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(OUT / "tw1_stretch_vs_physics.png", dpi=150); plt.close(fig)
    except Exception as e:
        log(f"WARNING: figures not written: {e}")
    (OUT / "tw1_report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
