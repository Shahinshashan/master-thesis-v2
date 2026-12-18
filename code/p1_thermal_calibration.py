"""
p1_thermal_calibration.py  -  Thesis V2, physics step P1 (cell temperature)

PURPOSE (engineering meaning)
    The ageing equation of Wang et al. (2011) needs the CELL temperature, not
    the chamber temperature. HUST has no temperature sensor, so we calculate
    the cell temperature from the current with a lumped thermal model
    (Bernardi et al. 1985, simplified to resistive heat):

        m * cp * dT/dt = k * I^2 * R_int  -  (T - T_amb) / R_th

        m      cell mass            0.039 kg   (A123 APR18650M1A datasheet)
        cp     heat capacity        1127 J/(kg K) (Bryden et al. 2018, LFP)
        I      current [A]          measured (Severson)
        R_int  internal resistance  measured every cycle (Severson summary IR)
        R_th   thermal resistance cell -> surroundings [K/W]   <- FITTED HERE
        T_amb  surrounding temperature [degC]                  <- fitted per cycle
        k      heat factor (1 = pure resistive heat)           <- variant B only

    This script fits R_th on SOURCE data only (Severson cells; no HUST data).
    It also answers the open condition for TL-C (physics similarity): do the
    Severson cells really differ in temperature during charging?

DATA (read-only): V1 processed files
    <data-dir>/cells/<cell>.npz            raw I, V, T, t per cycle (t in minutes,
                                           I in C-rate units; checked 17 Dec 2026)
    <data-dir>/s2c1c_thermal_features.csv  temp_valid flag per cycle (V1 Stage 2c-1)
    <data-dir>/s2c2_features.csv           charging policy C1, Q1, C2 per cell

VARIANTS
    A (main):        k = 1 fixed; fit R_th (grid) and T_amb (least squares)
    B (sensitivity): k free as well (absorbs heat not covered by I^2 R,
                     e.g. reversible heat, sensor contact)

HOW TO RUN (VS Code terminal, project .venv active)
    python code/p1_thermal_calibration.py
    (uses only the 2017 batches by default; decision 17 Dec 2026)
    optional: --data-dir "D:\\Master's Thesis\\Thesis_V1\\data_processed" --cells 24
OUTPUT  outputs/p1_thermal/
    p1_fits.csv          one row per fitted cycle
    p1_cell_summary.csv  per cell: median R_th, modelled mean T in charge/discharge
    p1_report.txt        summary (also printed)
    p1_fit_examples.png, p1_rth_hist.png, p1_rth_vs_charge_rate.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M_KG, CP, NOMINAL_AH = 0.039, 1127.0, 1.1
RTH_GRID = np.logspace(np.log10(2.0), np.log10(80.0), 160)   # K/W, search range
DEFAULT_DATA = Path(r"D:\Master's Thesis\Thesis_V1\data_processed")
# Source pool decision 17 Dec 2026, 18:40 CET: only the 2017 batches are used. The 2018-04-12
# batch is about one year older in calendar age (Severson et al. 2019, Suppl. Note 2).
SOURCE_BATCHES = ["2017-05-12", "2017-06-30"]
OUT = Path(__file__).resolve().parent.parent / "outputs" / "p1_thermal"
report = []


def log(s=""):
    print(s)
    report.append(str(s))


# ------------------------------------------------------------ thermal model
def simulate_basis(t_s, i_a, r_int, r_th):
    """Exact step-wise solution of the lumped model for piecewise-constant current.
    Returns three curves whose weighted sum is the temperature:
      T(t) = T0 * a(t) + T_amb * b(t) + k * c(t)
    (the model is linear in T0, T_amb and k for a fixed R_th)."""
    tau = M_KG * CP * r_th
    n = len(t_s)
    a, b, c = np.zeros(n), np.zeros(n), np.zeros(n)
    a[0] = 1.0
    for j in range(n - 1):
        dt = max(t_s[j + 1] - t_s[j], 0.0)
        al = np.exp(-dt / tau)
        q = i_a[j] ** 2 * r_int * r_th          # steady temperature rise at this current
        a[j + 1] = a[j] * al
        b[j + 1] = b[j] * al + (1 - al)
        c[j + 1] = c[j] * al + q * (1 - al)
    return a, b, c


def fit_cycle(t_s, i_a, temp, r_int, free_k):
    """Grid over R_th; for each R_th solve T_amb (and k) by linear least squares."""
    best = None
    for r_th in RTH_GRID:
        a, b, c = simulate_basis(t_s, i_a, r_int, r_th)
        y = temp - temp[0] * a
        if free_k:
            X = np.column_stack([b, c])
        else:
            y = y - c
            X = b[:, None]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = temp[0] * a + X @ coef + (0 if free_k else c)
        rmse = float(np.sqrt(np.mean((pred - temp) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = dict(r_th=float(r_th), t_amb=float(coef[0]),
                        k=float(coef[1]) if free_k else 1.0, rmse=rmse, pred=pred)
    return best


# ------------------------------------------------------------ data access
def cycle_arrays(z, idx):
    """Raw signals of the idx-th stored cycle (offset arrays from V1 Stage 2a)."""
    def seg(name):
        o = z[name + "_offsets"]
        return z[name][o[idx]:o[idx + 1]].astype(float)
    return seg("raw_t") * 60.0, seg("raw_I") * NOMINAL_AH, seg("raw_T")


def select_cells(d, batches, n_cells, seed):
    """Severson cells of the allowed batches; random draw of n_cells with a fixed seed.
    Batch = first 10 characters of 'source' in each cell file's meta data."""
    pool = []
    for p in sorted((d / "cells").glob("*.npz")):
        meta = json.loads(str(np.load(p)["meta_json"]))
        if meta.get("source", "")[:10] in batches:
            pool.append(p.stem)
    if not pool:
        sys.exit(f"ERROR: no cells of batches {batches} found")
    rng = np.random.default_rng(seed)
    return pool, sorted(rng.choice(pool, size=min(n_cells, len(pool)), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--cells", type=int, default=24)
    ap.add_argument("--cycles", type=int, nargs="+", default=[10, 50, 100, 200, 300])
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--batches", nargs="+", default=SOURCE_BATCHES)
    args = ap.parse_args()

    d = args.data_dir
    for p in [d / "cells", d / "s2c1c_thermal_features.csv", d / "s2c2_features.csv"]:
        if not p.exists():
            sys.exit(f"ERROR: not found: {p}")
    therm = pd.read_csv(d / "s2c1c_thermal_features.csv", usecols=["output_id", "cycle", "temp_valid"])
    valid = set(map(tuple, therm[therm.temp_valid == 1][["output_id", "cycle"]].values))
    pol = (pd.read_csv(d / "s2c2_features.csv", usecols=["output_id", "C1", "Q1", "C2"])
             .groupby("output_id").first())
    cells, chosen = select_cells(d, args.batches, args.cells, args.seed)
    log(f"batches {args.batches}: cells available {len(cells)}, chosen {len(chosen)} (seed {args.seed}); cycles {args.cycles}")
    log(f"constants: m = {M_KG} kg, cp = {CP} J/(kg K); R_th grid {RTH_GRID[0]:.1f}-{RTH_GRID[-1]:.0f} K/W")

    rows, examples = [], []
    for cid in chosen:
        z = np.load(d / "cells" / f"{cid}.npz")
        cyc = z["summary_cycle"]
        for want in args.cycles:
            hit = np.where(cyc == want)[0]
            if len(hit) == 0 or (cid, want) not in valid or bool(z["after_eol"][hit[0]]):
                continue
            idx = hit[0]
            t_s, i_a, temp = cycle_arrays(z, idx)
            r_int = float(z["summary_IR"][idx])
            if len(t_s) < 100 or not np.isfinite(r_int) or r_int <= 0 or np.any(np.diff(t_s) > 120):
                continue                                   # short, no IR, or logging gap > 2 min
            ch, dis = i_a > 0.05 * NOMINAL_AH, i_a < -0.05 * NOMINAL_AH
            for variant, free_k in [("A", False), ("B", True)]:
                f = fit_cycle(t_s, i_a, temp, r_int, free_k)
                rows.append(dict(cell=cid, cycle=want, variant=variant, R_th=f["r_th"], T_amb=f["t_amb"],
                                 k=f["k"], rmse_K=f["rmse"], R_int=r_int,
                                 C1=pol.C1.get(cid, np.nan), C2=pol.C2.get(cid, np.nan),
                                 T_meas_charge=float(temp[ch].mean()), T_model_charge=float(f["pred"][ch].mean()),
                                 T_meas_dis=float(temp[dis].mean()), T_model_dis=float(f["pred"][dis].mean()),
                                 at_rth_edge=f["r_th"] in (RTH_GRID[0], RTH_GRID[-1])))
                if variant == "A" and len(examples) < 4 and want == 100:
                    examples.append((cid, want, t_s, temp, f["pred"], i_a))
    if not rows:
        sys.exit("ERROR: no cycle could be fitted - check the data directory and temp_valid flags.")
    fits = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    fits.to_csv(OUT / "p1_fits.csv", index=False)

    log()
    for v in ["A", "B"]:
        f = fits[fits.variant == v]
        q = f.R_th.quantile([.1, .5, .9]).round(2).tolist()
        log(f"Variant {v}: {len(f)} cycles from {f.cell.nunique()} cells")
        log(f"  R_th [K/W]  10/50/90 %: {q}   at grid edge: {int(f.at_rth_edge.sum())}")
        log(f"  fit RMSE [K] 10/50/90 %: {f.rmse_K.quantile([.1, .5, .9]).round(3).tolist()}")
        if v == "B":
            log(f"  heat factor k 10/50/90 %: {f.k.quantile([.1, .5, .9]).round(2).tolist()}")
        err_c = (f.T_model_charge - f.T_meas_charge).abs().median()
        err_d = (f.T_model_dis - f.T_meas_dis).abs().median()
        log(f"  median |model - measured| mean T: charge {err_c:.2f} K, discharge {err_d:.2f} K")
        sp = f[["R_th", "C1"]].corr(method="spearman").iloc[0, 1]
        log(f"  Spearman(R_th, C1 charge rate) = {sp:.2f}  (over all cells; may be mixed with batch effects - check within each batch)")

    a = fits[fits.variant == "A"]
    rth_med = float(a.R_th.median())
    cell_sum = (a.groupby("cell").agg(R_th=("R_th", "median"), C1=("C1", "first"), C2=("C2", "first"),
                                      T_meas_charge=("T_meas_charge", "median"),
                                      T_meas_dis=("T_meas_dis", "median"),
                                      dT_charge=("T_meas_charge", lambda s: np.nan)).reset_index())
    rise = a.assign(rise_c=a.T_meas_charge - a.T_amb, rise_d=a.T_meas_dis - a.T_amb).groupby("cell")
    cell_sum["rise_charge_K"] = rise.rise_c.median().values
    cell_sum["rise_discharge_K"] = rise.rise_d.median().values
    cell_sum = cell_sum.drop(columns="dT_charge")
    cell_sum.to_csv(OUT / "p1_cell_summary.csv", index=False)
    log()
    log(f"Variant A median (comparison only; variant B is the decided variant): R_th = {rth_med:.2f} K/W, "
        f"time constant tau = {M_KG*CP*rth_med/60:.1f} min")
    log("Condition for TL-C (physics similarity): spread of the temperature rise during CHARGE across Severson cells")
    log(f"  rise during charge   [K] min/median/max: {cell_sum.rise_charge_K.min():.2f} / "
        f"{cell_sum.rise_charge_K.median():.2f} / {cell_sum.rise_charge_K.max():.2f}")
    log(f"  rise during discharge[K] min/median/max: {cell_sum.rise_discharge_K.min():.2f} / "
        f"{cell_sum.rise_discharge_K.median():.2f} / {cell_sum.rise_discharge_K.max():.2f}")
    sp = cell_sum[["rise_charge_K", "C1"]].corr(method="spearman").iloc[0, 1]
    log(f"  Spearman(charge rise, C1) = {sp:.2f}  (clearly > 0 = faster charging heats more -> cells are distinguishable)")

    # ------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(examples), 1, figsize=(8, 2.6 * max(len(examples), 1)), squeeze=False)
        for ax, (cid, cy, t_s, temp, pred, i_a) in zip(axs[:, 0], examples):
            ax.plot(t_s / 60, temp, label="measured T")
            ax.plot(t_s / 60, pred, "--", label="model T (variant A)")
            ax2 = ax.twinx(); ax2.plot(t_s / 60, i_a / NOMINAL_AH, color="grey", lw=0.6); ax2.set_ylabel("C-rate")
            ax.set_title(f"{cid}, cycle {cy}"); ax.set_ylabel("T [degC]"); ax.legend(loc="upper left", fontsize=7)
        axs[-1, 0].set_xlabel("time in cycle [min]")
        fig.tight_layout(); fig.savefig(OUT / "p1_fit_examples.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(a.R_th, bins=30); ax.axvline(rth_med, color="k", ls="--", label=f"median {rth_med:.1f}")
        ax.set_xlabel("fitted R_th [K/W]"); ax.set_ylabel("cycles"); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / "p1_rth_hist.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(a.C1, a.R_th, s=10); ax.set_xlabel("first charge step C1 [C-rate]"); ax.set_ylabel("R_th [K/W]")
        fig.tight_layout(); fig.savefig(OUT / "p1_rth_vs_charge_rate.png", dpi=150); plt.close(fig)
    except Exception as e:                       # figures must never stop the report
        log(f"WARNING: figures not written: {e}")

    b = fits[fits.variant == "B"]
    const = dict(batches=args.batches, n_cells=int(b.cell.nunique()), n_cycles=int(len(b)),
                 k=float(b.k.median()), k_p10=float(b.k.quantile(.1)), k_p90=float(b.k.quantile(.9)),
                 R_th=float(b.R_th.median()), R_int=float(b.R_int.median()),
                 note="P1 variant B medians; read by p1b, p1c, r1 and c_physics_fingerprints")
    (OUT / "p1_constants.json").write_text(json.dumps(const, indent=2))
    log(f"\nconstants for the next steps (variant B medians): k = {const['k']:.3f} "
        f"(10-90 %: {const['k_p10']:.2f}-{const['k_p90']:.2f}), R_th = {const['R_th']:.2f} K/W, "
        f"R_int = {const['R_int']*1000:.2f} mOhm  -> saved to p1_constants.json")
    (OUT / "p1_report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUT / "p1_settings.json").write_text(json.dumps(dict(vars(args), data_dir=str(d), M_KG=M_KG, CP=CP,
                                                          R_th_median_A=rth_med), indent=2))
    print(f"\nsaved: {OUT}")


if __name__ == "__main__":
    main()
