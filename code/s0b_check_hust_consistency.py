"""
s0b_check_hust_consistency.py  -  Thesis V2, target dataset HUST (Ma et al. 2022)

PURPOSE (engineering meaning)
    s0 showed the layout of ONE cell file (1-1.pkl). Before writing any
    processing code we must know that ALL 77 files follow the same layout,
    use the same units and labels, and have no gaps or broken values.
    This is the "check every sensor channel before the test" step.

STRICT RULE (Correction A, pre-registration)
    Still structure only. Nothing here reveals ageing behaviour:
    - no capacity, current or voltage values are printed,
    - no number of cycles (that would be cycle life),
    - the fields 'rul' and 'dq' are checked ONLY for their keys and data
      type, their values are never read out.
    Printed are: yes/no checks, column names, text labels, time step,
    and the sign (+/-/0) of the current per status label (to learn the
    sign convention: is discharge current negative?).

SAFETY
    Files are opened with a loader that accepts ONLY the exact library
    objects s0 found in 1-1.pkl (plus their newer numpy names). Anything
    else is refused and reported; that file is then not opened.

HOW TO RUN (VS Code terminal, project .venv active)
    python code/s0b_check_hust_consistency.py
    Runtime: a few minutes (77 files x ~50 MB, opened one after another).
OUTPUT (folder outputs/s0b_hust_consistency/)
    per_file_checks.csv  one row per cell file, yes/no checks
    report.txt           summary (the same text that is printed)
    No figure: any plot would have to show target data (rule above).
"""

import csv
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- settings
DATA_DIR = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\our_data")
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "s0b_hust_consistency"
EXPECTED_COLUMNS = ["Status", "Cycle number", "Current (mA)", "Voltage (V)",
                    "Capacity (mAh)", "Time (s)"]          # as found by s0 in 1-1.pkl

# Exact objects allowed (from s0, Part 1). numpy 2 renamed numpy.core -> numpy._core.
ALLOWED = {
    ("builtins", "slice"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("pandas.core.frame", "DataFrame"),
    ("pandas.core.indexes.base", "Index"), ("pandas.core.indexes.base", "_new_Index"),
    ("pandas.core.indexes.range", "RangeIndex"),
    ("pandas.core.internals.managers", "BlockManager"),
}
report_lines = []


def log(text=""):
    print(text)
    report_lines.append(str(text))


class StrictUnpickler(pickle.Unpickler):
    """Opens a pickle but refuses every object not in ALLOWED."""
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked object: {module}.{name}")


def sign(x):
    """+ / - / 0 for a number (used only for the current sign convention)."""
    return "+" if x > 0 else "-" if x < 0 else "0"


def check_file(path):
    """Return a dict of yes/no checks for one cell file, plus label info."""
    row = {"file": path.stem}
    with open(path, "rb") as fh:
        data = StrictUnpickler(fh).load()

    # 1) top level: one key, equal to the file name?
    row["top_key_equals_file_name"] = list(data.keys()) == [path.stem]
    cell = data[list(data.keys())[0]]
    row["fields"] = "|".join(map(str, cell.keys()))
    row["fields_as_in_1-1"] = set(cell.keys()) == {"rul", "dq", "data"}
    if not row["fields_as_in_1-1"]:
        return row, Counter(), Counter(), set()

    rul, dq, cyc = cell["rul"], cell["dq"], cell["data"]
    # 2) do rul, dq and data cover exactly the same cycle keys?
    row["same_cycle_keys_in_rul_dq_data"] = set(rul) == set(dq) == set(cyc)
    keys = sorted(cyc)
    # 3) keys are whole numbers 1, 2, 3, ... without gaps?
    row["cycle_keys_1_to_N_no_gaps"] = (all(isinstance(k, int) or hasattr(k, "__index__") for k in keys)
                                       and keys == list(range(1, len(keys) + 1)))
    # 4) data types of rul / dq entries (values themselves are NOT read)
    row["rul_type"] = sorted({type(v).__name__ for v in rul.values()})
    row["dq_type"] = sorted({type(v).__name__ for v in dq.values()})

    status_labels = Counter()          # label -> number of files using it (filled by caller)
    current_sign = Counter()           # (label, sign) occurrences
    time_steps = set()
    cols_ok, cyclecol_ok, time_starts_zero, any_nan, sorted_time = True, True, True, False, True
    for k in keys:
        df = cyc[k]
        if list(df.columns) != EXPECTED_COLUMNS:
            cols_ok = False
            continue
        if not (df["Cycle number"] == k).all():
            cyclecol_ok = False
        t = df["Time (s)"]
        if len(t) and t.iloc[0] != 0:
            time_starts_zero = False
        if len(t) > 1:
            if not t.is_monotonic_increasing:
                sorted_time = False
            time_steps.add(float(t.diff().iloc[1:].median()))
        if df.isna().any().any():
            any_nan = True
        for label, grp in df.groupby("Status"):
            status_labels[label] += 1
            current_sign[(label, sign(float(grp["Current (mA)"].median())))] += 1

    row["columns_as_expected_all_cycles"] = cols_ok
    row["cycle_number_column_equals_key"] = cyclecol_ok
    row["time_starts_at_0_each_cycle"] = time_starts_zero
    row["time_increasing_within_cycle"] = sorted_time
    row["any_missing_values"] = any_nan
    row["median_time_step_s"] = "|".join(f"{s:g}" for s in sorted(time_steps)[:5])
    return row, status_labels, current_sign, time_steps


if __name__ == "__main__":
    t0 = time.time()
    files = sorted(DATA_DIR.glob("*.pkl"),
                   key=lambda p: tuple(int(x) for x in p.stem.split("-")))
    log(f"checking {len(files)} files in {DATA_DIR}")
    rows, labels_all, signs_all, steps_all = [], Counter(), Counter(), set()
    for i, f in enumerate(files, 1):
        try:
            row, labels, signs, steps = check_file(f)
            labels_all.update({lab: 1 for lab in labels})   # count FILES per label
            signs_all.update(signs)
            steps_all |= steps
        except Exception as e:                               # blocked object, broken file, ...
            row = {"file": f.stem, "error": f"{type(e).__name__}: {e}"}
        rows.append(row)
        print(f"  {i:2d}/{len(files)} {f.name} done ({time.time() - t0:.0f} s)")

    # ---------------- summary
    log()
    log("=== SUMMARY over all files ===")
    errors = [r for r in rows if "error" in r]
    log(f"files that could not be opened: {[(r['file'], r['error']) for r in errors] or 'none'}")
    ok_rows = [r for r in rows if "error" not in r]
    checks = ["top_key_equals_file_name", "fields_as_in_1-1", "same_cycle_keys_in_rul_dq_data",
              "cycle_keys_1_to_N_no_gaps", "columns_as_expected_all_cycles",
              "cycle_number_column_equals_key", "time_starts_at_0_each_cycle",
              "time_increasing_within_cycle", "any_missing_values"]
    for c in checks:
        good = (c != "any_missing_values")          # the answer we hope for
        ok = [r["file"] for r in ok_rows if r.get(c) is good]
        bad = [r["file"] for r in ok_rows if r.get(c) is not good]
        log(f"{c}: as hoped ({'yes' if good else 'no'}) in {len(ok)} files; "
            f"NOT as hoped in {len(bad)} files {bad if 0 < len(bad) <= 15 else ''}")
    log(f"rul value types: {sorted({t for r in ok_rows for t in r.get('rul_type', [])})}")
    log(f"dq value types:  {sorted({t for r in ok_rows for t in r.get('dq_type', [])})}")
    log(f"median time steps found (s): {sorted(steps_all)[:10]}{' ...' if len(steps_all) > 10 else ''}")
    log("Status labels (label: number of files that contain it):")
    for lab, n in sorted(labels_all.items(), key=lambda x: -x[1]):
        log(f"  {lab!r}: {n}")
    log("Sign of median current per Status label (label, sign: share of cycle segments):")
    for lab in sorted(labels_all):
        tot = sum(v for (l, s), v in signs_all.items() if l == lab)
        parts = [f"{s} {100 * v / tot:.0f}%" for (l, s), v in sorted(signs_all.items()) if l == lab]
        log(f"  {lab!r}: {', '.join(parts)}")
    log(f"runtime: {time.time() - t0:.0f} s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
    with open(OUT_DIR / "per_file_checks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nsaved: {OUT_DIR}")
