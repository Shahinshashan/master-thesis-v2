"""
s0_inspect_hust_structure.py  -  Thesis V2, target dataset HUST (Ma et al. 2022)

PURPOSE (engineering meaning)
    Before we design anything, we must know HOW the target data is stored:
    which files exist, which variables (fields) each cell file contains,
    their data types and units. This is like reading the data sheet of a
    measurement system before using its signals.

STRICT RULE (Correction A, pre-registration)
    This script must NOT reveal how the target cells age. Therefore it
    prints NO measured numbers and NO lengths of long series (a series
    length = number of cycles = cycle life, which is an outcome).
    It prints only: names, data types, and short text labels.

SAFETY
    .pkl ("pickle") files can run code when opened. This script therefore
      Step 1: scans one file WITHOUT executing it (pickletools) and lists
              which Python libraries/objects the file needs;
      Step 2: opens it ONLY if all of those come from a small allow-list
              (Python built-ins, numpy, pandas), using a restricted loader
              that refuses anything else.

HOW TO RUN (VS Code terminal, project .venv active)
    python code/s0_inspect_hust_structure.py
OUTPUT
    Printed report + the same text saved to outputs/s0_hust_structure/report.txt
    (no figure: a figure here would have to show target data, which the
    rule above forbids).
"""

import pickle
import pickletools
import sys
from pathlib import Path

# ---------------------------------------------------------------- settings
# Location of the extracted HUST files (change only if you move the data).
DATA_DIR = Path(r"D:\Master's Thesis\Thesis_V2\target_hust\our_data")
# The one cell file that is opened in Step 2 (first file of group 1).
EXAMPLE_FILE = "1-1.pkl"
# Containers longer than this have their length hidden (could be cycle life).
MAX_SHOWN_LEN = 20
# Libraries a file may use. Everything else -> stop, do not open.
ALLOWED_PREFIXES = ("builtins", "copyreg", "collections", "datetime",
                    "_codecs", "numpy", "pandas")

# Output folder: <project>/outputs/s0_hust_structure  (script is in <project>/code)
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "s0_hust_structure"
report_lines = []


def log(text=""):
    """Print a line and keep it for the saved report."""
    print(text)
    report_lines.append(str(text))


# ------------------------------------------------- part 0: file inventory
def inventory():
    log("=== PART 0: file inventory ===")
    if not DATA_DIR.is_dir():
        log(f"ERROR: folder not found: {DATA_DIR}")
        sys.exit(1)
    files = sorted(DATA_DIR.glob("*.pkl"))
    names = {f.stem for f in files}
    log(f"folder: {DATA_DIR}")
    log(f"number of .pkl files: {len(files)}  (Mendeley description: 77 cells)")
    other = [p.name for p in DATA_DIR.iterdir() if p.suffix != ".pkl"]
    log(f"other files/folders in it: {other if other else 'none'}")
    # File names look like '<group>-<number>'. Check which of 1..10 x 1..8 are absent.
    expected = {f"{a}-{b}" for a in range(1, 11) for b in range(1, 9)}
    log(f"names missing from the 10 x 8 pattern: {sorted(expected - names)}")
    log(f"names outside that pattern: {sorted(names - expected) or 'none'}")
    sizes = [f.stat().st_size / 1e6 for f in files]
    log(f"file size range: {min(sizes):.0f} - {max(sizes):.0f} MB")
    log()


# ------------------------------------- part 1: scan without executing
def scan_without_executing(path):
    """List every library object ('global') the pickle would load.
    pickletools only READS the instruction list; nothing is executed."""
    log(f"=== PART 1: safe scan of {path.name} (nothing executed) ===")
    # A pickle is a list of small instructions. A library object is requested
    # either by GLOBAL "module name" or by STACK_GLOBAL, which takes the two
    # texts pushed just before it. Texts can also be re-used from the pickle's
    # internal memory ("memo"), so the memo is followed as well.
    needed = set()
    memo = {}                    # memory slot -> text (or None if not a text)
    recent = []                  # texts pushed directly before the current instruction
    last_pushed = None
    memo_ops = ("MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT")
    with open(path, "rb") as fh:
        for opcode, arg, _pos in pickletools.genops(fh):
            op = opcode.name
            if op in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"):
                last_pushed = arg
                recent = (recent + [arg])[-2:]
            elif op in ("GET", "BINGET", "LONG_BINGET"):
                last_pushed = memo.get(arg)
                recent = (recent + [last_pushed])[-2:]
            elif op == "MEMOIZE":
                memo[len(memo)] = last_pushed
            elif op in memo_ops:
                memo[arg] = last_pushed
            elif op == "FRAME":
                pass
            elif op == "GLOBAL":                          # old style: "module name"
                needed.add(arg.replace(" ", "."))
                last_pushed, recent = None, []
            elif op == "STACK_GLOBAL":
                if len(recent) == 2 and all(isinstance(s, str) for s in recent):
                    needed.add(f"{recent[0]}.{recent[1]}")
                else:
                    needed.add("UNREADABLE-object (treated as not allowed)")
                last_pushed, recent = None, []
            else:
                last_pushed, recent = None, []
    for item in sorted(needed):
        log(f"  needs: {item}")
    bad = [n for n in needed if not n.startswith(ALLOWED_PREFIXES)]
    log(f"objects outside the allow-list: {bad if bad else 'none'}")
    log()
    return bad


# ----------------------------------------- part 2: restricted opening
class RestrictedUnpickler(pickle.Unpickler):
    """Opens a pickle but refuses any object not on the allow-list."""
    def find_class(self, module, name):
        if module.startswith(ALLOWED_PREFIXES):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def describe(obj, name="file", indent=0):
    """Print the STRUCTURE of obj: names and types only, never measured values."""
    pad = "  " * indent
    tname = type(obj).__module__ + "." + type(obj).__qualname__
    if indent > 6:
        log(f"{pad}{name}: {tname} (deeper levels not shown)")
        return
    if isinstance(obj, dict):
        keys = list(obj.keys())
        if len(keys) > MAX_SHOWN_LEN:
            log(f"{pad}{name}: dict with MANY keys (count hidden); first 3 keys: {keys[:3]}")
            describe(obj[keys[0]], f"[{keys[0]!r}] (example entry)", indent + 1)
        else:
            log(f"{pad}{name}: dict with keys {keys}")
            for k in keys:
                describe(obj[k], f"[{k!r}]", indent + 1)
    elif isinstance(obj, (list, tuple)):
        n = "MANY (count hidden)" if len(obj) > MAX_SHOWN_LEN else len(obj)
        log(f"{pad}{name}: {tname}, entries: {n}")
        if len(obj) > 0:
            describe(obj[0], "[0] (example entry)", indent + 1)
    elif isinstance(obj, str):
        log(f"{pad}{name}: text = {obj[:100]!r}")
    elif hasattr(obj, "columns") and hasattr(obj, "dtypes"):          # pandas table
        log(f"{pad}{name}: pandas table, rows hidden, columns:")
        for col, dt in obj.dtypes.items():
            log(f"{pad}    - {col!r}  ({dt})")
    elif hasattr(obj, "dtype") and hasattr(obj, "ndim"):              # numpy array / pandas series
        log(f"{pad}{name}: {tname}, dtype={obj.dtype}, dimensions={obj.ndim}, length hidden")
    else:
        log(f"{pad}{name}: {tname} (value hidden)")


def open_and_describe(path):
    log(f"=== PART 2: structure of {path.name} (names and types only) ===")
    try:
        with open(path, "rb") as fh:
            data = RestrictedUnpickler(fh).load()
    except ModuleNotFoundError as e:
        log(f"STOP: a library is not installed in this environment: {e}")
        log("      -> send me this line; we install exactly that package.")
        return
    except Exception as e:                        # version mismatch, blocked object, ...
        log(f"STOP: file could not be opened: {type(e).__name__}: {e}")
        return
    describe(data)
    log()


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    log(f"Python {sys.version.split()[0]}")
    for lib in ("numpy", "pandas"):
        try:
            mod = __import__(lib)
            log(f"{lib} {mod.__version__} installed")
        except ImportError:
            log(f"{lib} NOT installed")
    log()
    inventory()
    example = DATA_DIR / EXAMPLE_FILE
    blocked = scan_without_executing(example)
    if blocked:
        log("STOP: file needs objects outside the allow-list; not opened. Send me this report.")
    else:
        open_and_describe(example)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nreport saved to: {OUT_DIR / 'report.txt'}")
