#!/usr/bin/env python3
"""extract_metrics.py — measure source code with the NASA MDP static metrics.

Writes one CSV row per function/method with the same 40 metric columns as the
NASA datasets (LOC_TOTAL, CYCLOMATIC_COMPLEXITY, HALSTEAD_VOLUME, ...), ready for
predict.py. Languages: C, C++, Java, C#, JavaScript, TypeScript, Go, Python.

Usage
-----
python extract_metrics.py ../myproject/src --out data/myproject_now.csv
python extract_metrics.py ../myproject --rev v1.2 --out data/myproject_v1.2.csv   # a past git revision
python extract_metrics.py src/ --model saved_models/kc1.afsgan.zip                # match a model's LOC convention

The numbers follow the NASA definitions but come from this tool, not from the
McCabe IQ tool NASA used; for best results train on your own history
(mine_git.py) so training and prediction use the same tool.
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codemetrics import extract_paths, write_csv  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Extract NASA static code metrics per function")
    p.add_argument("paths", nargs="+", help="source files or folders (or a git repo with --rev)")
    p.add_argument("--out", default="modules_metrics.csv")
    p.add_argument("--rev", default=None, help="measure this git revision of the repo in PATHS[0] "
                                               "without checking it out")
    p.add_argument("--model", default=None,
                   help="a trained bundle: pick its LOC_TOTAL convention and check its columns")
    p.add_argument("--loc_total", default="auto", choices=["auto", "code", "span"],
                   help="code = lines with code (CM1/PC1/MC2); span = all lines (KC1/JM1); "
                        "auto = from --model, else code")
    p.add_argument("--history_days", type=int, default=None,
                   help="add history metrics from the last N days of git history (default: "
                        "365 if --model uses them, else off)")
    p.add_argument("--include_tests", action="store_true", help="also measure test code")
    p.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="skip paths matching this glob (repeatable)")
    return p.parse_args(argv)


def loc_convention(model_path=None, requested="auto"):
    if requested != "auto":
        return requested
    if model_path:
        from models.bundle import read_manifest

        feats = read_manifest(model_path)["feature_names_in"]
        if "LOC_TOTAL" in feats and "NUMBER_OF_LINES" not in feats:
            return "span"
    return "code"


def main(argv=None):
    a = parse_args(argv)
    loc = loc_convention(a.model, a.loc_total)
    errors = []
    if a.rev:
        from codemetrics.git import snapshot_rows

        rows = snapshot_rows(a.paths[0], a.rev, loc, a.include_tests, a.exclude, errors=errors)
    else:
        rows = extract_paths(a.paths, loc, a.include_tests, a.exclude, errors=errors)
    if not rows:
        raise SystemExit("No functions found. Supported: .c .h .cpp .hpp .java .cs .js .jsx .ts "
                         ".tsx .go .py (tests are skipped unless --include_tests).")
    days = a.history_days
    if days is None and a.model:
        from codemetrics.history import needs_history
        from models.bundle import read_manifest

        days = 365 if needs_history(read_manifest(a.model)["feature_names_in"]) else 0
    extra = []
    if days:
        from codemetrics.history import HISTORY_COLUMNS, add_history, history_for_folder

        if a.rev:
            add_history(a.paths[0], a.rev, rows, days=days, loc_total=loc)
        else:
            history_for_folder(a.paths[0], rows, days=days, loc_total=loc)
        extra = HISTORY_COLUMNS
        print(f"Added history metrics from the last {days} days of git history")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_csv(rows, a.out, extra_columns=extra)
    files = len({r["file"] for r in rows})
    langs = sorted({r["language"] for r in rows})
    print(f"Wrote {a.out}: {len(rows)} functions from {files} files ({', '.join(langs)}); "
          f"LOC_TOTAL convention: {loc}")
    for path, msg in errors[:5]:
        print(f"  skipped {path}: {msg}")
    if len(errors) > 5:
        print(f"  ... and {len(errors) - 5} more unparsable files")
    if a.model:
        from models.bundle import read_manifest

        print(f"Next: python predict.py --model {a.model} --input {a.out}")
        info = read_manifest(a.model)["info"]
        if info.get("data_source", "").endswith(".arff"):
            print("Note: this model was trained on NASA data measured by another tool; expect "
                  "weaker predictions than a model trained on your own history (mine_git.py).")
    return rows


if __name__ == "__main__":
    main()
