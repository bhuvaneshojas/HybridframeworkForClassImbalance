#!/usr/bin/env python3
"""mine_git.py — build a labelled training set for YOUR project from its git history.

For each snapshot (release) it measures every function with the NASA metrics
(codemetrics) and labels it defective if a later bug-fix commit (within the
window up to the next snapshot) changed it. The result trains a model with
train.py, which then predicts the next release with predict.py.

Usage
-----
# releases as tags: label v1.0 with fixes up to v1.1, v1.1 with fixes up to v1.2
python mine_git.py --repo ../myproject --releases v1.0,v1.1 --until v1.2 \\
    --out data/myproject_train.csv

# no tags: snapshot the code as it was 180 days ago, label with fixes since then
python mine_git.py --repo ../myproject --window_days 180 --out data/myproject_train.csv

Then:
python train.py   --dataset MYPROJECT --data_path data/myproject_train.csv
python predict.py --model saved_models/myproject.afsgan.zip --input ../myproject/src
"""

import os
import sys
import time
import argparse
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from codemetrics import write_csv  # noqa: E402
from codemetrics.history import HISTORY_COLUMNS, add_history  # noqa: E402
from codemetrics.git import (  # noqa: E402
    FIX_PATTERN, EXCLUDE_PATTERN, MAX_FUNCTIONS_PER_FIX, GitError, commit_before, fix_commits, functions_touched,
    git, resolve, snapshot_rows,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Label functions defective/clean from git history")
    p.add_argument("--repo", required=True, help="path to a git repository")
    p.add_argument("--releases", default=None,
                   help="comma-separated snapshot revisions (tags/branches/SHAs), oldest first")
    p.add_argument("--until", default="HEAD", help="end of the last labelling window (default HEAD)")
    p.add_argument("--window_days", type=int, default=180,
                   help="without --releases: snapshot this many days before --until")
    p.add_argument("--out", default=None, help="default: data/<repo name>_train.csv")
    p.add_argument("--subdir", default=None, help="only measure files under this repo folder")
    p.add_argument("--include_tests", action="store_true", help="also measure test code")
    p.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                   help="skip paths matching this glob (repeatable), e.g. 'docs/*'")
    p.add_argument("--fix_pattern", default=FIX_PATTERN, help="regex marking bug-fix commits")
    p.add_argument("--exclude_pattern", default=EXCLUDE_PATTERN,
                   help="regex on the subject that disqualifies a commit (typo, docs, ...)")
    p.add_argument("--max_functions_per_fix", type=int, default=MAX_FUNCTIONS_PER_FIX,
                   help="ignore 'fix' commits that touch more functions than this (sweeping "
                        "refactors); 0 = no limit")
    p.add_argument("--history_days", type=int, default=365,
                   help="add history metrics (changes, churn, authors, past fixes, file age) "
                        "from the N days BEFORE each snapshot; 0 = code metrics only")
    p.add_argument("--loc_total", default="code", choices=["code", "span"],
                   help="LOC_TOTAL convention (keep the same for training and prediction)")
    return p.parse_args(argv)


def mine(a, log=print):
    repo = os.path.abspath(a.repo)
    if a.releases:
        snaps = [s.strip() for s in a.releases.split(",") if s.strip()]
    else:
        end_ts = int(git(repo, "log", "-1", "--format=%ct", a.until).decode().strip())
        end_date = datetime.datetime.fromtimestamp(end_ts)
        when = (end_date - datetime.timedelta(days=a.window_days)).strftime("%Y-%m-%d")
        snaps = [commit_before(repo, when, a.until)]
        log(f"Snapshot: last commit before {when} ({snaps[0][:10]}), window {a.window_days} days")
    ends = snaps[1:] + [a.until]

    all_rows, cache, hist_cache = [], {}, {}
    for snap, end in zip(snaps, ends):
        t0 = time.time()
        s_sha, e_sha = resolve(repo, snap), resolve(repo, end)
        errors = []
        rows = snapshot_rows(repo, s_sha, a.loc_total, a.include_tests, a.exclude,
                             a.subdir, errors)
        fixes = fix_commits(repo, s_sha, e_sha, a.fix_pattern, a.exclude_pattern)
        hits, sweeping = {}, 0
        for sha, _subject in fixes:
            if sha not in cache:
                try:
                    cache[sha] = functions_touched(repo, sha, a.loc_total, a.include_tests,
                                                   a.exclude)
                except GitError:
                    cache[sha] = set()
            if a.max_functions_per_fix and len(cache[sha]) > a.max_functions_per_fix:
                sweeping += 1  # mass reformat / rename / annotation, not a fix
                continue
            for mod in cache[sha]:
                hits[mod] = hits.get(mod, 0) + 1
        if a.history_days > 0:
            add_history(repo, s_sha, rows, days=a.history_days, loc_total=a.loc_total,
                        include_tests=a.include_tests, exclude=a.exclude,
                        fix_pattern=a.fix_pattern, exclude_pattern=a.exclude_pattern,
                        max_functions=a.max_functions_per_fix, cache=hist_cache)
        n_def = 0
        for r in rows:
            k = hits.get(r["module"], 0)
            r["release"] = snap
            r["fix_commits"] = k
            r["defective"] = "Y" if k else "N"
            n_def += bool(k)
        log(f"{snap} -> {end}: {len(rows)} functions, {len(fixes)} bug-fix commits, "
            f"{n_def} defective ({100 * n_def / max(len(rows), 1):.1f}%)"
            f"{f', {sweeping} sweeping commits ignored' if sweeping else ''}"
            f"{f', {len(errors)} unparsable files' if errors else ''}  ({time.time() - t0:.0f}s)")
        all_rows.extend(rows)
    return all_rows


def main(argv=None):
    a = parse_args(argv)
    try:
        rows = mine(a)
    except GitError as e:
        raise SystemExit(f"git error: {e}")
    if not rows:
        raise SystemExit("No supported source files found (C, C++, Java, C#, JS/TS, Go, Python).")
    out = a.out or os.path.join("data", f"{os.path.basename(os.path.abspath(a.repo))}_train.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    extra = ["release", "fix_commits"] + (HISTORY_COLUMNS if a.history_days > 0 else [])
    write_csv(rows, out, extra_columns=extra, label_column="defective")
    n_def = sum(r["defective"] == "Y" for r in rows)
    print(f"\nWrote {out}: {len(rows)} functions, {n_def} defective "
          f"({100 * n_def / len(rows):.1f}%)")
    if n_def < 10:
        print("Warning: very few defective functions — widen the window (--window_days, more "
              "--releases) or adjust --fix_pattern before training.")
    else:
        name = os.path.splitext(os.path.basename(out))[0].replace("_train", "").upper()
        print(f"Next: python train.py --dataset {name} --data_path {out}")
    return out


if __name__ == "__main__":
    main()
