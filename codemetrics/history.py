"""Process (history) metrics per function from git, for a snapshot revision R.

Only commits in the window (R - days, R] are used — the past of R — so they never
overlap the bug fixes after R that mine_git.py uses as labels.

    HIST_CHANGES        commits that changed the function
    HIST_CHURN          lines of the function those commits changed
    HIST_AUTHORS        distinct authors of those commits
    HIST_PAST_FIXES     of those commits, how many look like bug fixes
    HIST_FILE_AGE_DAYS  days between the file's first commit and R

Change history is consistently a stronger defect predictor than code size and
complexity (Moser et al. 2008; Rahman & Devanbu 2013).
"""

import datetime
import re

from codemetrics.git import (
    EXCLUDE_PATTERN, FIX_PATTERN, MAX_FUNCTIONS_PER_FIX, GitError, function_changes, git,
)

HISTORY_COLUMNS = ["HIST_CHANGES", "HIST_CHURN", "HIST_AUTHORS", "HIST_PAST_FIXES",
                   "HIST_FILE_AGE_DAYS"]


def _commit_time(repo, rev):
    return int(git(repo, "log", "-1", "--format=%ct", rev).decode().strip())


def commits_before(repo, rev, days):
    """[(sha, author, subject)] of non-merge commits in (rev - days, rev]."""
    end = _commit_time(repo, rev)
    since = datetime.datetime.fromtimestamp(end - days * 86400, datetime.timezone.utc)
    out = git(repo, "log", "--no-merges", f"--since={since.strftime('%Y-%m-%dT%H:%M:%SZ')}",
              "--format=%H%x00%an%x00%s", rev)
    res = []
    for line in out.decode("utf-8", "replace").splitlines():
        parts = line.split("\x00")
        if len(parts) >= 3:
            res.append((parts[0], parts[1], parts[2]))
    return res


def file_birth_times(repo, rev):
    """{path: unix time of the commit that first added it} up to rev."""
    out = git(repo, "log", "--diff-filter=A", "--format=%x00%ct", "--name-only", rev)
    births, ts = {}, None
    for line in out.decode("utf-8", "replace").splitlines():
        if line.startswith("\x00"):
            ts = int(line[1:])
        elif line.strip() and ts is not None:
            births[line.strip()] = ts  # log runs newest -> oldest: last write = first add
    return births


def git_prefix(path):
    """Path of ``path`` relative to the top of its git repository ('' at the top)."""
    return git(path, "rev-parse", "--show-prefix").decode().strip()


def add_history(repo, rev, rows, days=365, prefix="", loc_total="code", include_tests=False,
                exclude=(), fix_pattern=FIX_PATTERN, exclude_pattern=EXCLUDE_PATTERN,
                max_functions=MAX_FUNCTIONS_PER_FIX, cache=None):
    """Add the HISTORY_COLUMNS to metrics rows measured at ``rev``.

    ``prefix`` maps the rows' relative file paths to repository paths when the
    code was measured from a sub-folder. ``cache`` (dict) reuses per-commit
    results across calls. Sweeping commits (> max_functions functions) are skipped.
    """
    cache = {} if cache is None else cache
    fix_re = re.compile(fix_pattern, re.I)
    ex_re = re.compile(exclude_pattern, re.I) if exclude_pattern else None
    stats = {}
    for sha, author, subject in commits_before(repo, rev, days):
        if sha not in cache:
            try:
                cache[sha] = function_changes(repo, sha, loc_total, include_tests, exclude)
            except GitError:  # e.g. the root commit has no parent
                cache[sha] = {}
        ch = cache[sha]
        if max_functions and len(ch) > max_functions:
            continue
        is_fix = bool(fix_re.search(subject)) and not (ex_re and ex_re.search(subject))
        for mod, n in ch.items():
            s = stats.setdefault(mod, {"c": 0, "l": 0, "a": set(), "f": 0})
            s["c"] += 1
            s["l"] += n
            s["a"].add(author)
            s["f"] += is_fix
    births = file_birth_times(repo, rev)
    now = _commit_time(repo, rev)
    for r in rows:
        key = prefix + r["module"]
        s = stats.get(key, {"c": 0, "l": 0, "a": (), "f": 0})
        r["HIST_CHANGES"] = s["c"]
        r["HIST_CHURN"] = s["l"]
        r["HIST_AUTHORS"] = len(s["a"])
        r["HIST_PAST_FIXES"] = s["f"]
        b = births.get(prefix + r["file"])
        r["HIST_FILE_AGE_DAYS"] = round((now - b) / 86400, 1) if b else 0.0
    return rows


def needs_history(feature_names):
    return any(f in HISTORY_COLUMNS for f in feature_names)


def history_for_folder(folder, rows, days=365, loc_total="code"):
    """Add history metrics (as of HEAD) to rows measured from a folder inside a git
    working tree. Raises GitError if the folder is not in a git repository."""
    import os

    base = folder if os.path.isdir(folder) else os.path.dirname(os.path.abspath(folder))
    top = git(base, "rev-parse", "--show-toplevel").decode().strip()
    prefix = git_prefix(base)
    return add_history(top, "HEAD", rows, days=days, prefix=prefix, loc_total=loc_total)
