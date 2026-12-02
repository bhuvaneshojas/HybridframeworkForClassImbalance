"""Git helpers: measure a past revision without checking it out, and find which
functions bug-fix commits changed (an SZZ-style labelling).

Labelling rule for a snapshot (release) R and a window (R, NEXT]:
  * a commit in R..NEXT is a *bug fix* if its message matches FIX_PATTERN
    (and not EXCLUDE_PATTERN);
  * the functions a fix changed are found by mapping the lines it deleted or
    modified (and insertion points) onto the functions of the file *before* the
    fix (the fix's parent);
  * a function of R is *defective* if a fix in the window changed it (matched by
    file path + qualified function name);
  * fixes that touch more than MAX_FUNCTIONS_PER_FIX functions are ignored as
    sweeping changes (a usual SZZ refinement).

This is the standard approximation used to build defect datasets from history;
it misses bugs fixed without a "fix"-like message and functions renamed between
R and the fix.
"""

import re
import subprocess

from codemetrics import extract_source, wanted

FIX_PATTERN = (r"\b(fix(e[sd])?|fixing|bug(s|fix)?|defect|fault|crash(es|ed)?|hotfix|patch(ed)?|"
               r"repair(s|ed)?|resolve[sd]?|regression|broken|incorrect|wrong|error)\b")
# Commits that change more functions than this are treated as sweeping changes
# (reformatting, renames, type annotations), not as fixes of each function.
MAX_FUNCTIONS_PER_FIX = 30
EXCLUDE_PATTERN = r"\b(typo|typos|spelling|whitespace|format(ting)?|lint|readme|docs?|comment)\b"


class GitError(RuntimeError):
    pass


def git(repo, *args, input_bytes=None):
    p = subprocess.run(["git", "-C", repo, *args], input=input_bytes, capture_output=True)
    if p.returncode != 0:
        raise GitError(f"git {' '.join(args[:3])}...: {p.stderr.decode('utf-8', 'replace').strip()}")
    return p.stdout


def resolve(repo, rev):
    return git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").decode().strip()


def commit_before(repo, date, ref="HEAD"):
    out = git(repo, "rev-list", "-1", f"--before={date}", ref).decode().strip()
    if not out:
        raise GitError(f"no commit before {date} on {ref}")
    return out


def list_files(repo, rev):
    out = git(repo, "ls-tree", "-r", "-z", "--name-only", rev)
    return [p for p in out.decode("utf-8", "replace").split("\0") if p]


def read_blobs(repo, rev, paths):
    """{path: text} for the given paths at ``rev`` (one `git cat-file --batch`)."""
    if not paths:
        return {}
    req = "".join(f"{rev}:{p}\n" for p in paths).encode("utf-8")
    out = git(repo, "cat-file", "--batch", input_bytes=req)
    res, pos = {}, 0
    for p in paths:
        nl = out.index(b"\n", pos)
        header = out[pos:nl].decode("utf-8", "replace").split()
        pos = nl + 1
        if len(header) < 3 or header[1] == "missing":
            continue
        size = int(header[2])
        data = out[pos:pos + size]
        pos += size + 1
        if size > 2_000_000:
            continue
        try:
            res[p] = data.decode("utf-8")
        except UnicodeDecodeError:
            res[p] = data.decode("latin-1")
    return res


def _measure(files, loc_total, errors):
    rows = []
    for path, src in files.items():
        try:
            rows.extend(extract_source(src, path, loc_total))
        except (SyntaxError, ValueError, RecursionError, IndexError) as e:
            if errors is not None:
                errors.append((path, f"{type(e).__name__}: {e}"))
    return rows


def snapshot_rows(repo, rev, loc_total="code", include_tests=False, exclude=(), subdir=None,
                  errors=None):
    """Metrics rows for every supported file of the repository at ``rev``."""
    paths = [p for p in list_files(repo, rev)
             if (subdir is None or p.startswith(subdir.rstrip("/") + "/"))
             and wanted(p, include_tests, exclude)]
    return _measure(read_blobs(repo, rev, paths), loc_total, errors)


def fix_commits(repo, since, until, pattern=FIX_PATTERN, exclude_pattern=EXCLUDE_PATTERN):
    """[(sha, subject)] of non-merge commits in since..until whose message looks
    like a bug fix."""
    rng = f"{since}..{until}" if since else until
    out = git(repo, "log", "--no-merges", "--format=%H%x00%s%x00%b%x1e", rng)
    fix_re = re.compile(pattern, re.I)
    ex_re = re.compile(exclude_pattern, re.I) if exclude_pattern else None
    res = []
    for rec in out.decode("utf-8", "replace").split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, subject, body = (rec.split("\x00") + ["", ""])[:3]
        msg = f"{subject}\n{body}"
        if fix_re.search(msg) and not (ex_re and ex_re.search(subject)):
            res.append((sha.strip(), subject.strip()))
    return res


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")


def changed_old_lines(repo, sha):
    """{old path: set of line numbers in the parent version} touched by ``sha``."""
    out = git(repo, "diff", "-U0", "--no-color", "--no-ext-diff", "-M", f"{sha}^", sha)
    res, cur = {}, None
    for raw in out.decode("utf-8", "replace").splitlines():
        if raw.startswith("--- "):
            p = raw[4:].strip()
            cur = None if p == "/dev/null" else (p[2:] if p.startswith("a/") else p)
            if cur is not None:
                res.setdefault(cur, set())
        elif raw.startswith("@@") and cur is not None:
            m = _HUNK.match(raw)
            if not m:
                continue
            a, b = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            if b == 0:  # pure insertion after line a
                res[cur].update({max(a, 1), a + 1})
            else:
                res[cur].update(range(a, a + b))
    return res


def function_changes(repo, sha, loc_total="code", include_tests=False, exclude=()):
    """{module id (path::function): number of its lines a commit changed}, mapped
    onto the functions of the file before the commit."""
    changed = {p: ls for p, ls in changed_old_lines(repo, sha).items()
               if wanted(p, include_tests, exclude)}
    if not changed:
        return {}
    files = read_blobs(repo, f"{sha}^", list(changed))
    out = {}
    for row in _measure(files, loc_total, None):
        lines = changed.get(row["file"], ())
        n = sum(1 for ln in lines if row["start_line"] <= ln <= row["end_line"])
        if n:
            out[row["module"]] = n
    return out


def functions_touched(repo, sha, loc_total="code", include_tests=False, exclude=()):
    """Module ids (path::function) whose body a commit changed."""
    return set(function_changes(repo, sha, loc_total, include_tests, exclude))
