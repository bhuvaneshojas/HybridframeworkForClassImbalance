"""codemetrics — compute NASA MDP static code metrics from source code.

    from codemetrics import extract_paths, write_csv
    rows = extract_paths(["../myproject/src"])
    write_csv(rows, "modules.csv")

One row per function / method ("module" in NASA terms) with the columns of
META_COLUMNS (module id, file, function, lines, language) followed by the 40
METRIC_COLUMNS named exactly as in the NASA datasets, so the output can be scored
by predict.py or labelled by mine_git.py and used for training.

Supported: C, C++, Java, C#, JavaScript, TypeScript, Go (codemetrics.clike) and
Python (codemetrics.pyfile).
"""

import csv
import fnmatch
import os
import re

from codemetrics.common import METRIC_COLUMNS, META_COLUMNS

LANG_BY_EXT = {
    ".c": "c", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".c++": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp", ".ino": "cpp",
    ".java": "java", ".cs": "csharp", ".go": "go",
    ".js": "js", ".jsx": "js", ".mjs": "js", ".cjs": "js",
    ".ts": "ts", ".tsx": "ts", ".mts": "ts", ".cts": "ts",
    ".py": "python",
}
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "vendor", "third_party", "thirdparty",
             "external", "build", "dist", "target", "out", "bin", "obj", "__pycache__",
             ".venv", "venv", "env", "site-packages", ".tox", ".idea", ".vscode", "coverage",
             ".next", ".gradle", "Pods", "generated"}
_TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "testing", "unittest",
              "unittests", "androidtest", "testdata"}
_TEST_FILE = re.compile(r"(^test_.*\.py$|_test\.\w+$|\.test\.\w+$|\.spec\.\w+$|"
                        r"(Test|Tests|IT)\.(java|cs|kt)$|_tests?\.(c|cc|cpp)$)")
MAX_BYTES = 2_000_000


def language_of(path):
    p = path.lower()
    if p.endswith(".min.js") or p.endswith(".d.ts"):
        return None
    return LANG_BY_EXT.get(os.path.splitext(p)[1])


def is_test_path(rel_path):
    parts = re.split(r"[\\/]", rel_path)
    return any(p.lower() in _TEST_DIRS for p in parts[:-1]) or bool(_TEST_FILE.search(parts[-1]))


def wanted(rel_path, include_tests=False, exclude=()):
    if language_of(rel_path) is None:
        return False
    parts = re.split(r"[\\/]", rel_path)
    if any(p in SKIP_DIRS for p in parts[:-1]):
        return False
    if not include_tests and is_test_path(rel_path):
        return False
    rp = rel_path.replace("\\", "/")
    return not any(fnmatch.fnmatch(rp, g) for g in exclude)


def extract_source(src: str, rel_path: str, loc_total: str = "code", lang: str = None):
    """Metrics rows for every function in one file's source text."""
    lang = lang or language_of(rel_path)
    if lang is None:
        return []
    if lang == "python":
        from codemetrics.pyfile import analyse

        found = analyse(src, loc_total)
    else:
        from codemetrics.clike import analyse

        found = analyse(src, lang, loc_total)
    rel = rel_path.replace("\\", "/")
    rows, seen = [], {}
    for qual, s, e, m in found:
        key = f"{rel}::{qual}"
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:  # overloads: keep ids unique and stable
            key = f"{key}#{seen[key]}"
        rows.append({"module": key, "file": rel, "function": qual, "start_line": s,
                     "end_line": e, "language": lang, **m})
    return rows


def iter_source_files(root, include_tests=False, exclude=()):
    """(absolute path, path relative to root) of every supported source file."""
    root = os.path.abspath(root)
    if os.path.isfile(root):
        yield root, os.path.basename(root)
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if wanted(rel, include_tests, exclude):
                yield full, rel


def read_source(path):
    if os.path.getsize(path) > MAX_BYTES:
        return None
    with open(path, "rb") as fh:
        data = fh.read()
    for enc in ("utf-8", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


def extract_paths(paths, loc_total="code", include_tests=False, exclude=(), errors=None,
                  progress=None):
    """Metrics rows for every function under the given files / directories.

    Files that cannot be parsed are skipped; (path, message) pairs are appended
    to ``errors`` if a list is given.
    """
    rows = []
    for root in paths:
        for full, rel in iter_source_files(root, include_tests, exclude):
            src = read_source(full)
            if src is None:
                continue
            try:
                rows.extend(extract_source(src, rel, loc_total))
            except (SyntaxError, ValueError, RecursionError, IndexError) as e:
                if errors is not None:
                    errors.append((rel, f"{type(e).__name__}: {e}"))
            if progress:
                progress(rel)
    return rows


def write_csv(rows, path, extra_columns=(), label_column=None):
    """Write rows as CSV: META_COLUMNS, extra columns, the 40 metrics, then the
    label column (if any) last, like a PROMISE dataset."""
    cols = META_COLUMNS + list(extra_columns) + METRIC_COLUMNS + ([label_column] if label_column else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


__all__ = ["METRIC_COLUMNS", "META_COLUMNS", "extract_source", "extract_paths",
           "iter_source_files", "write_csv", "language_of", "wanted", "is_test_path"]
