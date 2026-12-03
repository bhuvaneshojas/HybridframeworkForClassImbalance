"""Function-level NASA metrics for Python, from the ast and tokenize modules.

Modules are the top-level functions and the methods of (nested) classes; a
function nested inside another function is measured as part of its parent.
Docstrings count as comment lines.
"""

import ast
import io
import keyword
import tokenize
import warnings

from codemetrics.common import Construct, classify_lines, derive

_SKIP_TOK = {tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT,
             tokenize.ENDMARKER, tokenize.ENCODING, tokenize.COMMENT}
_FSTR_PARTS = {getattr(tokenize, n) for n in ("FSTRING_MIDDLE", "FSTRING_END",
                                               "TSTRING_MIDDLE", "TSTRING_END") if hasattr(tokenize, n)}
_FSTR_START = {getattr(tokenize, n) for n in ("FSTRING_START", "TSTRING_START") if hasattr(tokenize, n)}
_LITERAL_NAMES = {"True", "False", "None"}
_CLOSERS = {")", "]", "}"}
_DECISION_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler)


def _docstring_lines(tree):
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(
                    getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def _module_globals(tree):
    names = set()
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for t in targets:
            for n in ast.walk(t):
                if isinstance(n, ast.Name):
                    names.add(n.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            names.update(node.names)
    return names


def _functions(tree):
    """(qualified name, node) for top-level functions and class methods."""
    out = []

    def visit(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((prefix + node.name, node))
            elif isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.If, ast.Try, ast.With)) or type(node).__name__ == "TryStar":
                # functions defined under `if TYPE_CHECKING:` / try-import blocks
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(node, field, None) or [], prefix)
                for h in getattr(node, "handlers", None) or []:
                    visit(h.body, prefix)
    visit(tree.body, "")
    return out


def _weight(node):
    if isinstance(node, ast.comprehension):
        return 1 + len(node.ifs)
    if type(node).__name__ == "Match":
        return sum(1 for c in node.cases if not _is_wildcard(c))
    return 1


def _is_wildcard(case):
    p = case.pattern
    return type(p).__name__ == "MatchAs" and p.pattern is None and case.guard is None


def _is_construct(node):
    return isinstance(node, _DECISION_NODES + (ast.comprehension,)) or type(node).__name__ == "Match"


def _measure(fn, toks, comment_lines, doc_lines, globals_, loc_total):
    parents = {}
    for p in ast.walk(fn):
        for c in ast.iter_child_nodes(p):
            parents[c] = p

    def mark(node, tag):
        p = parents.get(node)
        hit = False
        while p is not None and p is not fn:
            if p in constructs:
                constructs[p].marks.add(tag)
                hit = True
            p = parents.get(p)
        return hit

    constructs = {n: Construct(type(n).__name__, 0, 0, _weight(n))
                  for n in ast.walk(fn) if n is not fn and _is_construct(n)}

    d = b = cases = calls = 0
    for n in ast.walk(fn):
        if isinstance(n, _DECISION_NODES):
            d += 1
        elif isinstance(n, ast.comprehension):
            d += 1 + len(n.ifs)
        elif isinstance(n, ast.BoolOp):
            b += len(n.values) - 1
        elif type(n).__name__ == "match_case" and not _is_wildcard(n):
            cases += 1
        elif isinstance(n, ast.Call):
            calls += 1
            mark(n, "iv")
        elif isinstance(n, (ast.Break, ast.Continue)):
            mark(n, "ev")
        elif isinstance(n, (ast.Return, ast.Raise)):
            mark(n, "ev")

    # parameters (self / cls of methods are implicit)
    a = fn.args
    plist = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    plist += [x.arg for x in (a.vararg, a.kwarg) if x is not None]
    if plist and plist[0] in ("self", "cls"):
        plist = plist[1:]

    # global data: module-level variables used here and not shadowed locally
    declared_global = {g for n in ast.walk(fn) if isinstance(n, ast.Global) for g in n.names}
    local = set(plist) | {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)
                          and isinstance(n.ctx, ast.Store) and n.id not in declared_global}
    has_global = False
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id in globals_ and (n.id not in local or n.id in declared_global):
            has_global = True
            mark(n, "gdv")

    # Halstead + lines from the tokens inside the function's span
    start, end = fn.lineno, fn.end_lineno  # decorators are not part of the module
    ops, opnds = {}, {}
    token_lines, exec_lines = set(), set()
    in_body, depth, seen_def = False, 0, False  # body starts after the signature's ':'
    for tok in toks:
        if tok.start[0] < start or tok.start[0] > end or tok.type in _SKIP_TOK:
            continue
        rng = range(tok.start[0], tok.end[0] + 1)
        token_lines.update(rng)
        if in_body:
            exec_lines.update(rng)
        if tok.type in _FSTR_PARTS:
            continue
        s = tok.string
        if tok.type == tokenize.OP:
            if not in_body:
                if s in ("(", "[", "{"):
                    depth += 1
                elif s in _CLOSERS:
                    depth -= 1
                elif s == ":" and depth == 0 and seen_def:
                    in_body = True
            if s in _CLOSERS:
                continue
            s = {"(": "()", "[": "[]", "{": "{}"}.get(s, s)
            ops[s] = ops.get(s, 0) + 1
        elif tok.type == tokenize.NAME and keyword.iskeyword(s) and s not in _LITERAL_NAMES:
            seen_def = seen_def or s == "def"
            ops[s] = ops.get(s, 0) + 1
        else:
            key = s if tok.type not in _FSTR_START else "f''"
            opnds[key] = opnds.get(key, 0) + 1
    exec_lines -= doc_lines
    comments = comment_lines | doc_lines
    token_lines -= doc_lines
    lines = classify_lines(range(start, end + 1), exec_lines, comments, token_lines)
    counts = {
        "span": end - start + 1, **lines,
        "d": d, "b": b, "cases": cases, "gotos": 0, "calls": calls, "params": len(plist),
        "ev_w": sum(c.weight for c in constructs.values() if "ev" in c.marks),
        "iv_w": sum(c.weight for c in constructs.values() if "iv" in c.marks),
        "gdv_w": sum(c.weight for c in constructs.values() if "gdv" in c.marks),
        "has_global": has_global,
        "N1": sum(ops.values()), "N2": sum(opnds.values()), "n1": len(ops), "n2": len(opnds),
    }
    return start, end, derive(counts, loc_total)


def analyse(src: str, loc_total: str = "code"):
    """-> list of (qualified_name, start_line, end_line, metrics dict)."""
    with warnings.catch_warnings():  # old code: invalid escape sequences etc.
        warnings.simplefilter("ignore")
        tree = ast.parse(src)
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    comment_lines = {t.start[0] for t in toks if t.type == tokenize.COMMENT}
    doc_lines = _docstring_lines(tree)
    globals_ = _module_globals(tree)
    out = []
    for qual, fn in _functions(tree):
        s, e, m = _measure(fn, toks, comment_lines, doc_lines, globals_, loc_total)
        out.append((qual, s, e, m))
    return out
