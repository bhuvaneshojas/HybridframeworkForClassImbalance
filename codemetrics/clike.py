"""Function-level NASA metrics for brace languages: C, C++, Java, C#, JavaScript,
TypeScript and Go.

A small tokenizer (comments, strings, preprocessor lines, regex literals) feeds a
brace-matching scanner that finds function bodies, then each function's tokens are
measured: Halstead counts, decisions, case labels, boolean operators, calls,
parameters, line classes, and the constructs that hold calls / unstructured
jumps / global data (for design, essential and global-data complexity).

It is a heuristic analyser, not a compiler front end: macros, templates and other
exotic syntax are measured on their surface tokens.
"""

import re

from codemetrics.common import Construct, classify_lines, derive, marked_weight

# ── keywords per language ────────────────────────────────────────────────────
_C = ("auto break case char const continue default do double else enum extern float for "
      "goto if inline int long register restrict return short signed sizeof static struct "
      "switch typedef union unsigned void volatile while _Bool bool")
_CPP = _C + (" alignas alignof and asm catch class constexpr const_cast decltype delete "
             "dynamic_cast explicit export friend mutable namespace new noexcept not operator "
             "or private protected public reinterpret_cast static_assert static_cast template "
             "throw try typeid typename using virtual override final co_await co_return "
             "co_yield concept requires")
_JAVA = ("abstract assert boolean break byte case catch char class const continue default do "
         "double else enum extends final finally float for goto if implements import "
         "instanceof int interface long native new package private protected public return "
         "short static strictfp super switch synchronized throw throws transient try void "
         "volatile while var record yield")
_CS = ("abstract as base bool break byte case catch char checked class const continue decimal "
       "default delegate do double else enum event explicit extern finally fixed float for "
       "foreach goto if implicit in int interface internal is lock long namespace new object "
       "operator out override params private protected public readonly ref return sbyte "
       "sealed short sizeof stackalloc static string struct switch throw try typeof uint "
       "ulong unchecked unsafe ushort using virtual void volatile while var async await")
_JS = ("break case catch class const continue debugger default delete do else export extends "
       "finally for function if import in instanceof let new return super switch throw try "
       "typeof var void while with yield async await")
_TS = _JS + " interface enum implements private public protected readonly abstract declare namespace as"
_GO = ("break case chan const continue default defer else fallthrough for func go goto if "
       "import interface map package range return select struct switch type var")

KEYWORDS = {k: set(v.split()) for k, v in
            {"c": _C, "cpp": _CPP, "java": _JAVA, "csharp": _CS, "js": _JS, "ts": _TS,
             "go": _GO}.items()}
LITERAL_WORDS = {"true", "false", "null", "nullptr", "NULL", "nil", "undefined", "this",
                 "self", "None", "True", "False"}

_CONTROL = {"if", "for", "foreach", "while", "switch", "catch", "synchronized", "using",
            "lock", "fixed", "return", "sizeof", "typeof", "new", "else", "do", "try",
            "with", "await", "throw", "case", "delete", "in", "of", "instanceof", "defer", "go"}
_TYPE_DECL = {"class", "struct", "interface", "enum", "record", "namespace", "union"}
_DECL_SKIP = {"typedef", "using", "import", "package", "return", "export", "module",
              "friend", "static_assert", "template", "goto", "throw"}

_OPS = sorted("""
>>>= <<= >>= >>> ... ->* <=> === !== **= ??= &&= ||= :: -> ++ -- << >> <= >= == != && ||
+= -= *= /= %= &= |= ^= => ?. ?? ** := .* + - * / % = < > ! & | ^ ~ ? : ; , . ( ) [ ] { } @ #
""".split(), key=len, reverse=True)
_OP_RE = re.compile("|".join(re.escape(o) for o in _OPS))
_NUM_RE = re.compile(r"0[xXbB][0-9a-fA-F_']+[uUlLnN]*|(?:\d[\d_']*\.?[\d_']*|\.\d[\d_']*)"
                     r"(?:[eE][+-]?\d+)?[fFdDlLuUmMnN]*")
_ID_RE = re.compile(r"[^\W\d][\w$]*|\$[\w$]*")
_REGEX_RE = re.compile(r"/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[a-zA-Z]*")
_CLOSERS = {")", "]", "}"}
_PAIRS = {"(": ")", "[": "]", "{": "}"}


class Tok:
    __slots__ = ("kind", "text", "line", "end_line")

    def __init__(self, kind, text, line, end_line):
        self.kind, self.text, self.line, self.end_line = kind, text, line, end_line

    def __repr__(self):
        return f"{self.kind}:{self.text}@{self.line}"


def tokenize(src: str, lang: str):
    """-> tokens, set of lines holding comments, set of preprocessor lines."""
    kw = KEYWORDS[lang]
    toks, comment_lines, pre_lines = [], set(), set()
    i, n, line = 0, len(src), 1
    at_line_start = True
    has_pre = lang in ("c", "cpp", "csharp")
    js = lang in ("js", "ts")
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            at_line_start = True
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue
        if has_pre and at_line_start and ch == "#":
            j = i
            while j < n:
                k = src.find("\n", j)
                k = n if k < 0 else k
                pre_lines.add(line)
                if src[k - 1:k] == "\\" and k < n:
                    line += 1
                    j = k + 1
                    continue
                j = k
                break
            i = j
            continue
        at_line_start = False
        if src.startswith("//", i):
            k = src.find("\n", i)
            k = n if k < 0 else k
            comment_lines.add(line)
            i = k
            continue
        if src.startswith("/*", i):
            k = src.find("*/", i + 2)
            k = n if k < 0 else k + 2
            nl = src.count("\n", i, k)
            comment_lines.update(range(line, line + nl + 1))
            line += nl
            i = k
            continue
        # strings
        m = None
        if src.startswith('"""', i) and lang in ("java", "csharp"):
            k = src.find('"""', i + 3)
            k = n if k < 0 else k + 3
            m = src[i:k]
        elif ch == "@" and src.startswith('@"', i) and lang == "csharp":
            mm = re.compile(r'@"(?:""|[^"])*"').match(src, i)
            m = mm.group(0) if mm else None
        elif ch in "\"'":
            mm = re.compile(r"%s(?:\\.|[^%s\\\n])*%s?" % (ch, ch, ch)).match(src, i)
            m = mm.group(0)
        elif ch == "`" and (js or lang == "go"):
            mm = re.compile(r"`(?:\\.|[^`\\])*`?", re.S).match(src, i)
            m = mm.group(0)
        if m is not None:
            nl = m.count("\n")
            toks.append(Tok("str", m, line, line + nl))
            line += nl
            i += len(m)
            continue
        if js and ch == "/":
            prev = toks[-1] if toks else None
            if prev is None or (prev.kind == "op" and prev.text not in _CLOSERS) or \
                    (prev.kind == "kw" and prev.text in ("return", "typeof", "case", "in", "of")):
                mm = _REGEX_RE.match(src, i)
                if mm:
                    toks.append(Tok("str", mm.group(0), line, line))
                    i = mm.end()
                    continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            mm = _NUM_RE.match(src, i)
            if mm and mm.end() > i:
                toks.append(Tok("num", mm.group(0), line, line))
                i = mm.end()
                continue
        mm = _ID_RE.match(src, i)
        if mm:
            w = mm.group(0)
            kind = "lit" if w in LITERAL_WORDS else ("kw" if w in kw else "id")
            toks.append(Tok(kind, w, line, line))
            i = mm.end()
            continue
        mm = _OP_RE.match(src, i)
        if mm:
            toks.append(Tok("op", mm.group(0), line, line))
            i = mm.end()
            continue
        i += 1  # unknown character (e.g. stray backslash)
    return toks, comment_lines, pre_lines


def _match_all(toks):
    """Index of the matching bracket for every (, [, { and ), ], } (or -1)."""
    match = [-1] * len(toks)
    stack = []
    for i, t in enumerate(toks):
        if t.kind != "op":
            continue
        if t.text in _PAIRS:
            stack.append(i)
        elif t.text in _CLOSERS:
            want = {")": "(", "]": "[", "}": "{"}[t.text]
            # tolerate unbalanced code: pop until the right opener
            k = len(stack) - 1
            while k >= 0 and toks[stack[k]].text != want:
                k -= 1
            if k >= 0:
                o = stack[k]
                del stack[k:]
                match[o], match[i] = i, o
    return match


def _is(t, text):
    return t is not None and t.text == text and t.kind in ("op", "kw")


# ── locating functions ───────────────────────────────────────────────────────

def _function_name(toks, match, head_lo, head_hi, lang):
    """If tokens[head_lo:head_hi] are a function head (the part before '{'),
    return (name, param_open_index or None); else None."""
    head = toks[head_lo:head_hi]
    if not head:
        return None
    # skip annotations / attributes at the start: @Foo, @Foo(...), [Attr], [[attr]]
    depth0 = []
    d = 0
    for k, t in enumerate(head):
        if t.kind == "op" and t.text in ("(", "["):
            d += 1
        elif t.kind == "op" and t.text in (")", "]"):
            d -= 1
        elif d == 0:
            depth0.append(k)
    if any(head[k].text in _TYPE_DECL and head[k].kind == "kw" for k in depth0):
        return None

    last = head[-1]
    # arrow function:  (a, b) => {   x => {   async (a) => {
    if _is(last, "=>"):
        k = head_hi - 2
        if k >= head_lo and _is(toks[k], ")") and match[k] >= head_lo:
            k = match[k]
            popen = k
        else:
            popen = None
        k -= 1
        if k >= head_lo and toks[k].text == "async":
            k -= 1
        if k >= head_lo + 1 and toks[k].text in ("=", ":") and toks[k - 1].kind == "id":
            return toks[k - 1].text, popen
        return "<lambda>", popen

    # walk the depth-0 ')' tokens from the end; the first one preceded by a
    # plausible name is the parameter list
    eq_before = None
    k = head_hi - 1
    while k >= head_lo:
        t = toks[k]
        if not _is(t, ")") or match[k] < head_lo:
            k -= 1
            continue
        o = match[k]
        k = o - 1  # next candidate lies before this group (nested groups are skipped)
        p = o - 1
        if p < head_lo:
            continue
        pt = toks[p]
        if pt.kind == "op" and pt.text == ">":  # generic method: Foo<T>(...)
            depth, q = 0, p
            while q >= head_lo:
                if toks[q].text == ">":
                    depth += 1
                elif toks[q].text == "<":
                    depth -= 1
                    if depth == 0:
                        break
                q -= 1
            p = q - 1
            if p < head_lo:
                continue
            pt = toks[p]
        if pt.text == "function" and pt.kind == "kw":
            q = p - 1
            if q >= head_lo + 1 and toks[q].text in ("=", ":") and toks[q - 1].kind == "id":
                return toks[q - 1].text, o
            return "<anonymous>", o
        if pt.text == "func" and pt.kind == "kw":  # Go receiver group: keep looking
            continue
        if not (pt.kind == "id" and pt.text not in _CONTROL):
            continue
        before = toks[p - 1] if p - 1 >= head_lo else None
        if before is not None and before.kind == "op" and (
                before.text == "." or (lang == "cpp" and before.text in (",", ":"))):
            continue  # member call / C++ constructor-initialiser entry
        # an '=' (outside brackets) before the name means an initialiser
        if eq_before is None:
            eq_before = any(toks[j].kind == "op" and toks[j].text == "=" and
                            (j - head_lo) in depth0 for j in range(head_lo, p))
        if eq_before:
            return None
        # qualified C++ name  A::B::name
        name = pt.text
        q = p - 1
        while q - 1 >= head_lo and _is(toks[q], "::") and toks[q - 1].kind in ("id", "kw"):
            name = toks[q - 1].text + "::" + name
            q -= 2
        return name, o
    return None


def _container_name(toks, head_lo, head_hi):
    for k in range(head_lo, head_hi - 1):
        t = toks[k]
        if t.kind == "kw" and t.text in _TYPE_DECL and toks[k + 1].kind == "id":
            return toks[k + 1].text
    return None


def find_functions(toks, match, lang):
    """-> list of dicts(name, qual, head_lo, open, close, popen) and the set of
    identifiers declared outside functions (file / class level data)."""
    funcs, global_names = [], set()
    stack = []          # entries: ("func", rec) | ("type", name) | ("block", None)
    stmt_lo = 0
    paren = 0
    i, n = 0, len(toks)

    def in_func():
        return any(e[0] == "func" for e in stack)

    while i < n:
        t = toks[i]
        if t.kind == "op":
            if t.text in ("(", "["):
                paren += 1
            elif t.text in (")", "]"):
                paren = max(0, paren - 1)
            elif t.text == "{":
                if in_func() or paren > 0:
                    stack.append(("block", None))
                else:
                    fn = _function_name(toks, match, stmt_lo, i, lang)
                    if fn:
                        name, popen = fn
                        types = [e[1] for e in stack if e[0] == "type" and e[1]]
                        stack.append(("func", {"name": name, "qual": ".".join(types + [name]),
                                               "head_lo": stmt_lo, "open": i, "popen": popen}))
                    else:
                        cname = _container_name(toks, stmt_lo, i)
                        stack.append(("type", cname) if cname else ("block", None))
                        if any(_is(x, "=") for x in toks[stmt_lo:i]):  # x[] = {...};
                            _collect_globals(toks, stmt_lo, i, global_names)
                    stmt_lo = i + 1
            elif t.text == "}":
                if stack:
                    kind, rec = stack.pop()
                    if kind == "func" and not in_func():
                        rec["close"] = i
                        funcs.append(rec)
                if not in_func() and paren == 0:
                    stmt_lo = i + 1
            elif t.text == ";" and paren == 0 and not in_func():
                _collect_globals(toks, stmt_lo, i, global_names)
                stmt_lo = i + 1
        i += 1
    return funcs, global_names


def _collect_globals(toks, lo, hi, out):
    stmt = toks[lo:hi]
    if not stmt or (stmt[0].kind == "kw" and stmt[0].text in _DECL_SKIP):
        return
    first_paren = next((k for k, t in enumerate(stmt) if t.kind == "op" and t.text == "("), None)
    first_eq = next((k for k, t in enumerate(stmt) if t.kind == "op" and t.text == "="), None)
    if first_paren is not None and (first_eq is None or first_paren < first_eq):
        return  # function prototype / call
    stop = first_eq if first_eq is not None else len(stmt)
    for k in range(stop):
        t = stmt[k]
        nxt = stmt[k + 1] if k + 1 < len(stmt) else None
        if t.kind == "id" and (nxt is None or (nxt.kind == "op" and nxt.text in ("=", ",", "[", ";", ":"))):
            out.add(t.text)


# ── measuring one function ───────────────────────────────────────────────────

def _stmt_end(toks, match, i, hi):
    """End index of the statement starting at i (a '{...}' block or up to ';')."""
    if i <= hi and _is(toks[i], "{") and match[i] > 0:
        return match[i]
    depth = 0
    k = i
    while k <= hi:
        t = toks[k]
        if t.kind == "op":
            if t.text in ("(", "["):
                depth += 1
            elif t.text in (")", "]"):
                depth -= 1
            elif t.text == "{" and match[k] > 0:
                k = match[k]
                if depth == 0:
                    nxt = toks[k + 1] if k + 1 <= hi else None
                    if not (nxt and nxt.kind == "kw" and nxt.text in ("else", "catch", "finally", "while")):
                        return k
            elif t.text == ";" and depth <= 0:
                return k
            elif t.text == "}" and depth <= 0:
                return k - 1
        k += 1
    return hi


def _constructs(toks, match, lo, hi, lang):
    out, do_tails = [], set()
    for i in range(lo, hi + 1):
        t = toks[i]
        if t.kind != "kw" or i in do_tails:
            continue
        w = t.text
        if w not in ("if", "for", "foreach", "while", "switch", "catch", "do", "select"):
            continue
        j = i + 1
        if j <= hi and _is(toks[j], "(") and match[j] > 0:
            j = match[j] + 1
        elif w != "do":  # Go style:  if x := f(); x > 0 {
            while j <= hi and not _is(toks[j], "{"):
                j += 1
        end = _stmt_end(toks, match, min(j, hi), hi)
        if w == "do":
            k = end + 1
            if k <= hi and toks[k].text == "while":
                do_tails.add(k)
                if k + 1 <= hi and _is(toks[k + 1], "(") and match[k + 1] > 0:
                    end = match[k + 1]
        out.append(Construct(w, i, end, 0 if w in ("switch", "select") else 1))
    # a switch contributes its own case labels
    for c in out:
        if c.kind in ("switch", "select"):
            inner = [s for s in out if s.kind in ("switch", "select") and s is not c
                     and c.start < s.start <= c.end]
            c.weight = sum(1 for k in range(c.start, c.end + 1)
                           if toks[k].kind == "kw" and toks[k].text == "case"
                           and not any(s.start < k <= s.end for s in inner))
    return out


def _mark(constructs, idx, tag):
    for c in constructs:
        if c.start <= idx <= c.end:
            c.marks.add(tag)


def _params(toks, match, popen):
    if popen is None or match[popen] < 0:
        return 0, set()
    close = match[popen]
    inner = toks[popen + 1:close]
    if not inner or (len(inner) == 1 and inner[0].text == "void"):
        return 0, set()
    depth, count, names, last_id = 0, 1, set(), None
    for k, t in enumerate(inner):
        if t.kind == "op" and t.text in ("(", "[", "{", "<"):
            depth += 1
        elif t.kind == "op" and t.text in (")", "]", "}", ">"):
            depth -= 1
        elif t.kind == "op" and t.text == "," and depth == 0:
            count += 1
            if last_id:
                names.add(last_id)
            last_id = None
        elif t.kind == "op" and t.text == "=" and depth == 0 and last_id:
            names.add(last_id)
            last_id = None
        if t.kind == "id" and depth == 0:
            last_id = t.text
    if last_id:
        names.add(last_id)
    return count, names


def measure_function(toks, match, fn, comment_lines, pre_lines, global_names, lang,
                     loc_total="code"):
    lo, op, hi = fn["head_lo"], fn["open"], fn["close"]
    body_lo, body_hi = op + 1, hi - 1

    # Halstead over the whole module (signature + body); closing brackets are
    # counted with their opener.
    ops, opnds = {}, {}
    for t in toks[lo:hi + 1]:
        if t.kind in ("op", "kw"):
            if t.kind == "op" and t.text in _CLOSERS:
                continue
            key = {"(": "()", "[": "[]", "{": "{}"}.get(t.text, t.text)
            ops[key] = ops.get(key, 0) + 1
        else:
            opnds[t.text] = opnds.get(t.text, 0) + 1

    d = b = cases = gotos = calls = 0
    constructs = _constructs(toks, match, body_lo, body_hi, lang)
    loops = [c for c in constructs if c.kind in ("for", "foreach", "while", "do")]
    switches = [c for c in constructs if c.kind in ("switch", "select")]
    params, pnames = _params(toks, match, fn["popen"])
    has_global = False
    for i in range(body_lo, body_hi + 1):
        t = toks[i]
        tx = t.text
        if t.kind == "kw":
            if tx in ("if", "for", "foreach", "while", "catch"):
                d += 1
            elif tx == "case":
                cases += 1
            elif tx in ("and", "or") and lang == "cpp":
                b += 1
            elif tx == "goto":
                gotos += 1
                _mark(constructs, i, "ev")
            elif tx == "continue":
                _mark(constructs, i, "ev")
            elif tx == "break":
                inner = [c for c in loops + switches if c.start < i <= c.end]
                if inner and max(inner, key=lambda c: c.start).kind not in ("switch", "select"):
                    _mark(constructs, i, "ev")
            elif tx in ("return", "throw"):
                _mark(constructs, i, "ev")
        elif t.kind == "op":
            if tx in ("&&", "||"):
                b += 1
            elif tx == "?":  # ternary, but not a generic wildcard or TS optional
                nxt = toks[i + 1] if i + 1 <= body_hi else None
                nt = nxt.text if nxt is not None else ""
                generic = toks[i - 1].text == "<" or nt in (">", ",", ")", "extends", "super")
                if not generic and not (lang == "ts" and nt == ":"):
                    d += 1
        elif t.kind == "id":
            nxt = toks[i + 1] if i + 1 <= body_hi + 1 else None
            prv = toks[i - 1]
            if nxt is not None and _is(nxt, "(") and not _is(prv, "function"):
                calls += 1
                _mark(constructs, i, "iv")
            if tx in global_names and tx not in pnames and not (
                    prv.kind == "op" and prv.text in (".", "->", "::", "?.")):
                has_global = True
                _mark(constructs, i, "gdv")

    # lines
    start_line, end_line = toks[lo].line, toks[hi].end_line
    span_lines = range(start_line, end_line + 1)
    token_lines = set()
    for t in toks[lo:hi + 1]:
        token_lines.update(range(t.line, t.end_line + 1))
    exec_lines = set()
    for t in toks[body_lo:body_hi + 1]:
        if not (t.kind == "op" and t.text in ("{", "}", ";")):
            exec_lines.update(range(t.line, t.end_line + 1))
    body_first, body_last = toks[op].line, toks[hi].line
    for ln in pre_lines:
        if body_first < ln < body_last:
            exec_lines.add(ln)
            token_lines.add(ln)
    lines = classify_lines(span_lines, exec_lines, comment_lines, token_lines)

    counts = {
        "span": end_line - start_line + 1, **lines,
        "d": d, "b": b, "cases": cases, "gotos": gotos, "calls": calls, "params": params,
        "ev_w": marked_weight(constructs, "ev"), "iv_w": marked_weight(constructs, "iv"),
        "gdv_w": marked_weight(constructs, "gdv"), "has_global": has_global,
        "N1": sum(ops.values()), "N2": sum(opnds.values()), "n1": len(ops), "n2": len(opnds),
    }
    return start_line, end_line, derive(counts, loc_total)


def analyse(src: str, lang: str, loc_total: str = "code"):
    """-> list of (qualified_name, start_line, end_line, metrics dict)."""
    toks, comment_lines, pre_lines = tokenize(src, lang)
    match = _match_all(toks)
    funcs, global_names = find_functions(toks, match, lang)
    out = []
    for fn in funcs:
        s, e, m = measure_function(toks, match, fn, comment_lines, pre_lines, global_names,
                                   lang, loc_total)
        out.append((fn["qual"], s, e, m))
    return out
