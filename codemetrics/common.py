"""Shared definitions: the NASA MDP metric columns and how the derived ones are
computed from a module's base counts.

The formulas were checked against the NASA MDP data in data/raw/ (PC1, CM1, MC2,
KC1, JM1): the Halstead, density, comment-percentage and condition-count
relations below reproduce the published columns exactly for >98% of modules.
Where the McCabe IQ tool's internals are not public (NODE_COUNT, ESSENTIAL_ /
DESIGN_ / GLOBAL_DATA_COMPLEXITY), the values are documented approximations.
"""

import math

# Every metric column found in the NASA MDP datasets (CM1/PC1/MC2 have all 40,
# KC1/JM1 a 21-column subset). Names are kept verbatim — including the
# dataset's own "CYLOMATIC" typo — so files load straight into the models.
METRIC_COLUMNS = [
    "LOC_BLANK", "BRANCH_COUNT", "CALL_PAIRS", "LOC_CODE_AND_COMMENT", "LOC_COMMENTS",
    "CONDITION_COUNT", "CYCLOMATIC_COMPLEXITY", "CYCLOMATIC_DENSITY", "DECISION_COUNT",
    "DECISION_DENSITY", "DESIGN_COMPLEXITY", "DESIGN_DENSITY", "EDGE_COUNT",
    "ESSENTIAL_COMPLEXITY", "ESSENTIAL_DENSITY", "LOC_EXECUTABLE", "PARAMETER_COUNT",
    "GLOBAL_DATA_COMPLEXITY", "GLOBAL_DATA_DENSITY", "HALSTEAD_CONTENT", "HALSTEAD_DIFFICULTY",
    "HALSTEAD_EFFORT", "HALSTEAD_ERROR_EST", "HALSTEAD_LENGTH", "HALSTEAD_LEVEL",
    "HALSTEAD_PROG_TIME", "HALSTEAD_VOLUME", "MAINTENANCE_SEVERITY", "MODIFIED_CONDITION_COUNT",
    "MULTIPLE_CONDITION_COUNT", "NODE_COUNT", "NORMALIZED_CYLOMATIC_COMPLEXITY", "NUM_OPERANDS",
    "NUM_OPERATORS", "NUM_UNIQUE_OPERANDS", "NUM_UNIQUE_OPERATORS", "NUMBER_OF_LINES",
    "PATHOLOGICAL_COMPLEXITY", "PERCENT_COMMENTS", "LOC_TOTAL",
]

META_COLUMNS = ["module", "file", "function", "start_line", "end_line", "language"]


def derive(c: dict, loc_total: str = "code") -> dict:
    """NASA MDP metrics from base counts.

    ``c`` keys: span, blank, comment, code_comment, exec, d (decisions: if/for/while/
    catch/?:), b (&& / || operators), cases (case labels), ev_w, iv_w, gdv_w
    (weights of constructs containing unstructured jumps / calls / global data),
    has_global, gotos, calls, params, N1, N2, n1, n2.

    ``loc_total``: "code" — LOC_TOTAL = lines holding code (CM1/PC1/MC2 convention);
    "span" — LOC_TOTAL = every line of the module (KC1/JM1 convention).
    """
    span, ex, cc, cm, bl = c["span"], c["exec"], c["code_comment"], c["comment"], c["blank"]
    d, b, cases = c["d"], c["b"], c["cases"]
    v = 1 + d + b + cases
    ev = min(v, 1 + c["ev_w"])
    iv = min(v, 1 + c["iv_w"])
    gdv = min(v, 1 + c["gdv_w"]) if c["has_global"] else 0
    pv = min(ev, 1 + c["gotos"])
    code_lines = ex + cc

    N1, N2, n1, n2 = c["N1"], c["N2"], c["n1"], c["n2"]
    N, n = N1 + N2, n1 + n2
    V = N * math.log2(n) if n > 1 else 0.0
    D = (n1 / 2.0) * (N2 / n2) if n2 else 0.0
    E = D * V
    # Flow-graph node count: least-squares fit on the NASA data (R^2 ~ 0.97);
    # the edge count then follows from v(G) = E - N + 2.
    nodes = max(2, int(round(1 + 0.35 * v + 2.8 * d + 0.9 * c["calls"] + 0.12 * ex)))
    mult = 2 * d + b

    m = {
        "LOC_BLANK": bl,
        "BRANCH_COUNT": 2 * v - 1,
        "CALL_PAIRS": c["calls"],
        "LOC_CODE_AND_COMMENT": cc,
        "LOC_COMMENTS": cm,
        "CONDITION_COUNT": 2 * mult,
        "CYCLOMATIC_COMPLEXITY": v,
        "CYCLOMATIC_DENSITY": v / code_lines if code_lines else 0.0,
        "DECISION_COUNT": 2 * d,
        "DECISION_DENSITY": (2 * mult) / (2 * d) if d else 0.0,
        "DESIGN_COMPLEXITY": iv,
        "DESIGN_DENSITY": iv / v,
        "EDGE_COUNT": nodes + v - 2,
        "ESSENTIAL_COMPLEXITY": ev,
        "ESSENTIAL_DENSITY": (ev - 1) / (v - 1) if v > 1 else 0.0,
        "LOC_EXECUTABLE": ex,
        "PARAMETER_COUNT": c["params"],
        "GLOBAL_DATA_COMPLEXITY": gdv,
        "GLOBAL_DATA_DENSITY": gdv / v,
        "HALSTEAD_CONTENT": V / D if D else 0.0,
        "HALSTEAD_DIFFICULTY": D,
        "HALSTEAD_EFFORT": E,
        "HALSTEAD_ERROR_EST": V / 3000.0,
        "HALSTEAD_LENGTH": N,
        "HALSTEAD_LEVEL": 1.0 / D if D else 0.0,
        "HALSTEAD_PROG_TIME": E / 18.0,
        "HALSTEAD_VOLUME": V,
        "MAINTENANCE_SEVERITY": ev / v,
        "MODIFIED_CONDITION_COUNT": d + b,
        "MULTIPLE_CONDITION_COUNT": mult,
        "NODE_COUNT": nodes,
        "NORMALIZED_CYLOMATIC_COMPLEXITY": v / span if span else 0.0,
        "NUM_OPERANDS": N2,
        "NUM_OPERATORS": N1,
        "NUM_UNIQUE_OPERANDS": n2,
        "NUM_UNIQUE_OPERATORS": n1,
        "NUMBER_OF_LINES": span,
        "PATHOLOGICAL_COMPLEXITY": pv,
        "PERCENT_COMMENTS": 100.0 * (cm + cc) / (cm + cc + ex) if (cm + cc + ex) else 0.0,
        "LOC_TOTAL": span if loc_total == "span" else code_lines,
    }
    return {k: (round(x, 4) if isinstance(x, float) else x) for k, x in m.items()}


def classify_lines(span_lines, exec_lines, comment_lines, token_lines):
    """Split a module's lines into blank / comment-only / code+comment / executable.

    Header (signature) and brace-only lines belong to none of the four, as in the
    NASA data where LOC_TOTAL (span) >= the sum of the four.
    """
    ex = cc = cm = bl = 0
    for ln in span_lines:
        if ln in exec_lines:
            if ln in comment_lines:
                cc += 1
            else:
                ex += 1
        elif ln in comment_lines and ln not in token_lines:
            cm += 1
        elif ln not in token_lines and ln not in comment_lines:
            bl += 1
    return {"exec": ex, "code_comment": cc, "comment": cm, "blank": bl}


class Construct:
    """A decision construct (if / loop / switch / catch ...) with a range and the
    number of v(G) decisions it contributes."""

    __slots__ = ("kind", "start", "end", "weight", "marks")

    def __init__(self, kind, start, end, weight):
        self.kind, self.start, self.end, self.weight = kind, start, end, weight
        self.marks = set()


def marked_weight(constructs, tag):
    return sum(c.weight for c in constructs if tag in c.marks)
