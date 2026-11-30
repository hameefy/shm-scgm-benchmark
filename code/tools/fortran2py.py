"""Small Fortran-77 subset transpiler used to turn the Luksan-Vlcek test-problem sources
(test06.for, test19.for) into Python.  It is a development tool: its output is committed as
shmbench/problems/lv_gen06.py and lv_gen19.py, so users of the benchmark do not need it.

Supported subset (everything the two sources use, nothing more):
  comments, continuation lines, D exponents, INTEGER/REAL*8/COMPLEX*16/INTEGER*2 declarations,
  PARAMETER, COMMON, DATA, assignments, computed and plain GO TO (to top-level labels, or to the
  terminal label of the innermost DO loop = 'continue'), IF-THEN-ELSE IF-ELSE-ENDIF, logical IF,
  DO loops with CONTINUE or statement terminators, RETURN, END, CMPLX/CONJG/CDABS and the real
  intrinsics.  Unsupported statements (OPEN/READ/CLOSE, SIGN in function value, ...) are turned into
  runtime errors (raise UnsupportedFortran) so that the affected problem can be flagged, not guessed.

Usage:  python fortran2py.py in.for out.py [SUBROUTINE ...]
"""
import re
import sys

INTRINSICS = {
    "ABS": "_abs", "SQRT": "_sqrt", "EXP": "_exp", "SIN": "_sin", "COS": "_cos", "ATAN": "_atan",
    "DBLE": "_dble", "MAX": "_max", "MIN": "_min", "SIGN": "_sign", "CMPLX": "_cmplx",
    "CONJG": "_conj", "CDABS": "_cdabs", "LOG": "_log", "DABS": "_abs", "DSQRT": "_sqrt",
    "DEXP": "_exp", "DSIN": "_sin", "DCOS": "_cos", "DATAN": "_atan", "FLOAT": "_dble", "PLUS": "_plus_fn",
}
RELOPS = {".EQ.": "==", ".NE.": "!=", ".LT.": "<", ".LE.": "<=", ".GT.": ">", ".GE.": ">=",
          ".AND.": " and ", ".OR.": " or ", ".NOT.": " not "}


class Unsupported(Exception):
    pass


def read_lines(path):
    raw = open(path, encoding="latin-1").read().splitlines()
    stmts = []
    for line in raw:
        if not line.strip():
            continue
        if line[0] in "Cc*":
            continue
        line = line.rstrip()
        label = line[:5].strip()
        cont = len(line) > 5 and line[5] not in " 0"
        text = line[6:72] if len(line) > 6 else ""
        if cont and stmts:
            stmts[-1][1] += text.strip()
        else:
            stmts.append([label, text.strip()])
    return [(lab, txt) for lab, txt in stmts]


def split_subroutines(stmts):
    subs, cur = {}, None
    for lab, txt in stmts:
        m = re.match(r"SUBROUTINE\s+(\w+)\s*\((.*)\)", txt)
        if m:
            cur = (m.group(1), [a.strip() for a in m.group(2).split(",")], [])
            subs[cur[0]] = cur
            continue
        if cur is not None:
            cur[2].append((lab, txt))
    return subs


def fix_numbers(s):
    return re.sub(r"(?<![A-Za-z_0-9])(\d+\.?\d*|\.\d+)\s*D\s*([+-]?)\s*(\d+)", r"\1e\2\3", s)


def match_paren(s, i):
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    raise Unsupported("unbalanced parentheses: " + s)


def split_args(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


class Translator:
    def __init__(self, arrays):
        self.arrays = set(arrays)

    def expr(self, s):
        s = fix_numbers(s.upper())
        s = s.replace(" ", "")
        for k, v in RELOPS.items():
            s = s.replace(k, v)
        return self._arr(s)

    def _arr(self, s):
        out, i = "", 0
        while i < len(s):
            m = re.match(r"[A-Z][A-Z0-9]*", s[i:])
            if m and (i == 0 or not (s[i - 1].isalnum() or s[i - 1] == "_" or s[i - 1] == ".")):
                name = m.group(0)
                j = i + len(name)
                if j < len(s) and s[j] == "(" and (name in self.arrays or name in INTRINSICS):
                    k = match_paren(s, j)
                    args = [self._arr(a) for a in split_args(s[j + 1:k])]
                    if name in self.arrays:
                        if len(args) != 1:
                            raise Unsupported("multi-dimensional array " + name)
                        out += "%s[int(%s)-1]" % (name, args[0])
                    else:
                        out += "%s(%s)" % (INTRINSICS[name], ",".join(args))
                    i = k + 1
                    continue
                out += name
                i = j
                continue
            out += s[i]
            i += 1
        return out


def parse_data(text, converter):
    m = re.match(r"DATA\s+(\w+)\s*/(.*)/\s*$", text.strip())
    if not m:
        raise Unsupported("DATA: " + text)
    name, body = m.group(1), fix_numbers(m.group(2)).replace(" ", "")
    vals = []
    for tok in body.split(","):
        r = re.match(r"(\d+)\*(.+)", tok)
        if r:
            vals += [r.group(2)] * int(r.group(1))
        else:
            vals.append(tok)
    return name, vals


def gen_subroutine(name, params, body, common_name="_COMMON"):
    decl_arrays, scalar_types, local_dims, consts = set(), {}, {}, {}
    data_stmts, code_stmts = [], []
    for lab, txt in body:
        up = txt.upper()
        if re.match(r"(INTEGER\*?\d*|REAL\*8|COMPLEX\*16|LOGICAL)\b", up):
            for m in re.finditer(r"([A-Z][A-Z0-9]*)\s*(\(([^()]*)\))?", re.sub(r"^(INTEGER\*?\d*|REAL\*8|COMPLEX\*16|LOGICAL)", "", up)):
                nm, dims = m.group(1), m.group(3)
                typ = "complex" if up.startswith("COMPLEX") else ("int" if up.startswith("INTEGER") else "real")
                scalar_types[nm] = typ
                if dims is not None:
                    decl_arrays.add(nm)
                    local_dims[nm] = dims
            continue
        if up.startswith("PARAMETER"):
            for m in re.finditer(r"([A-Z][A-Z0-9]*)\s*=\s*([^,)]+)", up):
                consts[m.group(1)] = fix_numbers(m.group(2)).replace(" ", "")
            continue
        if up.startswith("COMMON"):
            continue
        if up.startswith("DATA"):
            data_stmts.append(txt)
            continue
        code_stmts.append((lab, txt))
    tr = Translator(decl_arrays)
    scalar_params = [p for p in params if p not in decl_arrays]

    # label targets of GO TO statements
    targets = set()
    for lab, txt in code_stmts:
        up = txt.upper().replace(" ", "")
        m = re.match(r"GOTO\(([\d,]+)\),", up)
        if m:
            targets |= set(m.group(1).split(","))
        for m in re.finditer(r"GOTO(\d+)", up):
            targets.add(m.group(1))

    lines = []
    emit = lambda ind, s: lines.append("    " * ind + s)
    emit(0, "def %s(%s):" % (name, ", ".join(params)))
    emit(1, "Y = %s['Y']" % common_name)
    for nm, v in consts.items():
        emit(1, "%s = %s" % (nm, v))
    for nm, typ in scalar_types.items():
        if nm in decl_arrays or nm in params or nm in consts:
            continue
        emit(1, "%s = %s" % (nm, {"int": "0", "real": "0.0", "complex": "0j"}[typ]))
    for nm in sorted(decl_arrays):
        if nm in params or nm == "Y":
            continue
        dims = tr.expr(local_dims[nm])
        emit(1, "%s = np.zeros(int(%s)+1, dtype=%s)" % (nm, dims, "complex" if scalar_types[nm] == "complex" else "float"))
        # arrays are indexed [i-1]; one extra slot guards harmless off-by-one reads
    for st in data_stmts:
        nm, vals = parse_data(st, None)
        emit(1, "%s = np.array([%s], dtype=float)" % (nm, ",".join(vals)))
    ret = "return (%s)" % (", ".join(scalar_params) + ("," if len(scalar_params) == 1 else ""))

    # --- structural parse into nested nodes
    pos = [0]
    n = len(code_stmts)

    closed = set()

    def parse_block(stop, term_label=None):
        nodes = []
        while pos[0] < n:
            if term_label is not None and term_label in closed:
                return nodes
            lab, txt = code_stmts[pos[0]]
            up = txt.upper().strip()
            key = re.sub(r"\s+", "", up)
            if stop(lab, key):
                return nodes
            pos[0] += 1
            if re.match(r"IF\(.*\)THEN$", key):
                cond = key[2:-4]
                node = ["if", [(cond, None)], None]
                node[1][0] = (cond, parse_block(lambda l, k: re.match(r"(ELSEIF|ELSE|ENDIF|ENDIF)", k) is not None))
                while True:
                    l2, t2 = code_stmts[pos[0]]
                    k2 = re.sub(r"\s+", "", t2.upper())
                    pos[0] += 1
                    if k2.startswith("ENDIF"):
                        break
                    if k2.startswith("ELSEIF"):
                        c2 = k2[len("ELSEIF"):-4]
                        c2 = c2[1:-1] if c2.startswith("(") and c2.endswith(")") else c2
                        node[1].append((c2, parse_block(lambda l, k: re.match(r"(ELSEIF|ELSE|ENDIF)", k) is not None)))
                    elif k2.startswith("ELSE"):
                        node[2] = parse_block(lambda l, k: k.startswith("ENDIF"))
                nodes.append(("%s" % lab, node))
                continue
            m = re.match(r"DO(\d+)(\w)=(.*)$", key)
            if m:
                term = m.group(1)
                body_nodes = parse_block(lambda l, k, term=term: l == term, term_label=term)
                # terminal statement belongs to the innermost loop (CONTINUE or an executable statement);
                # nested loops may share one terminal label
                if term not in closed:
                    tl, tt = code_stmts[pos[0]]
                    pos[0] += 1
                    closed.add(term)
                    if re.sub(r"\s+", "", tt.upper()) != "CONTINUE":
                        body_nodes.append(("", ["stmt", tt]))
                nodes.append((lab, ["do", term, m.group(2), m.group(3), body_nodes]))
                continue
            nodes.append((lab, ["stmt", txt]))
        return nodes

    top = parse_block(lambda l, k: False)

    def gen_nodes(nodes, ind, loops):
        for lab, node in nodes:
            if node[0] == "stmt":
                gen_stmt(node[1], ind, loops)
            elif node[0] == "if":
                first = True
                for cond, blk in node[1]:
                    emit(ind, ("if " if first else "elif ") + tr.expr(cond) + ":")
                    gen_nodes(blk, ind + 1, loops)
                    if not blk:
                        emit(ind + 1, "pass")
                    first = False
                if node[2] is not None:
                    emit(ind, "else:")
                    gen_nodes(node[2], ind + 1, loops)
                    if not node[2]:
                        emit(ind + 1, "pass")
            elif node[0] == "do":
                _, term, var, rng, body_nodes = node
                parts = split_args(rng)
                a, b = tr.expr(parts[0]), tr.expr(parts[1])
                c = tr.expr(parts[2]) if len(parts) > 2 else "1"
                emit(ind, "for %s in _frange(%s, %s, %s):" % (var, a, b, c))
                gen_nodes(body_nodes, ind + 1, loops + [term])
                emit(ind + 1, "pass")

    def rewrite_branch(key):
        """Replace branch-coded kinks (IF (V.LT.0) V=-V, IF (T.GT.0) F=F+c*T, IF (V.LT.0) F=F-c*V) by the
        equivalent ABS / plus-function statements, so that they can be smoothed.  Value-preserving."""
        k2 = re.sub(r"\s+", "", fix_numbers(key))
        m = re.match(r"IF\(([A-Z][A-Z0-9]*)\.LT\.0\.0e0\)([A-Z][A-Z0-9]*)=-([A-Z][A-Z0-9]*)$", k2)
        if m and m.group(1) == m.group(2) == m.group(3):
            return "%s=ABS(%s)" % (m.group(1), m.group(1))
        m = re.match(r"IF\(([A-Z][A-Z0-9]*)\.GT\.0\.0e0\)([A-Z][A-Z0-9]*)=([A-Z][A-Z0-9]*)\+(.+)\*([A-Z][A-Z0-9]*)$", k2)
        if m and m.group(2) == m.group(3) and m.group(1) == m.group(5):
            return "%s=%s+%s*PLUS(%s)" % (m.group(2), m.group(2), m.group(4), m.group(1))
        m = re.match(r"IF\((.+?)\.LT\.0\.0e0\)([A-Z][A-Z0-9]*)=([A-Z][A-Z0-9]*)-(.+)\*(.+)$", k2)
        if m and m.group(2) == m.group(3) and m.group(1) == m.group(5):
            return "%s=%s+%s*PLUS(-%s)" % (m.group(2), m.group(2), m.group(4), m.group(1))
        return key

    def gen_stmt(txt, ind, loops):
        up = txt.upper().strip()
        key = rewrite_branch(re.sub(r"\s+", "", up))
        if key in ("RETURN", "END"):
            emit(ind, ret)
            return
        if key == "CONTINUE":
            emit(ind, "pass")
            return
        m = re.match(r"GOTO\(([\d,]+)\),(.*)$", key)
        if m:
            labs = m.group(1).split(",")
            sel = tr.expr(m.group(2))
            emit(ind, "_k = int(%s)" % sel)
            emit(ind, "_pc = (%s)[_k-1]" % ("[" + ",".join(labs) + "]"))
            emit(ind, "continue")
            return
        m = re.match(r"GOTO(\d+)$", key)
        if m:
            tgt = m.group(1)
            if loops and tgt == loops[-1]:
                emit(ind, "continue")
            elif loops:
                raise Unsupported("GO TO %s out of DO loop" % tgt)
            else:
                emit(ind, "_pc = %s" % tgt)
                emit(ind, "continue")
            return
        m = re.match(r"IF\((.*)\)(GOTO\d+|[A-Z][A-Z0-9]*(\(.*\))?=.*|RETURN)$", key)
        if m:
            # split condition from statement by matching the leading parenthesis
            k = match_paren(key, 2)
            cond, rest = key[3:k], key[k + 1:]
            emit(ind, "if %s:" % tr.expr(cond))
            gen_stmt(rest, ind + 1, loops)
            return
        if re.match(r"(OPEN|READ|CLOSE|WRITE|STOP|PRINT)", key):
            emit(ind, "raise UnsupportedFortran(%r)" % key[:40])
            return
        m = re.match(r"([A-Z][A-Z0-9]*(\(.*?\))?)=(.*)$", key)
        if m:
            lhs = tr.expr(m.group(1))
            emit(ind, "%s = %s" % (lhs, tr.expr(m.group(3))))
            return
        raise Unsupported("statement: " + txt)

    # top-level: state machine over GO TO targets
    labelled = []
    cur_label, cur_nodes = "0", []
    for lab, node in top:
        if lab in targets and lab:
            labelled.append((cur_label, cur_nodes))
            cur_label, cur_nodes = lab, []
        cur_nodes.append((lab, node))
    labelled.append((cur_label, cur_nodes))
    emit(1, "_pc = 0")
    emit(1, "while True:")
    order = [l for l, _ in labelled]
    for idx, (lab, nodes) in enumerate(labelled):
        emit(2, "if _pc == %s:" % lab)
        gen_nodes(nodes, 3, [])
        if idx + 1 < len(labelled):
            emit(3, "_pc = %s" % order[idx + 1])
            emit(3, "continue")
        else:
            emit(3, ret)
    emit(2, "raise RuntimeError('bad label %s' % _pc)")
    return "\n".join(lines)


HEADER = '''"""GENERATED by tools/fortran2py.py from the Luksan-Vlcek Fortran source %s.  Do not edit by hand.
Original authors: L. Luksan and J. Vlcek (Institute of Computer Science, Prague)."""
import numpy as np
from .fruntime import (_abs, _plus_fn, _sqrt, _exp, _sin, _cos, _atan, _dble, _max, _min, _sign, _cmplx, _conj,
                       _cdabs, _log, _frange, UnsupportedFortran)

_COMMON = {'Y': np.zeros(3000)}

'''


def main():
    src, dst = sys.argv[1], sys.argv[2]
    wanted = sys.argv[3:]
    subs = split_subroutines(read_lines(src))
    text = HEADER % src.split("/")[-1].split("\\")[-1]
    ok = []
    for nm, (n, params, body) in subs.items():
        if wanted and nm not in wanted:
            continue
        try:
            text += gen_subroutine(n, params, body) + "\n\n"
            ok.append(n)
        except Unsupported as e:
            text += "# %s: not transpiled (%s)\n\n" % (n, e)
    open(dst, "w", encoding="utf-8").write(text)
    print("transpiled:", ok)


if __name__ == "__main__":
    main()
