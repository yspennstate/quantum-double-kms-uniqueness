"""Curves of the S_3 figure, and a check of the S_3 table against the general formula.

Writes fig_s3.tex next to this file.  Standard library only.
"""
import cmath
import itertools
import math
import os

G = list(itertools.permutations(range(3)))
E = (0, 1, 2)


def mul(a, b):
    return tuple(a[b[i]] for i in range(3))


def inv(a):
    out = [0, 0, 0]
    for i, v in enumerate(a):
        out[v] = i
    return tuple(out)


def order(a):
    n, p = 1, a
    while p != E:
        p, n = mul(p, a), n + 1
    return n


def sign(a):
    return -1 if order(a) == 2 else 1


def cent(k):
    return [g for g in G if mul(g, k) == mul(k, g)]


def rate(beta):
    q = math.exp(-beta)
    return (1 - q) / (1 + (len(G) - 1) * q)


def types():
    """(name, chosen element c, class size, dim pi, character on Z(c))."""
    t = next(g for g in G if order(g) == 2)
    c = next(g for g in G if order(g) == 3)
    w = cmath.exp(2j * math.pi / 3)
    cyc = {E: 0, c: 1, mul(c, c): 2}
    std = {1: 2, 2: 0, 3: -1}
    return [
        ("A", E, 1, 1, lambda k: 1),
        ("B", E, 1, 1, sign),
        ("C", E, 1, 2, lambda k: std[order(k)]),
        ("D", t, 3, 1, lambda k: 1),
        ("E", t, 3, 1, lambda k: 1 if k == E else -1),
        ("F", c, 2, 1, lambda k: 1),
        ("G", c, 2, 1, lambda k: w ** cyc[k]),
        ("H", c, 2, 1, lambda k: w ** (2 * cyc[k])),
    ]


def general(beta, n):
    r = rate(beta)
    N, M = 4 * n * n, (2 * n - 1) ** 2
    out = {}
    for name, c, size, dim, chi in types():
        total = 0
        for k in cent(c):
            z = cent(k)
            nu = r + (1 - r) * len(z) / len(G)
            lam = 1 if k == E else r ** M
            body = (r ** N if c == E else 0) + (nu ** N - r ** N) / len(z)
            total += chi(inv(k)) * lam * body
        val = size * dim / len(cent(c)) * total
        assert abs(complex(val).imag) < 1e-12
        out[name] = complex(val).real
    return out


def table(beta, n):
    r = rate(beta)
    N, M = 4 * n * n, (2 * n - 1) ** 2
    u = r ** M
    s1 = (1 - r ** N) / 6
    s2 = (((1 + 2 * r) / 3) ** N - r ** N) / 2
    s3 = (((1 + r) / 2) ** N - r ** N) / 3
    t1, t2, t3 = r ** N + s1, r ** N + s2, r ** N + s3
    g = 2 * (s1 - u * s3) / 3
    return {
        "A": (t1 + 3 * u * t2 + 2 * u * t3) / 6,
        "B": (t1 - 3 * u * t2 + 2 * u * t3) / 6,
        "C": 2 * (t1 - u * t3) / 3,
        "D": 3 * (s1 + u * s2) / 2,
        "E": 3 * (s1 - u * s2) / 2,
        "F": 2 * (s1 + 2 * u * s3) / 3,
        "G": g,
        "H": g,
    }


def check():
    worst = 0.0
    lowest = 1.0
    for n in (1, 2, 3, 4):
        for i in range(0, 401):
            beta = i * 0.05
            a, b = general(beta, n), table(beta, n)
            worst = max(worst, max(abs(a[k] - b[k]) for k in a))
            worst = max(worst, abs(sum(a.values()) - 1))
            lowest = min(lowest, min(a.values()))
    at0 = general(0.0, 1)
    d2 = dict(zip("ABCDEFGH", (1, 1, 4, 9, 9, 4, 4, 4)))
    assert max(abs(at0[k] - d2[k] / 36) for k in at0) < 1e-12
    assert abs(general(40.0, 3)["A"] - 1) < 1e-9
    print("largest disagreement (table, general formula, sum = 1): %.2e" % worst)
    print("smallest probability found: %.2e" % lowest)
    assert worst < 1e-12 and lowest > -1e-12


# name: (line style, marker, beta of the first marker).  H equals G.
STYLES = {
    "A": ("very thick", None, 0),
    "B": ("thick,dashed", None, 0),
    "C": ("very thick,dotted", None, 0),
    "D": ("thin", "disc", 0.3),
    "E": ("thin", "circle", 0.9),
    "F": ("thin,dash pattern=on 4pt off 1.5pt on 1pt off 1.5pt", "square", 0.5),
    "G": ("thin,dash pattern=on 4pt off 1.5pt on 1pt off 1.5pt", "box", 1.1),
}


def marker(kind, x, y):
    if kind == "disc":
        return r"\fill (%.3f,%.3f) circle (1.7pt);" % (x, y)
    if kind == "circle":
        return r"\draw[fill=white] (%.3f,%.3f) circle (1.7pt);" % (x, y)
    opt = r"\fill" if kind == "square" else r"\draw[fill=white]"
    return r"%s (%.3f,%.3f) ++(-1.6pt,-1.6pt) rectangle ++(3.2pt,3.2pt);" % (opt, x, y)


def panel(n, xoff, ylabel):
    sx, sy, ymax = 5.4 / 7.0, 11.0, 0.45
    L = [r"\begin{scope}[shift={(%.2f,0)}]" % xoff,
         r"\draw (0,0) rectangle (%.3f,%.3f);" % (7 * sx, ymax * sy)]
    for x in range(8):
        L.append(r"\draw (%.3f,0)--(%.3f,0.08) node[pos=0,below] {\scriptsize %d};" % (x * sx, x * sx, x))
    for k in range(5):
        y = k / 10
        L.append(r"\draw (0,%.3f)--(0.08,%.3f) node[pos=0,left] {\scriptsize %.1f};" % (y * sy, y * sy, y))
    L.append(r"\node at (%.3f,%.3f) {$n=%d$};" % (3.5 * sx, ymax * sy + 0.3, n))
    L.append(r"\node at (%.3f,-0.65) {$\beta$};" % (3.5 * sx))
    if ylabel:
        L.append(r"\node[rotate=90] at (-0.95,%.3f) {$\varphi_\beta(z_a)$};" % (ymax * sy / 2))
    L.append(r"\begin{scope}")
    L.append(r"\clip (0,0) rectangle (%.3f,%.3f);" % (7 * sx, ymax * sy))
    for name, (st, mark, first) in STYLES.items():
        pts = " ".join("(%.3f,%.3f)" % (i / 10 * sx, table(i / 10, n)[name] * sy) for i in range(71))
        L.append(r"\draw[%s] plot coordinates {%s};" % (st, pts))
        if mark:
            for k in range(6):
                beta = first + 1.2 * k
                L.append(marker(mark, beta * sx, table(beta, n)[name] * sy))
    L.append(r"\end{scope}")
    L.append(r"\end{scope}")
    return L


def figure():
    L = [r"\begin{figure}[tbp]", r"\begin{center}", r"\begin{tikzpicture}"]
    L += panel(1, 0.0, True)
    L += panel(2, 6.3, False)
    x = 0.4
    for name, (st, mark, _) in STYLES.items():
        if name == "H":
            continue
        label = "$G$, $H$" if name == "G" else "$%s$" % name
        L.append(r"\draw[%s] (%.2f,-1.25)--(%.2f,-1.25) node[right] {%s};" % (st, x, x + 0.55, label))
        if mark:
            L.append(marker(mark, x + 0.275, -1.25))
        x += 1.6
    L += [r"\end{tikzpicture}", r"\end{center}",
          r"\caption{The probabilities of Table \ref{tab:s3} as functions of $\beta$. The vacuum $A$ leaves the "
          r"frame at large $\beta$, where it tends to $1$.}\label{fig:s3}",
          r"\end{figure}", ""]
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "fig_s3.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    check()
    figure()
    print("wrote fig_s3.tex")
