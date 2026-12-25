"""Exact check of the sector projections and of the closed formula for their
expectations on the smallest disc: centre vertex 0, rim 1-2-3, group S3.
Edges e1:1->2, e2:2->3, e3:3->1, s_i:0->i.  Gauge: x_e -> g_target x_e g_source^-1.
The operators z_a are stored as sparse matrices."""
import itertools

import numpy as np

G = list(itertools.permutations(range(3)))
N = 6
I = {p: i for i, p in enumerate(G)}
mul = np.array([[I[tuple(a[b[t]] for t in range(3))] for b in G] for a in G])
e = I[(0, 1, 2)]
inv = np.array([int(np.where(mul[a] == e)[0][0]) for a in range(N)])
ENDS = [(1, 2), (2, 3), (3, 1), (0, 1), (0, 2), (0, 3)]
size = N ** 6
idx = np.arange(size)
X = [(idx // N ** j) % N for j in range(6)]


def perm(g):
    """index of g.x for every configuration x"""
    out = np.zeros(size, np.int64)
    for j, (s, t) in enumerate(ENDS):
        out += mul[mul[g[t], X[j]], inv[g[s]]] * N ** j
    return out


def prod(*a):
    r = a[0]
    for b in a[1:]:
        r = mul[r, b]
    return r


faces = [prod(inv[X[4]], X[0], X[3]), prod(inv[X[5]], X[1], X[4]), prod(inv[X[3]], X[2], X[5])]
hol = prod(X[2], X[1], X[0])  # boundary holonomy based at vertex 1


def order(a):
    k, p = 1, a
    while p != e:
        p = mul[p, a]
        k += 1
    return k


classes = []
for h in range(N):
    c = sorted({int(mul[mul[t, h], inv[t]]) for t in range(N)})
    if c not in classes:
        classes.append(c)

anyons = []  # class, representative, centraliser, character, dimension
for C in classes:
    h0 = C[0]
    Z = [k for k in range(N) if mul[k, h0] == mul[h0, k]]
    if len(Z) == 6:
        chars = [{k: 1 for k in Z},
                 {k: (-1 if order(k) == 2 else 1) for k in Z},
                 {k: {1: 2, 2: 0, 3: -1}[order(k)] for k in Z}]
    else:
        gen = next(k for k in Z if order(k) == len(Z))
        chars = []
        for j in range(len(Z)):
            ch, p = {}, e
            for n in range(len(Z)):
                ch[int(p)] = np.exp(2j * np.pi * j * n / len(Z))
                p = int(mul[p, gen])
            chars.append(ch)
    for ch in chars:
        anyons.append((C, h0, Z, ch, int(round(abs(ch[e])))))
assert len(anyons) == 8 and sum((len(a[0]) * a[4]) ** 2 for a in anyons) == 36

# nonzero entries of all P_y U_kappa with kappa in Stab(y): (row x, column, kappa_1, holonomy)
rows, cols, k1s, keys = [], [], [], []
for k in itertools.product(range(N), repeat=3):
    g = (e,) + k
    fixed = np.ones(size, bool)
    for j in range(3):
        s, t = ENDS[j]
        fixed &= mul[mul[g[t], X[j]], inv[g[s]]] == X[j]
    r = idx[fixed]
    if len(r) == 0:
        continue
    ginv = (e,) + tuple(int(inv[a]) for a in k)
    rows.append(r)
    cols.append(perm(ginv)[r])
    k1s.append(np.full(len(r), k[0]))
    keys.append(np.full(len(r), k[0] * 36 + k[1] * 6 + k[2]))
rows, cols, k1s, keys = map(np.concatenate, (rows, cols, k1s, keys))
print("nonzero entries", len(rows), flush=True)

vals = []
for C, h0, Z, ch, d in anyons:
    L = np.zeros((N, N), complex)  # [kappa_1, holonomy]
    for h in C:
        t = next(t for t in range(N) if mul[mul[t, h0], inv[t]] == h)
        for k1 in range(N):
            u = int(mul[mul[inv[t], k1], t])
            if u in ch:
                L[k1, h] = d / len(Z) * ch[u]
    vals.append(L[k1s, hol[rows]])


def Z_apply(a, v):
    w = vals[a] * v[cols]
    return np.bincount(rows, w.real, size) + 1j * np.bincount(rows, w.imag, size)


rng = np.random.default_rng(1)
v = rng.standard_normal(size) + 1j * rng.standard_normal(size)
zs = [Z_apply(a, v) for a in range(8)]
err = max(np.abs(Z_apply(a, zs[b]) - (zs[a] if a == b else 0)).max() for a in range(8) for b in range(8))
print("orthogonal idempotents, max err %.1e" % err)
print("sum to identity, max err %.1e" % np.abs(sum(zs) - v).max())

tests = []  # operators that must commute with every z_a
for vert in range(4):  # gauge transformations at single vertices, as permutations
    for g1 in (1, 2):
        g = [e] * 4
        g[vert] = g1
        p = np.argsort(perm(tuple(g)))
        tests.append(lambda w, p=p: w[p])
for j in range(3):  # boundary edge variables
    f = (X[j] == 2).astype(float)
    tests.append(lambda w, f=f: f * w)
for fc in faces:
    f = (fc == e).astype(float)
    tests.append(lambda w, f=f: f * w)
# Single-vertex gauge transformations (centre and boundary), the boundary edge
# variables and the face terms.
comm = max(np.abs(Z_apply(a, op(v)) - op(zs[a])).max() for a in range(8) for op in tests)
print("commutation, max err %.1e" % comm)

centre = [perm((g, e, e, e)) for g in range(N)]
whole = {}
for key in np.unique(keys):
    k = (int(key) // 36, (int(key) // 6) % 6, int(key) % 6)
    whole[int(key)] = perm((e,) + k)
# flag[g0][entry]: does the gauge transformation (g0, kappa) fix the row configuration
flag = np.zeros((N, len(rows)), bool)
for key, p in whole.items():
    sel = keys == key
    r = rows[sel]
    for g0 in range(N):
        flag[g0, sel] = centre[g0][p[r]] == r
trivial = keys == e * 43

for beta in (0.0, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0):
    q = np.exp(-beta)
    F = np.ones(size)
    for fc in faces:
        F *= np.where(fc == e, 1.0, q)
    w = [(q + (1 - q) / N) if g == e else (1 - q) / N for g in range(N)]
    r = (1 - q) / (1 + (N - 1) * q)
    Ztot = sum(w[g] * F[perm((g, e, e, e)) == idx].sum() for g in range(N))
    weight = sum(w[g] * flag[g] for g in range(N)) * F[rows] / Ztot
    worst_k1, worst_exact, total = 0.0, 0.0, 0.0
    for a, (C, h0, Zc, ch, d) in enumerate(anyons):
        tot = (vals[a] * weight).sum()
        k1 = (vals[a][trivial] * weight[trivial]).sum()
        pred = d * d / len(Zc) * (len(C) / N * (1 - r ** 3) + (r ** 3 if h0 == e else 0))
        exact = 0
        for k in Zc:
            hk = sum(1 for j in range(N) if mul[j, k] == mul[k, j])
            nu = r + (1 - r) * hk / N
            lam = 1.0 if k == e else r  # r^(number of interior vertices)
            exact += np.conj(ch[k]) * lam * ((nu ** 3 - r ** 3) / hk + (r ** 3 if h0 == e else 0))
        exact *= len(C) * d / len(Zc)
        worst_k1 = max(worst_k1, abs(k1 - pred))
        worst_exact = max(worst_exact, abs(tot - exact))
        total += tot
        if beta in (0.0, 1.0, 4.0):
            print("  beta %.1f |C|=%d dim=%d  value %.8f  formula %.8f" % (beta, len(C), d, tot.real, exact.real))
    print("beta %.1f r %.4f: sum of weights %.12f, max error kappa=1 %.1e, closed formula %.1e"
          % (beta, r, total.real, worst_k1, worst_exact), flush=True)
    assert worst_exact < 1e-10 and worst_k1 < 1e-10
print("all checks passed")
