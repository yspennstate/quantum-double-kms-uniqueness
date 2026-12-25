"""Partial trace of the sector projections over one boundary edge and one spoke,
on the smallest disc for S3 (same setup as check_sectors_sparse.py).  The result
should be d_a^2/36 times the identity."""
import io, contextlib, itertools
import numpy as np

src = open("check_sectors_sparse.py", encoding="utf-8").read()
src = src.split("vals = []")[0]
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)

worst = 0.0
for e_bdy, e_spoke in ((0, 3), (0, 4), (1, 4)):      # boundary edge, spoke at one of its ends
    R = (e_bdy, e_spoke)
    rest = [j for j in range(6) if j not in R]
    rest_index = sum(X[j] * N ** i for i, j in enumerate(rest))
    m = N ** len(rest)
    keep = np.ones(len(rows), bool)
    for j in R:
        keep &= X[j][rows] == X[j][cols]
    r, c = rest_index[rows[keep]], rest_index[cols[keep]]
    for C, h0, Z, ch, d in anyons:
        L = np.zeros((N, N), complex)
        for h in C:
            t = next(t for t in range(N) if mul[mul[t, h0], inv[t]] == h)
            for k1 in range(N):
                u = int(mul[mul[inv[t], k1], t])
                if u in ch:
                    L[k1, h] = d / len(Z) * ch[u]
        v = L[k1s[keep], hol[rows[keep]]] / N ** len(R)
        M = np.zeros((m, m), complex)
        np.add.at(M, (r, c), v)
        target = (len(C) * d) ** 2 / N ** 2
        worst = max(worst, float(np.abs(M - target * np.eye(m)).max()))
    print("R =", R, "max |E_R(z_a) - d_a^2/36| =", worst, flush=True)
assert worst < 1e-12
print("reset identity holds for all 8 types")
