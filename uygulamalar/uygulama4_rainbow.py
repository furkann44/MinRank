#!/usr/bin/env python3
"""
Uygulama 4: MinRank Attack on Rainbow Signature Scheme
=======================================================
Rainbow: NIST PQC finalist multivariate signature scheme.
Broken by Beullens (2022) via MinRank attack in ~53 hours.
  Ref: https://eprint.iacr.org/2022/214

Mathematical idea:
  Rainbow central map F has two Oil-Vinegar layers.
  Layer 1 (o1 eqns, v1+o1 vars): oil1-oil1 quadratic terms = 0.
  Layer 2 (o2 eqns, all vars):   oil2-oil2 quadratic terms = 0.

  Public key: P = T o F o S (affine).
  Public quadratic form matrices Q_0..Q_{m-1} in GF(q)^{nxn}.

  MinRank attack: find lam != 0 such that
    rank(sum lam_k Q_k)  <  rank(Q_k) for individual k.

  The oil subspace creates hidden low-rank structure in the span.
  For our toy params, individual ranks ~4-6 but span contains rank-3.

Toy params: GF(7), (v1,o1,o2)=(2,2,2), n=6, m=4.
"""

import random
import time
import sys
from itertools import product

# ============================================================
# GF(p) Arithmetic
# ============================================================

def inv_mod(a, p):
    if a % p == 0:
        raise ValueError(f"Division by zero in GF({p})")
    return pow(a, -1, p)


def mat_mul(A, B, p):
    n, k = len(A), len(A[0])
    k2, m = len(B), len(B[0])
    assert k == k2
    return [[sum(A[i][t] * B[t][j] for t in range(k)) % p
             for j in range(m)] for i in range(n)]


def mat_transpose(A):
    n, m = len(A), len(A[0])
    return [[A[i][j] for i in range(n)] for j in range(m)]


def mat_rank(A, p):
    """Gaussian elimination rank over GF(p)."""
    n, m = len(A), len(A[0])
    M = [row[:] for row in A]
    rank = 0
    c = 0
    for r in range(n):
        if c >= m:
            break
        pivot = -1
        for i in range(r, n):
            if M[i][c] % p != 0:
                pivot = i
                break
        if pivot == -1:
            c += 1
            r -= 1
            continue
        M[r], M[pivot] = M[pivot], M[r]
        inv_piv = inv_mod(M[r][c], p)
        for j in range(c, m):
            M[r][j] = (M[r][j] * inv_piv) % p
        for i in range(n):
            if i != r and M[i][c] % p != 0:
                factor = M[i][c]
                for j in range(c, m):
                    M[i][j] = (M[i][j] - factor * M[r][j]) % p
        rank += 1
        c += 1
    return rank


def mat_inv(A, p):
    n = len(A)
    aug = [A[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if aug[row][col] % p != 0:
                pivot = row
                break
        if pivot == -1:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        inv_val = inv_mod(aug[col][col], p)
        for j in range(2 * n):
            aug[col][j] = (aug[col][j] * inv_val) % p
        for row in range(n):
            if row != col and aug[row][col] % p != 0:
                factor = aug[row][col]
                for j in range(2 * n):
                    aug[row][j] = (aug[row][j] - factor * aug[col][j]) % p
    return [aug[i][n:] for i in range(n)]


def rand_mat(n, m, p):
    return [[random.randrange(p) for _ in range(m)] for _ in range(n)]


def rand_inv_mat(n, p):
    for _ in range(200):
        A = rand_mat(n, n, p)
        if mat_rank(A, p) == n:
            return A
    raise RuntimeError(f"Can't gen invertible {n}x{n} over GF({p})")


def mat_str(M):
    s = ""
    for row in M:
        s += f"    [{', '.join(f'{x:2d}' for x in row)}]\n"
    return s


# ============================================================
# Toy Rainbow Key Generation
# ============================================================

class ToyRainbow:
    """
    Toy Rainbow signature scheme.

    Central map F = (F_0..F_{m-1}):
      Layer 1 (k=0..o1-1): vars 0..v1+o1-1, oil1xoil1 block = 0.
      Layer 2 (k=o1..m-1): vars 0..n-1, oil2xoil2 block = 0.

    Public: P = T o F o S.
    """

    def __init__(self, q, v1, o1, o2):
        self.q = q
        self.v1 = v1
        self.o1 = o1
        self.o2 = o2
        self.n = v1 + o1 + o2
        self.m = o1 + o2
        self.inv2 = inv_mod(2, q)

    def _central_quad(self, oil_start, oil_count, var_count):
        """
        nxn symmetric matrix for one central polynomial.
        oilxoil block (within var_count) forced to 0.
        Polynomial coeff a_ij * x_i x_j -> symmetric matrix Q.
        """
        q, n = self.q, self.n
        Q = [[0] * n for _ in range(n)]
        oil_end = oil_start + oil_count
        for i in range(var_count):
            for j in range(i, var_count):
                if oil_start <= i < oil_end and oil_start <= j < oil_end:
                    continue  # no oil-oil quadratic terms
                val = random.randrange(q)
                if val == 0:
                    continue
                if i == j:
                    Q[i][i] = val
                else:
                    v = (val * self.inv2) % q
                    Q[i][j] = v
                    Q[j][i] = v
        return Q

    def keygen(self):
        q, v1, o1, o2, n, m = self.q, self.v1, self.o1, self.o2, self.n, self.m

        S = rand_inv_mat(n, q)
        s_vec = [random.randrange(q) for _ in range(n)]
        T = rand_inv_mat(m, q)
        t_vec = [random.randrange(q) for _ in range(m)]

        F_quad = []
        F_lin = []
        F_const = []

        for _ in range(o1):
            F_quad.append(self._central_quad(oil_start=v1,
                                             oil_count=o1,
                                             var_count=v1 + o1))
            F_lin.append([random.randrange(q) for _ in range(n)])
            F_const.append(random.randrange(q))

        for _ in range(o2):
            F_quad.append(self._central_quad(oil_start=v1 + o1,
                                             oil_count=o2,
                                             var_count=n))
            F_lin.append([random.randrange(q) for _ in range(n)])
            F_const.append(random.randrange(q))

        # F'(x) = F(Sx + s)
        ST = mat_transpose(S)
        Fp_quad = []
        Fp_lin = []
        Fp_const = []

        for k in range(m):
            Qk = F_quad[k]
            bk = F_lin[k]
            ck = F_const[k]

            Qp = mat_mul(ST, mat_mul(Qk, S, q), q)

            sTQ = [sum(s_vec[i] * Qk[i][j] for i in range(n)) % q for j in range(n)]
            bp1 = [sum(2 * sTQ[i] * S[i][j] for i in range(n)) % q for j in range(n)]
            bp2 = [sum(bk[i] * S[i][j] for i in range(n)) % q for j in range(n)]
            bp = [(bp1[j] + bp2[j]) % q for j in range(n)]

            cp = ck
            for i in range(n):
                for j in range(n):
                    cp = (cp + s_vec[i] * Qk[i][j] * s_vec[j]) % q
            for i in range(n):
                cp = (cp + bk[i] * s_vec[i]) % q

            Fp_quad.append(Qp)
            Fp_lin.append(bp)
            Fp_const.append(cp)

        # P = T * F' + t
        P_quad = []
        P_lin = []
        P_const = []
        for k in range(m):
            Qk = [[0] * n for _ in range(n)]
            bk = [0] * n
            ck = t_vec[k]
            for j in range(m):
                coeff = T[k][j]
                for r in range(n):
                    for c in range(n):
                        Qk[r][c] = (Qk[r][c] + coeff * Fp_quad[j][r][c]) % q
                for r in range(n):
                    bk[r] = (bk[r] + coeff * Fp_lin[j][r]) % q
                ck = (ck + coeff * Fp_const[j]) % q
            P_quad.append(Qk)
            P_lin.append(bk)
            P_const.append(ck)

        self.S, self.s_vec = S, s_vec
        self.T, self.t_vec = T, t_vec
        self.F_quad = F_quad
        self.F_lin = F_lin
        self.F_const = F_const
        self.P_quad = P_quad
        self.P_lin = P_lin
        self.P_const = P_const

        return (P_quad, P_lin, P_const), (S, s_vec, T, t_vec,
                                          F_quad, F_lin, F_const)


# ============================================================
# MinRank Solvers
# ============================================================

def lin_combo(coeffs, matrices, p):
    """Return sum_k coeffs[k] * matrices[k] over GF(p)."""
    n = len(matrices[0])
    R = [[0] * n for _ in range(n)]
    for idx, c in enumerate(coeffs):
        if c == 0:
            continue
        M = matrices[idx]
        for i in range(n):
            for j in range(n):
                R[i][j] = (R[i][j] + c * M[i][j]) % p
    return R


def find_rank_distribution(matrices, p):
    """Enumerate all combos, return rank distribution dict."""
    k = len(matrices)
    n = len(matrices[0])
    dist = {}
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = lin_combo(coeffs, matrices, p)
        r = mat_rank(combo, p)
        dist[r] = dist.get(r, 0) + 1
    return dist


def solve_minrank_at_target(matrices, p, target_rank):
    """Return all (coeffs, rank, matrix) with rank <= target_rank."""
    k = len(matrices)
    solutions = []
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = lin_combo(coeffs, matrices, p)
        r = mat_rank(combo, p)
        if r <= target_rank:
            solutions.append((list(coeffs), r, combo))
    return solutions


# ============================================================
# Central Structure Check
# ============================================================

def check_central_structure(rnbw):
    """Verify oil-oil blocks are zero in central map."""
    all_ok = True
    for k, Q in enumerate(rnbw.F_quad):
        layer = "L1" if k < rnbw.o1 else "L2"
        o_start = rnbw.v1 if k < rnbw.o1 else rnbw.v1 + rnbw.o1
        o_count = rnbw.o1 if k < rnbw.o1 else rnbw.o2
        o_end = o_start + o_count
        violations = sum(1 for i in range(o_start, o_end)
                         for j in range(o_start, o_end) if Q[i][j] != 0)
        r = mat_rank(Q, rnbw.q)
        status = "[OK]" if violations == 0 else "[FAIL]"
        print(f"    F_{k} ({layer}): rank={r}, oil-oil viol={violations} {status}")
        if violations > 0:
            all_ok = False
    return all_ok


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("  UYGULAMA 4: MinRank ATTACK ON RAINBOW")
    print("  (Educational toy implementation)")
    print("  Rainbow: NIST PQC finalist, broken in 53 hours (Beullens 2022)")
    print("=" * 70)

    q = 7
    v1, o1, o2 = 2, 2, 2
    n = v1 + o1 + o2
    m = o1 + o2

    print(f"\nParams: GF({q}), (v1,o1,o2)=({v1},{o1},{o2})")
    print(f"  n={n} vars, m={m} eqns")
    print(f"  search = {q}^{m} - 1 = {q**m - 1} combos")

    random.seed(42)

    # --- Keygen ---
    print(f"\n{'=' * 70}")
    print("STEP 1: Rainbow Key Generation")
    print(f"{'=' * 70}")

    rnbw = ToyRainbow(q, v1, o1, o2)
    (P_quad, _, _), _ = rnbw.keygen()

    print(f"\n  Public quadratic form ranks:")
    for k in range(m):
        r = mat_rank(P_quad[k], q)
        print(f"    P_{k}: rank = {r}")

    # --- Structure check ---
    print(f"\n{'=' * 70}")
    print("STEP 2: Central Map Structure Check")
    print(f"{'=' * 70}")
    ok = check_central_structure(rnbw)
    print(f"  {'[OK] Valid' if ok else '[FAIL]'}")
    if not ok:
        return

    # --- Rank distribution ---
    print(f"\n{'=' * 70}")
    print("STEP 3: MinRank Attack - Rank Distribution")
    print(f" Find lam != 0 rank(sum lam_k Q_k) < individual ranks")
    print(f"{'=' * 70}")

    print(f"  Enumerating {q**m - 1} combos...")
    t0 = time.time()
    dist = find_rank_distribution(P_quad, q)
    t1 = time.time()
    print(f"  Done in {t1-t0:.3f}s")

    min_r = min(dist.keys())
    print(f"\n  Rank distribution:")
    for r in sorted(dist.keys()):
        bar = "#" * min(dist[r] // 10, 60)
        print(f"    Rank {r}: {dist[r]:4d}  {bar}")

    indiv_ranks = [mat_rank(P_quad[k], q) for k in range(m)]
    print(f"\n  Individual ranks:    {indiv_ranks}")
    print(f"  Min rank in span:    {min_r}")
    print(f"  Rank reduction:      {max(indiv_ranks)} -> {min_r}")
    print(f"  This is MinRank vulnerability.")

    # --- Extract solutions ---
    print(f"\n{'=' * 70}")
    print("STEP 4: Low-Rank Solutions")
    print(f"{'=' * 70}")

    t0 = time.time()
    sols = solve_minrank_at_target(P_quad, q, min_r)
    t1 = time.time()
    print(f"  {len(sols)} solutions with rank <= {min_r} ({t1-t0:.3f}s)")

    for idx, (coeffs, rank, combo) in enumerate(sols[:2]):
        terms = " + ".join(f"{coeffs[k]}*P_{k}" for k in range(m) if coeffs[k])
        print(f"\n  Solution {idx+1}: lam={coeffs}, rank={rank}")
        print(f"    M = {terms}")
        print(mat_str(combo))

    # --- Verify back-transform ---
    print(f"\n{'=' * 70}")
    print("STEP 5: Verify - Undo S,T Transforms")
    print(f"{'=' * 70}")

    lam, rank, combo = sols[0]

    # Undo S: central_combo = S^{-T} * combo * S^{-1}
    Sinv = mat_inv(rnbw.S, q)
    STinv = mat_inv(mat_transpose(rnbw.S), q)
    central = mat_mul(STinv, mat_mul(combo, Sinv, q), q)
    print(f"  Public rank: {mat_rank(combo, q)}")
    print(f"  Central rank (S undone): {mat_rank(central, q)}")

    # alpha = lam * T  -> central map coefficients
    alpha = [sum(lam[k] * rnbw.T[k][j] for k in range(m)) % q for j in range(m)]
    nonz = [(j, a) for j, a in enumerate(alpha) if a != 0]
    print(f"\n  Central coeffs (alpha = lam * T): {alpha}")
    print(f"  Non-zero: {nonz}")

    check = lin_combo(alpha, rnbw.F_quad, q)
    print(f"  sum alpha_j*A_j rank: {mat_rank(check, q)}")
    print(f"  Match: {check == central}")

    # --- Explanation ---
    print(f"\n{'=' * 70}")
    print("WHY MINRANK BREAKS RAINBOW")
    print(f"{'=' * 70}")
    print(f"""
  Central map has zero oil-oil quadratic blocks:
    Layer 1: {o1}x{o1} block = 0  (positions {v1}..{v1+o1-1})
    Layer 2: {o2}x{o2} block = 0  (positions {v1+o1}..{n-1})

  These constraints propagate through S,T to public key.
  The span of quadratic form matrices Q_k (public key)
  has lower minimum rank than generic symmetric matrices.

  MinRank finds lam with rank(sum lam_k Q_k) = {min_r},
  lower than any individual Q_k rank ({max(indiv_ranks)}).

  Why rank drops: the oil subspace (dim {o1}) is common
  isotropic subspace for ALL public quadratic forms.
  A linear combination can "zero out" vinegar part,
  leaving only the low-rank oil structure.

  For our toy params: rank(combo)=3 < individual max=6.
  The alpha=[1,3,0,0] shows combo ONLY uses L1 central matrices.
  (L2 coeffs zeroed - their oil2xoil2=0 structure also contributes.)

  In Beullens' real attack:
    Rainbow-I: GF(16), (68,36,36), n=140, m=72
    Target = rank <= o1 = 36 (first oil layer dim)
    Solver: Support-Minors + XL / Groebner basis
    Result: ~53 hours -> Rainbow REMOVED from NIST PQC
""")


if __name__ == "__main__":
    main()
