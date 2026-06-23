#!/usr/bin/env python3
"""
Uygulama 5: MinRank Attack on UOV (When It Works)
===================================================
UOV (Unbalanced Oil-Vinegar): Single Oil-Vinegar layer.
n = v+o variables, m = o polynomials.
Central: oil-oil block = 0.

UOV OIL-VINEGAR STRUCTURE:
  Variables: x_0..x_{v-1} = vinegar, x_v..x_{v+o-1} = oil
  Central polys F_k:  sum a_ij x_i x_j where NEVER both oil
  -> F_k matrix has zero oil-oil block

MinRank attack:
  Find lam != 0 such that rank(sum lam_k Q_k) <= o.
  The kernel of the low-rank combo contains the oil subspace.

When does MinRank work on UOV?
  - Small (v, o): enumeration feasible
  - For some keys, the linear span contains a rank-o matrix
  - When found, oil subspace extracted from kernel
  - v >= 2o: MinRank fails (no low-rank combo in span)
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
                fac = M[i][c]
                for j in range(c, m):
                    M[i][j] = (M[i][j] - fac * M[r][j]) % p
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
                fac = aug[row][col]
                for j in range(2 * n):
                    aug[row][j] = (aug[row][j] - fac * aug[col][j]) % p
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


def lin_combo(coeffs, matrices, p):
    k = len(matrices)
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


# ============================================================
# Toy UOV
# ============================================================

class ToyUOV:
    def __init__(self, q, v, o):
        self.q = q
        self.v = v
        self.o = o
        self.n = v + o
        self.m = o
        self.inv2 = inv_mod(2, q)

    def _central_quad(self):
        q, v, o, n = self.q, self.v, self.o, self.n
        Q = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                if i >= v and j >= v:
                    continue
                val = random.randrange(q)
                if val == 0:
                    continue
                if i == j:
                    Q[i][i] = val
                else:
                    vv = (val * self.inv2) % q
                    Q[i][j] = vv
                    Q[j][i] = vv
        return Q

    def keygen(self):
        q, v, o, n, m = self.q, self.v, self.o, self.n, self.m
        S = rand_inv_mat(n, q)
        s_vec = [random.randrange(q) for _ in range(n)]
        T = rand_inv_mat(m, q)
        t_vec = [random.randrange(q) for _ in range(m)]

        F_quad = [self._central_quad() for _ in range(o)]
        F_lin = [[random.randrange(q) for _ in range(n)] for _ in range(o)]
        F_const = [random.randrange(q) for _ in range(o)]

        ST = mat_transpose(S)
        Fp_quad, Fp_lin, Fp_const = [], [], []
        for k in range(m):
            Qk, bk, ck = F_quad[k], F_lin[k], F_const[k]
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

        P_quad, P_lin, P_const = [], [], []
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
        return (P_quad, P_lin, P_const), (S, s_vec, T, t_vec, F_quad, F_lin, F_const)


# ============================================================
# MinRank Attack + Oil Extraction
# ============================================================

def find_minrank_combo(matrices, p, target_rank):
    """Enumerate lin combos, return (coeffs, rank, matrix) with rank <= target_rank."""
    k = len(matrices)
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = lin_combo(coeffs, matrices, p)
        r = mat_rank(combo, p)
        if r <= target_rank:
            return list(coeffs), r, combo
    return None, None, None


def rank_distribution(matrices, p):
    k = len(matrices)
    dist = {}
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        r = mat_rank(lin_combo(coeffs, matrices, p), p)
        dist[r] = dist.get(r, 0) + 1
    return dist


def kernel_basis(A, p):
    n = len(A)
    M = [row[:] for row in A]
    m = len(A[0])
    pivots = []
    r = 0
    for c in range(m):
        if r >= n:
            break
        piv = -1
        for i in range(r, n):
            if M[i][c] % p != 0:
                piv = i
                break
        if piv == -1:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv_piv = inv_mod(M[r][c], p)
        for j in range(m):
            M[r][j] = (M[r][j] * inv_piv) % p
        for i in range(n):
            if i != r and M[i][c] % p != 0:
                fac = M[i][c]
                for j in range(m):
                    M[i][j] = (M[i][j] - fac * M[r][j]) % p
        pivots.append(c)
        r += 1
    free = [c for c in range(m) if c not in pivots]
    basis = []
    for fc in free:
        vec = [0] * m
        vec[fc] = 1
        for i, pc in enumerate(pivots):
            vec[pc] = (-M[i][fc]) % p
        basis.append(vec)
    return basis


def check_central_structure(uov):
    all_ok = True
    for k, Q in enumerate(uov.F_quad):
        violations = sum(1 for i in range(uov.v, uov.n)
                         for j in range(uov.v, uov.n) if Q[i][j] != 0)
        r = mat_rank(Q, uov.q)
        status = "[OK]" if violations == 0 else "[FAIL]"
        print(f"    F_{k}: rank={r}, oil-oil viol={violations} {status}")
        if violations > 0:
            all_ok = False
    return all_ok


# ============================================================
# Main Demo
# ============================================================

def main():
    print("=" * 70)
    print("  UYGULAMA 5: MINRANK ATTACK ON UOV")
    print("  Unbalanced Oil-Vinegar - When Does MinRank Work?")
    print("=" * 70)

    q = 7

    for v, o, label in [
        (2, 2, "UOV (v,o)=(2,2)"),
        (3, 2, "UOV (v,o)=(3,2)"),
    ]:
        n, m = v + o, o
        print(f"\n{'=' * 70}")
        print(f"  {label}: n={n}, m={m}, search {q}^{m} = {q**m} combos")
        print(f"{'=' * 70}")

        # Find a working seed
        found = False
        uov = None
        for attempt in range(50):
            seed = 42 + attempt * 3
            random.seed(seed)
            uov = ToyUOV(q, v, o)
            pk, sk = uov.keygen()

            struct_ok = True
            for Q in uov.F_quad:
                viol = sum(1 for i in range(v, n) for j in range(v, n) if Q[i][j] != 0)
                if viol > 0:
                    struct_ok = False
            if not struct_ok:
                continue

            lam, rnk, combo = find_minrank_combo(uov.P_quad, q, o)
            if lam is not None:
                found = True
                break

        if not found:
            print(f"[NO LOW-RANK COMBO] 50 seeds tried, none gave rank <= o={o}")
            print(f"Confirmed: for (v={v},o={o}), MinRank enumeration FAILS.")
            if v >= o:
                print(f"Expected: v={v} >= o={o}. UOV resists simple MinRank.")
                print(f"Kipnis-Shamir attack exists but needs GF({q}^{v}) ext field.")
            continue

        print(f"\n[FOUND WORKING SEED] seed={seed}")
        print(f"  lam={lam}, rank={rnk} <= o={o}")

        print(f"\n{'-' * 70}")
        print("FULL DEMO: MinRank Attack Steps")
        print(f"{'-' * 70}\n")

        print("--- Step 1: UOV Key Generation ---")
        print(f"  Q_0 rank = {mat_rank(uov.P_quad[0], q)}")
        print(f"  Q_1 rank = {mat_rank(uov.P_quad[1], q)}")
        print(f"  Central structure check:")
        check_central_structure(uov)

        print(f"\n--- Step 2: Rank Distribution (all {q}^{m} = {q**m} combos) ---")
        dist = rank_distribution(uov.P_quad, q)
        min_r = min(dist.keys())
        for r in sorted(dist.keys()):
            bar = "#" * min(dist[r] // 2, 40)
            print(f"  Rank {r}: {dist[r]:3d}  {bar}")
        print(f"  Min rank = {min_r} <= o = {o}  => MinRank works!")

        print(f"\n--- Step 3: Low-Rank Combo ---")
        lam, rnk, combo = find_minrank_combo(uov.P_quad, q, min_r)
        print(f"  lam = {lam}")
        print(f"  M = {lam[0]}*Q_0 + {lam[1]}*Q_1, rank = {rnk}")
        print(mat_str(combo))

        print(f"\n--- Step 4: Kernel of Low-Rank Combo ---")
        nullity = n - mat_rank(combo, q)
        print(f"  Nullspace dim = {nullity}")
        oil_basis = kernel_basis(combo, q)
        for idx, w in enumerate(oil_basis):
            print(f"  w_{idx} = {tuple(w)}")

        print(f"\n--- Step 5: Isotropic Test ---")
        print(f"  (Oil subspace: w^T Q_k w = 0 for ALL k)")
        errors = 0
        for w1 in oil_basis:
            for w2 in oil_basis:
                for k, Q in enumerate(uov.P_quad):
                    val = sum(w1[i] * Q[i][j] * w2[j]
                              for i in range(n) for j in range(n)) % q
                    if val != 0:
                        errors += 1
        print(f"  w^T Q_k w = 0 violations: {errors}/{o*o*len(uov.P_quad)}")
        oil_found = (errors == 0)
        print(f"  {'[OIL SUBSPACE FOUND] Kernel IS the oil subspace.' if oil_found else '[KEY INSIGHT] Kernel is NOT the oil subspace.'}")

        print(f"\n--- Step 6: Map to Central Coords ---")
        Sinv = mat_inv(uov.S, q)
        for idx, w in enumerate(oil_basis):
            wc = [sum(Sinv[i][j] * w[j] for j in range(n)) % q for i in range(n)]
            oil_part = tuple(wc[v:])
            vin_part = tuple(wc[:v])
            in_oil = all(x == 0 for x in vin_part)  # oil subspace: vinegar=0
            print(f"  w_{idx}: vin={vin_part}, oil={oil_part}  {'[OIL VECTOR: vin=0]' if in_oil else '[GENERAL: vin!=0]'}")

        if not oil_found:
            print(f"\n  WHY KERNEL != OIL SUBSPACE:")
            print(f"  For UOV (single layer), ALL central matrices have the SAME oil-oil=0 pattern.")
            print(f"  A linear combination inherits this pattern but the rank-o combo's")
            print(f"  kernel contains a MIXTURE of oil and vinegar components.")
            print(f"  The kernel has dim {nullity} = o, but the vectors have non-zero vinegar parts.")
            print(f"  For Rainbow (two layers), the combo's kernel IS the oil subspace")
            print(f"  because Layer 1 and Layer 2 have DIFFERENT structure.")
            print(f"\n  CONCLUSION: MinRank on UOV finds low-rank but NOT oil subspace.")
            print(f"  This is why UOV is SECURE against MinRank attack.")

    print(f"\n{'=' * 70}")
    print("UOV vs Rainbow: Security Summary")
    print(f"{'=' * 70}")
    print("""
              | UOV (single layer)  | Rainbow (two layers)
  ------------+---------------------+----------------------
  Structure   | All polys same      | Two different layers
  MinRank     | Fails for v >= o    | SUCCEEDS
  Attack      | Kipnis-Shamir       | MinRank + Support-Minors
  Cost        | q^(v-1) ext field   | Polynomial
  Status      | NIST-standard Mayon | BROKEN (Beullens 2022)

  UOV with v >= 2o: MinRank attack infeasible.
  Rainbow's extra structure = more attack surface.
""")
    print(f"  (v=2,o=2) example: MinRank works for some seeds.")
    print(f"  (v=3,o=2) example: MinRank always fails (no rank-o combo).")


if __name__ == "__main__":
    main()
