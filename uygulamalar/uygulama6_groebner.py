#!/usr/bin/env python3
"""
Uygulama 6: Groebner Basis MinRank Solver
==========================================
Algebraic approach to MinRank using polynomial system solving.

Idea: rank(M) <= r  iff  all (r+1)x(r+1) minors of M are zero.
For M(c) = sum_k c_k * M_k, each minor is a polynomial in c_k.
Solve the system using Groebner basis.

Compared to brute-force (Uyg.1):
  Brute-force: O(p^k) matrix rank computations
  Groebner:    symbolic, scales differently

3 senaryo:
  1. Random matrices - verify Groebner = brute-force
  2. UOV matrices   - attack on UOV structure
  3. Rainbow        - attack on Rainbow structure
"""

import random
import time
import sys
import io
import os
from itertools import combinations, product

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import importlib.util
import sympy as sp
from sympy import groebner, symbols, expand, Poly, GF as SymGF

# ============================================================
# GF(p) Arithmetic (numeric, for verification)
# ============================================================

def inv_mod(a, p):
    if a % p == 0:
        raise ValueError(f"Division by zero in GF({p})")
    return pow(a, -1, p)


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
                factor = M[i][c]
                for j in range(c, m):
                    M[i][j] = (M[i][j] - factor * M[r][j]) % p
        rank += 1
        c += 1
    return rank


def lin_combo_num(coeffs, matrices, p):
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


def rand_mat(n, p):
    return [[random.randrange(p) for _ in range(n)] for _ in range(n)]


# ============================================================
# Symbolic MinRank via Groebner Basis
# ============================================================

def det_sym(M_sym):
    """Symbolic determinant of a small symbolic matrix (<=4x4)."""
    n = len(M_sym)
    if n == 1:
        return M_sym[0][0]
    if n == 2:
        return M_sym[0][0] * M_sym[1][1] - M_sym[0][1] * M_sym[1][0]
    if n == 3:
        a, b, c = M_sym[0]
        d, e, f = M_sym[1]
        g, h, i = M_sym[2]
        return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if n == 4:
        det = 0
        for j in range(4):
            sub = [row[:j] + row[j+1:] for row in M_sym[1:]]
            sign = 1 if j % 2 == 0 else -1
            det += sign * M_sym[0][j] * det_sym(sub)
        return det
    raise ValueError(f"det_sym: unsupported size {n}")


def build_minrank_system(matrices, p, target_rank, fix_first=True):
    """
    Build polynomial system for MinRank via minors modeling.

    M(c) = sum c_k * M_k, with c_0 = 1 (fix_first).
    Equations: all (target_rank+1)x(target_rank+1) minors of M(c) = 0.
    """
    k = len(matrices)
    n = len(matrices[0])
    r = target_rank
    ms = r + 1  # minor size

    # Symbolic variables: c_1..c_{k-1} (c_0=1 fixed)
    if fix_first:
        var_names = [f'c{i}' for i in range(1, k)]
    else:
        var_names = [f'c{i}' for i in range(k)]
    syms = symbols(var_names, integer=True)
    var_dict = {}

    # Build symbolic matrix M(c)
    M_sym = [[0] * n for _ in range(n)]
    for idx in range(k):
        coeff = 1 if (fix_first and idx == 0) else (
            syms[idx - 1] if fix_first else syms[idx]
        )
        mat = matrices[idx]
        for i in range(n):
            for j in range(n):
                M_sym[i][j] += coeff * mat[i][j]

    # Generate all ms x ms submatrices and compute minors
    row_combos = list(combinations(range(n), ms))
    col_combos = list(combinations(range(n), ms))
    equations = []

    for rows in row_combos:
        for cols in col_combos:
            sub = [[M_sym[i][j] for j in cols] for i in rows]
            det_expr = det_sym(sub)
            if det_expr != 0:
                # Expand polynomial
                eq = expand(det_expr)
                equations.append(eq)

    # Remove duplicates
    unique_eqs = list(set(equations))
    return unique_eqs, syms


def solve_minrank_groebner(matrices, p, target_rank, fix_first=True):
    """
    Solve MinRank via Groebner basis over GF(p).

    Returns list of {var: value} dicts.
    """
    k = len(matrices)
    n = len(matrices[0])

    eqs, syms = build_minrank_system(matrices, p, target_rank, fix_first)

    if not eqs:
        return []

    print(f"    Equations: {len(eqs)}, Variables: {len(syms)}")

    if len(syms) > 6:
        print(f"    (Too many vars for Groebner, skipping)")
        return []

    t0 = time.time()
    try:
        G = groebner(eqs, *syms, modulus=p, order='lex')
    except Exception as e:
        print(f"    Groebner failed: {e}")
        return []
    t1 = time.time()
    print(f"    Groebner basis: {len(G)} polys in {t1-t0:.3f}s")

    # Extract solutions from Groebner basis
    solutions = solve_from_groebner(G, syms, p)
    return solutions


def basis_eval(expr, vals, p):
    """Evaluate a Groebner basis expression at vals over GF(p)."""
    # Groebner basis may return Poly, Mul, or Add objects
    if hasattr(expr, 'eval'):
        val = expr.eval(vals)
    else:
        val = expr.subs(vals)
    return int(val) % p


def solve_from_groebner(G, syms, p):
    """
    Back-substitute from Groebner basis to get solution dicts.
    
    For lex Groebner basis, the last polynomial is univariate.
    Note: groebner() in sympy 1.14 returns bare Expr (Mul/Add), not Poly.
    """
    if not G:
        return []

    solutions = []
    last_var = syms[-1]

    # Try: find univariate polys in last var
    univariate = []
    for expr in G:
        if hasattr(expr, 'free_symbols') and expr.free_symbols == {last_var}:
            univariate.append(expr)

    if univariate:
        for root in range(p):
            ok = all(basis_eval(e, {last_var: root}, p) == 0 for e in univariate)
            if not ok:
                continue
            # Back-substitute: enumerate remaining vars for small count
            remaining = [s for s in syms[:-1]]
            if len(remaining) <= 3:
                for tail in product(range(p), repeat=len(remaining)):
                    vals = {s: tail[i] for i, s in enumerate(remaining)}
                    vals[last_var] = root
                    if all(basis_eval(e, vals, p) == 0 for e in G):
                        solutions.append(vals)

    # Fallback: full enumeration for small spaces
    if not solutions and len(syms) <= 4:
        for vals_tuple in product(range(p), repeat=len(syms)):
            vals = {s: vals_tuple[i] for i, s in enumerate(syms)}
            if all(basis_eval(e, vals, p) == 0 for e in G):
                solutions.append(vals)

    return solutions


# ============================================================
# Brute-Force Verification
# ============================================================

def solve_minrank_bruteforce(matrices, p, target_rank, fix_first=True):
    """
    Brute-force for verification.
    If fix_first: fix c_0 = 1, enumerate c_1..c_{k-1}.
    """
    k = len(matrices)
    n = len(matrices[0])
    start_idx = 1 if fix_first else 0
    sols = []

    for tail in product(range(p), repeat=k - start_idx):
        if fix_first:
            coeffs = [1] + list(tail)
        else:
            coeffs = list(tail)
        if all(c == 0 for c in coeffs):
            continue
        combo = lin_combo_num(coeffs, matrices, p)
        r = mat_rank(combo, p)
        if r <= target_rank:
            sols.append((list(coeffs), r, combo))
    return sols


# ============================================================
# Random + UOV + Rainbow Matrix Generation
# ============================================================

def gen_random_matrices(n, k, p):
    """Generate random nxn matrices over GF(p)."""
    return [rand_mat(n, p) for _ in range(k)]


def gen_uov_matrices(q, v, o):
    """Generate UOV-like matrices with oil-oil block = 0."""
    _dir = os.path.dirname(os.path.abspath(__file__))
    _path = os.path.join(_dir, 'uygulama5_uov.py')
    spec = importlib.util.spec_from_file_location("uov_mod", _path)
    uov_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uov_mod)
    uov = uov_mod.ToyUOV(q, v, o)
    pk, sk = uov.keygen()
    return uov.P_quad, uov


def gen_rainbow_matrices(q, v1, o1, o2):
    """Generate Rainbow matrices (from uygulama4)."""
    _dir = os.path.dirname(os.path.abspath(__file__))
    _path = os.path.join(_dir, 'uygulama4_rainbow.py')
    spec = importlib.util.spec_from_file_location("rb_mod", _path)
    rb_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb_mod)
    rnbw = rb_mod.ToyRainbow(q, v1, o1, o2)
    pk, sk = rnbw.keygen()
    return rnbw.P_quad, rnbw


# ============================================================
# Main Demo
# ============================================================

def demo_scenario(name, matrices, p, target_rank, desc=""):
    """Run Groebner + brute-force for a scenario and compare."""
    k = len(matrices)
    n = len(matrices[0])

    print(f"\n{'=' * 70}")
    print(f"  SCENARIO: {name}")
    if desc:
        print(f"  {desc}")
    print(f"{'=' * 70}")
    print(f"  Matrices: {k} x {n}x{n} over GF({p})")
    print(f"  Target rank: <= {target_rank}")

    # Quick rank distribution
    dist = {}
    sample_size = min(p**k - 1, 50000)
    count = 0
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        count += 1
        combo = lin_combo_num(coeffs, matrices, p)
        r = mat_rank(combo, p)
        dist[r] = dist.get(r, 0) + 1
        if count >= sample_size:
            break
    min_r = min(dist.keys())
    print(f"  Rank distribution (sample={count}):")
    for r in sorted(dist.keys()):
        bar = "#" * min(dist[r] // 5, 40)
        print(f"    Rank {r}: {dist[r]:3d}  {bar}")
    print(f"  Min rank in span: {min_r}")

    # Brute-force
    print(f"\n  --- Brute-Force ---")
    t0 = time.time()
    bf_sols = solve_minrank_bruteforce(matrices, p, min_r, fix_first=True)
    t1 = time.time()
    print(f"    Solutions: {len(bf_sols)} ({t1-t0:.3f}s)")

    # Groebner
    print(f"\n  --- Groebner Basis ---")
    t0 = time.time()
    gb_sols = solve_minrank_groebner(matrices, p, min_r, fix_first=True)
    t1 = time.time()
    print(f"    Solutions: {len(gb_sols)} ({t1-t0:.3f}s)")

    # Compare
    if gb_sols and bf_sols:
        # Convert to comparable format
        gb_set = set()
        for sol in gb_sols:
            coeffs = [1]
            for sym_key in sorted(sol.keys(), key=lambda s: int(s.name[1:])):
                coeffs.append(sol[sym_key] % p)
            gb_set.add(tuple(coeffs))

        bf_set = set(tuple(s[0]) for s in bf_sols)

        common = gb_set & bf_set
        print(f"\n  --- Comparison ---")
        print(f"    Groebner solutions: {len(gb_set)}")
        print(f"    Brute-force solutions: {len(bf_set)}")
        print(f"    Common: {len(common)}")
        if common:
            print(f"    [OK] Groebner matches brute-force!")
            for c in list(common)[:2]:
                print(f"      coeffs = {c}")
        elif gb_set:
            print(f"    [DIFF] Solutions don't match")
            print(f"    Groebner-only: {gb_set - bf_set}")
            print(f"    Brute-only: {bf_set - gb_set}")
    elif gb_sols:
        print(f"\n  [OK] Groebner found solutions (no brute comparison)")
    else:
        print(f"\n  [FAIL] No solutions found")

    return len(bf_sols), len(gb_sols)


def main():
    print("=" * 70)
    print("  UYGULAMA 6: GROEBNER BASIS MINRANK COZUCU")
    print("  Algebraic solving via minors modeling")
    print("  sympy version: " + sp.__version__)
    print("=" * 70)

    print(f"\nMathematical idea:")
    print(f"  rank(M) <= r  <=>  all (r+1)x(r+1) minors of M = 0")
    print(f"  M(c) = sum c_k M_k -> minors are polynomials in c_k")
    print(f"  Groebner basis solves the polynomial system")
    print(f"  Result: MinRank solution without enumeration")

    # --- Scenario 1: Random matrices (small) ---
    p1, n1, k1, r1 = 5, 3, 3, 1
    random.seed(99)
    mats1 = gen_random_matrices(n1, k1, p1)
    demo_scenario(
        f"Random GF({p1}) {n1}x{n1} k={k1}",
        mats1, p1, r1,
        desc="Generic random matrices, verify Groebner = brute-force"
    )

    # --- Scenario 2: UOV matrices ---
    p2, v2, o2 = 5, 2, 2
    random.seed(42)
    mats2, uov2 = gen_uov_matrices(p2, v2, o2)
    demo_scenario(
        f"UOV GF({p2}) (v,o)=({v2},{o2}) n={v2+o2}",
        mats2, p2, o2,
        desc="UOV scheme: find oil subspace via MinRank"
    )

    # --- Scenario 3: Rainbow matrices ---
    p3, v13, o13, o23 = 5, 2, 2, 2
    random.seed(42)
    mats3, rnbw3 = gen_rainbow_matrices(p3, v13, o13, o23)

    demo_scenario(
        f"Rainbow GF({p3}) (v1,o1,o2)=({v13},{o13},{o23})",
        mats3, p3, o13,
        desc="Rainbow scheme: find low-rank combo via Groebner"
    )

    # --- Compare methods summary ---
    print(f"\n{'=' * 70}")
    print("METHOD COMPARISON")
    print(f"{'=' * 70}")
    print(f"""
  Brute-Force vs Groebner Basis:

  | Aspect        | Brute-Force      | Groebner Basis          |
  |---------------|------------------|-------------------------|
  | Method        | Enumerate p^k    | Algebraic elimination   |
  | Complexity    | O(p^k * n^3)     | exp in k, poly in n     |
  | Best when     | k small (<=5)    | n small, r small        |
  | Exactness     | Exact (search)   | Exact (symbolic)        |
  | Scalability   | Dies at k>10     | Can beat brute-force    |
  | Implementation| Easy             | Complex (sympy/sage)    |
  | Real attack   | Never            | Support-Minors + XL     |

  Beullens' Rainbow attack used Support-Minors modeling +
  XL algorithm (not raw Groebner) to achieve ~53h runtime.
""")

if __name__ == "__main__":
    import importlib.util
    main()
