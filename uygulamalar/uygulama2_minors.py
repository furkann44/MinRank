"""
Uygulama 2: Minors Modeling ile MinRank Cozucu
(r+1) x (r+1) minorlarin sifir olma kosulunu kullanarak MinRank cozumu.
"""

import sys
import io
import time
from itertools import combinations, product

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def gf_inv(a, p):
    if a % p == 0:
        raise ValueError("Sifirin tersi tanimsiz")
    return pow(a, p - 2, p)


def mat_rank(matrix, p):
    mat = [row[:] for row in matrix]
    n_rows = len(mat)
    n_cols = len(mat[0])
    rank = 0
    for col in range(n_cols):
        pivot_row = None
        for row in range(rank, n_rows):
            if mat[row][col] % p != 0:
                pivot_row = row
                break
        if pivot_row is None:
            continue
        mat[rank], mat[pivot_row] = mat[pivot_row], mat[rank]
        inv = gf_inv(mat[rank][col], p)
        for j in range(n_cols):
            mat[rank][j] = (mat[rank][j] * inv) % p
        for row in range(n_rows):
            if row != rank and mat[row][col] % p != 0:
                factor = mat[row][col]
                for j in range(n_cols):
                    mat[row][j] = (mat[row][j] - factor * mat[rank][j]) % p
        rank += 1
    return rank


def mat_linear_comb(coefficients, matrices, p):
    n = len(matrices[0])
    result = [[0] * n for _ in range(n)]
    for c, M in zip(coefficients, matrices):
        for i in range(n):
            for j in range(n):
                result[i][j] = (result[i][j] + c * M[i][j]) % p
    return result


def submatrix(matrix, row_indices, col_indices):
    """Matrisin alt matrisini sec."""
    return [[matrix[r][c] for c in col_indices] for r in row_indices]


def determinant_mod(matrix, p):
    """
    Matrisin determinantini GF(p) uzerinde hesapla.
    Laplace genisletme ile (kucuk matrisler icin).
    """
    n = len(matrix)
    if n == 1:
        return matrix[0][0] % p
    if n == 2:
        return (matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]) % p

    det = 0
    for j in range(n):
        minor = [row[:j] + row[j+1:] for row in matrix[1:]]
        sign = 1 if j % 2 == 0 else -1
        det = (det + sign * matrix[0][j] * determinant_mod(minor, p)) % p
    return det % p


def compute_minors(matrix, minor_size, p):
    """
    Matrisin tum (minor_size x minor_size) minorlarini hesapla.
    Her minor bir determinanttir.
    """
    n = len(matrix)
    m = len(matrix[0])
    minors = []

    row_combos = list(combinations(range(n), minor_size))
    col_combos = list(combinations(range(m), minor_size))

    for row_idx in row_combos:
        for col_idx in col_combos:
            sub = submatrix(matrix, list(row_idx), list(col_idx))
            det = determinant_mod(sub, p)
            minors.append({
                'rows': row_idx,
                'cols': col_idx,
                'det': det
            })

    return minors


def solve_minrank_minors(matrices, p, target_rank):
    """
    Minors modeling ile MinRank cozumu.

    Kosul: rank(M(c)) < target_rank + 1
    Esldege: tum (target_rank+1) x (target_rank+1) minorlar sifir olmali.

    Parametreler:
        matrices: M_0, M_1, ..., M_k matrisleri
        p: GF(p) icin asal sayi
        target_rank: hedef rank ust siniri

    Dondurur:
        (solutions, timing_info)
    """
    k = len(matrices)
    n = len(matrices[0])
    minor_size = target_rank + 1
    solutions = []
    total_combos = 0
    zero_minor_count = 0

    start = time.time()

    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue

        total_combos += 1
        combo = mat_linear_comb(coeffs, matrices, p)

        minors = compute_minors(combo, minor_size, p)
        all_zeros = all(m['det'] == 0 for m in minors)

        if all_zeros:
            zero_minor_count += 1
            r = mat_rank(combo, p)
            if r <= target_rank:
                solutions.append((coeffs, r))

    elapsed = time.time() - start

    timing_info = {
        'total_combos': total_combos,
        'zero_minor_combos': zero_minor_count,
        'solutions_found': len(solutions),
        'elapsed': elapsed,
        'minor_size': minor_size,
        'total_minors_per_combo': len(compute_minors(
            matrices[0], minor_size, p
        )) if len(matrices) > 0 else 0
    }

    return solutions, timing_info


def print_matrix(matrix, indent=2):
    prefix = " " * indent
    for row in matrix:
        print(f"{prefix}[{', '.join(f'{x:2d}' for x in row)}]")


def main():
    print("=" * 60)
    print("  UYGULAMA 2: MİNORS MODELING ILE MIRANK COZUCU")
    print("=" * 60)

    p = 5
    n = 3
    k = 4
    target_rank = 1

    print(f"\nParametreler:")
    print(f"  Alan: GF({p})")
    print(f"  Matris boyutu: {n}x{n}")
    print(f"  Matris sayisi: {k}")
    print(f"  Hedef rank: < {target_rank + 1}")
    print(f"  Minor boyutu: {target_rank + 1}x{target_rank + 1}")
    print(f"  Arama uzayi: {p}^{k} - 1 = {p**k - 1} kombinasyon")

    matrices = [
        [[1, 2, 3], [4, 0, 1], [2, 3, 1]],
        [[0, 1, 2], [3, 4, 0], [1, 2, 3]],
        [[2, 0, 1], [1, 3, 4], [3, 1, 0]],
        [[1, 1, 1], [2, 2, 2], [3, 3, 3]],
    ]

    print(f"\nGirdi matrisleri:")
    for i, M in enumerate(matrices):
        print(f"\n  M_{i}:")
        print_matrix(M)

    # Minors ile cozum
    print("\n" + "-" * 60)
    print("Minors modeling aramasi basliyor...\n")

    solutions, info = solve_minrank_minors(matrices, p, target_rank)

    print(f"Sonuclar:")
    print(f"  Toplam deneme: {info['total_combos']}")
    print(f"  Tum minorlari sifir olan: {info['zero_minor_combos']}")
    print(f"  Gecerli cozumler: {info['solutions_found']}")
    print(f"  Minor boyutu: {info['minor_size']}x{info['minor_size']}")
    print(f"  Her kombinasyonda minor sayisi: {info['total_minors_per_combo']}")
    print(f"  Hesaplama suresi: {info['elapsed']:.6f} saniye")

    if solutions:
        print(f"\nBulunan cozumler:")
        for coeffs, r in solutions[:5]:
            terms = " + ".join(
                f"{coeffs[i]}*M_{i}" for i in range(k) if coeffs[i] != 0
            )
            print(f"  {terms}  -> Rank: {r}")

    # Dogrulama: brute-force ile karsilastir
    print("\n" + "-" * 60)
    print("Dogrulama: Brute-force ile karsilastirma\n")

    bf_solutions = []
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = mat_linear_comb(coeffs, matrices, p)
        r = mat_rank(combo, p)
        if r <= target_rank:
            bf_solutions.append((coeffs, r))

    print(f"  Brute-force cozum sayisi: {len(bf_solutions)}")
    print(f"  Minors cozum sayisi: {len(solutions)}")

    minors_set = set(c for c, r in solutions)
    bf_set = set(c for c, r in bf_solutions)
    match = minors_set == bf_set

    print(f"  Eslesme: {'EVET' if match else 'HAYIR'}")

    if not match:
        only_minors = minors_set - bf_set
        only_bf = bf_set - minors_set
        if only_minors:
            print(f"  Sadece Minors'ta: {len(only_minors)}")
        if only_bf:
            print(f"  Sadece BF'ta: {len(only_bf)}")

    # Rank 1 ornek gosterimi
    print("\n" + "-" * 60)
    print("Rank 1 ornek detayi:\n")

    if solutions:
        coeffs, r = solutions[0]
        combo = mat_linear_comb(coeffs, matrices, p)
        terms = " + ".join(
            f"{coeffs[i]}*M_{i}" for i in range(k) if coeffs[i] != 0
        )
        print(f"  {terms} =")
        print_matrix(combo, indent=4)
        print(f"  Rank: {r}")

        minors = compute_minors(combo, target_rank + 1, p)
        print(f"\n  {target_rank+1}x{target_rank+1} Minor sonuclari:")
        for m in minors:
            rows_str = str(list(m['rows']))
            cols_str = str(list(m['cols']))
            print(f"    Minor[{rows_str},{cols_str}] = {m['det']}")

    print()


if __name__ == "__main__":
    main()
