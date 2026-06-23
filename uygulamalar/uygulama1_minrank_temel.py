"""
Uygulama 1: Temel MinRank Cozucu (Brute-Force)
Verilen matrislerin dogrusal birlesimi icinde en dusuk rankli matrisi
brute-force ile bulma.
"""

import sys
import io
import time
from itertools import product

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def gf_inv(a, p):
    if a % p == 0:
        raise ValueError("Sifirin tersi tanimsiz")
    return pow(a, p - 2, p)


def mat_linear_comb(coefficients, matrices, p):
    n = len(matrices[0])
    result = [[0] * n for _ in range(n)]
    for c, M in zip(coefficients, matrices):
        for i in range(n):
            for j in range(n):
                result[i][j] = (result[i][j] + c * M[i][j]) % p
    return result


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


def solve_minrank_bruteforce(matrices, p, target_rank=None):
    k = len(matrices)
    n = len(matrices[0])
    best_rank = n + 1
    best_coeffs = None
    all_results = []
    start_time = time.time()
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = mat_linear_comb(coeffs, matrices, p)
        r = mat_rank(combo, p)
        all_results.append((coeffs, r))
        if r < best_rank:
            best_rank = r
            best_coeffs = coeffs
            if target_rank is not None and best_rank <= target_rank:
                break
    elapsed = time.time() - start_time
    return best_rank, best_coeffs, all_results, elapsed


def print_matrix(matrix, indent=2):
    prefix = " " * indent
    for row in matrix:
        print(f"{prefix}[{', '.join(f'{x:2d}' for x in row)}]")


def main():
    print("=" * 60)
    print("  UYGULAMA 1: TEMEL MIRANK COZUCU")
    print("  Brute-Force Yontemi")
    print("=" * 60)

    p = 7
    n = 4
    k = 3

    print(f"\nParametreler:")
    print(f"  Alan: GF({p})")
    print(f"  Matris boyutu: {n}x{n}")
    print(f"  Matris sayisi: {k}")
    print(f"  Arama uzayi: {p}^{k} - 1 = {p**k - 1} kombinasyon")

    matrices = [
        [[1, 3, 2, 5], [4, 0, 6, 1], [2, 5, 3, 4], [6, 1, 2, 0]],
        [[3, 1, 5, 2], [0, 4, 1, 6], [5, 2, 4, 3], [1, 6, 0, 4]],
        [[2, 6, 4, 1], [5, 3, 0, 2], [1, 4, 6, 5], [3, 0, 5, 6]],
    ]

    print(f"\nGirdi matrisleri:")
    for i, M in enumerate(matrices):
        print(f"\n  M_{i}:")
        print_matrix(M)

    print("-" * 60)
    print("MinRank brute-force aramasi basliyor...\n")

    min_rank, best_coeffs, all_results, elapsed = solve_minrank_bruteforce(matrices, p)

    print(f"Sonuclar:")
    print(f"  Minimum rank: {min_rank}")
    print(f"  En iyi katsayilar: c = {best_coeffs}")
    print(f"  Hesaplama suresi: {elapsed:.6f} saniye")

    best_matrix = mat_linear_comb(best_coeffs, matrices, p)
    terms = " + ".join(
        f"{best_coeffs[i]}*M_{i}" for i in range(k) if best_coeffs[i] != 0
    )
    print(f"\nEn dusuk rankli dogrusal kombinasyon:")
    print(f"  {terms} =")
    print_matrix(best_matrix, indent=4)
    print(f"  -> Rank: {min_rank}")

    print("-" * 60)
    print("Rank Dagilimi:\n")

    rank_counts = {}
    for coeffs, r in all_results:
        rank_counts[r] = rank_counts.get(r, 0) + 1

    for r in sorted(rank_counts.keys()):
        count = rank_counts[r]
        bar = "#" * min(count, 50)
        print(f"  Rank {r}: {count:3d} kombinasyon  {bar}")

    print("-" * 60)
    print("Istatistikler:\n")
    print(f"  Toplam deneme: {len(all_results)}")

    for r in sorted(rank_counts.keys()):
        pct = rank_counts[r] / len(all_results) * 100
        print(f"  Rank {r}: {rank_counts[r]:3d} ({pct:.1f}%)")

    rank_zero = [c for c, r in all_results if r == 0 and not all(x == 0 for x in c)]
    if rank_zero:
        print(f"\n  Rank 0 kombinasyonlari bulundu: {len(rank_zero)} adet")
        for c in rank_zero[:3]:
            print(f"    c = {c}")

    print()


if __name__ == "__main__":
    main()
