"""
Uygulama 3: Toy HFE semasi uzerinde MinRank saldirisi
Kipnis-Shamir saldirisinin kucuk bir ornegi.
"""

import sys
import io
import time
import random
from itertools import product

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


def mat_mul(A, B, p):
    n = len(A)
    m = len(B[0])
    k = len(B)
    result = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            for l in range(k):
                result[i][j] = (result[i][j] + A[i][l] * B[l][j]) % p
    return result


def mat_add(A, B, p):
    n = len(A)
    m = len(A[0])
    return [[(A[i][j] + B[i][j]) % p for j in range(m)] for i in range(n)]


def mat_scalar_mul(c, A, p):
    n = len(A)
    m = len(A[0])
    return [[(c * A[i][j]) % p for j in range(m)] for i in range(n)]


def mat_transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]


def mat_inv(A, p):
    n = len(A)
    aug = [A[i][:] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot_row = None
        for row in range(col, n):
            if aug[row][col] % p != 0:
                pivot_row = row
                break
        if pivot_row is None:
            return None
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv = gf_inv(aug[col][col], p)
        for j in range(2 * n):
            aug[col][j] = (aug[col][j] * inv) % p
        for row in range(n):
            if row != col and aug[row][col] % p != 0:
                factor = aug[row][col]
                for j in range(2 * n):
                    aug[row][j] = (aug[row][j] - factor * aug[col][j]) % p
    return [aug[i][n:] for i in range(n)]


def mat_linear_comb(coefficients, matrices, p):
    n = len(matrices[0])
    result = [[0] * n for _ in range(n)]
    for c, M in zip(coefficients, matrices):
        for i in range(n):
            for j in range(n):
                result[i][j] = (result[i][j] + c * M[i][j]) % p
    return result


def generate_random_matrix(n, p):
    return [[random.randint(0, p - 1) for _ in range(n)] for _ in range(n)]


def generate_invertible_matrix(n, p, max_attempts=100):
    for _ in range(max_attempts):
        A = generate_random_matrix(n, p)
        if mat_rank(A, p) == n:
            return A
    raise ValueError("Invertible matrix not found")


def generate_low_rank_secret(n, k, target_rank, p, max_attempts=1000):
    for _ in range(max_attempts):
        matrices = [generate_random_matrix(n, p) for _ in range(k)]
        coeffs = [random.randint(1, p - 1) for _ in range(k)]
        combo = mat_linear_comb(coeffs, matrices, p)
        if mat_rank(combo, p) == target_rank:
            return matrices, coeffs
    raise ValueError("Secret not found")


def print_matrix(matrix, indent=2):
    prefix = " " * indent
    for row in matrix:
        print(f"{prefix}[{', '.join(f'{x:2d}' for x in row)}]")


def main():
    print("=" * 60)
    print("  UYGULAMA 3: TOY HFE UZERINDE MIRANK SALDIRISI")
    print("  Kipnis-Shamir saldirisi ornegi")
    print("=" * 60)

    random.seed(42)

    p = 5
    n = 3
    k = 3
    target_rank = 1

    print(f"\nParametreler:")
    print(f"  Alan: GF({p})")
    print(f"  Matris boyutu: {n}x{n}")
    print(f"  Public key matris sayisi: {k}")
    print(f"  Gizli secret ranki: {target_rank}")
    print(f"  Arama uzayi: {p}^{k} - 1 = {p**k - 1}")

    print(f"\n-- ADIM 1: Secret uretimi --")
    secret_matrices, secret_coeffs = generate_low_rank_secret(n, k, target_rank, p)
    secret_combo = mat_linear_comb(secret_coeffs, secret_matrices, p)
    print(f"  Gizli katsayilar: {secret_coeffs}")
    print(f"  Secret kombinasyonu:")
    print_matrix(secret_combo, indent=4)
    print(f"  Secret ranki: {mat_rank(secret_combo, p)}")

    print(f"\n-- ADIM 2: Anahtar uretimi (S, T rastgele tersinebilir) --")
    S = generate_invertible_matrix(n, p)
    T = generate_invertible_matrix(n, p)
    S_inv = mat_inv(S, p)

    print(f"  S matrisi (gizli):")
    print_matrix(S, indent=4)
    print(f"  T matrisi (gizli):")
    print_matrix(T, indent=4)

    print(f"\n-- ADIM 3: Public key uretimi --")
    print(f"  Public key: M_i = T * Secret_i * S^(-1)")
    public_matrices = []
    for i, M in enumerate(secret_matrices):
        pub = mat_mul(T, mat_mul(M, S_inv, p), p)
        public_matrices.append(pub)
        print(f"\n  Public M_{i}:")
        print_matrix(pub, indent=4)

    print(f"\n-- ADIM 4: MinRank saldirisi (Kipnis-Shamir) --")
    print(f"  Amac: Public matrisler arasinda dusuk rankli kombinasyon bulma")

    start = time.time()
    best_rank = n + 1
    best_coeffs = None
    all_combos_tried = 0

    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        all_combos_tried += 1
        combo = mat_linear_comb(coeffs, public_matrices, p)
        r = mat_rank(combo, p)
        if r < best_rank:
            best_rank = r
            best_coeffs = coeffs
            if best_rank <= target_rank:
                break

    elapsed = time.time() - start

    print(f"  Taranan kombinasyon: {all_combos_tried}")
    print(f"  Bulunan katsayilar: {best_coeffs}")
    print(f"  Bulunan rank: {best_rank}")
    print(f"  Sure: {elapsed:.6f} saniye")

    print(f"\n-- ADIM 5: Dogrulama --")
    recovered_combo = mat_linear_comb(best_coeffs, public_matrices, p)
    print(f"  Kurtarilan kombinasyon:")
    print_matrix(recovered_combo, indent=4)
    print(f"  Kurtarilan rank: {mat_rank(recovered_combo, p)}")

    # Dogrulama: T^{-1} * recovered * S = orijinal secret olmali
    T_inv = mat_inv(T, p)
    check = mat_mul(T_inv, mat_mul(recovered_combo, S, p), p)

    print(f"\n  T^(-1) * kurtarilan * S = secret?")
    print_matrix(check, indent=4)

    # Orijinal secret ile karsilastir
    if check == secret_combo:
        print(f"\n  ** SALDIRI BASARILI **")
        print(f"  Orijinal secret birebir eslesen sekilde kurtarildi!")
    else:
        print(f"\n  Turler eslesiyor mu kontrol:")
        print(f"    Orijinal secret ranki: {mat_rank(secret_combo, p)}")
        print(f"    Kurtarilan check ranki: {mat_rank(check, p)}")
        # Eger ranklar eslesiyorsa, turevsel eslik var
        if mat_rank(check, p) == mat_rank(secret_combo, p):
            print(f"  Ranklar eslesiyor - turevsel eslik mevcut")
            print(f"  (Bu Kipnis-Shamir saldirisinin beklenen sonucudur)")
        else:
            print(f"  Ranklar eslesmiyor - saldiri basarisiz")

    print(f"\n-- ADIM 6: Katsayi karsilastirmasi --")
    print(f"  Orijinal secret katsayilari: {secret_coeffs}")
    print(f"  Kurtarilan katsayilar:       {best_coeffs}")

    # Public key uzerinde dogrudan rank kontrolu
    print(f"\n-- ADIM 7: Public key analizi --")
    for i in range(k):
        for j in range(i + 1, k):
            combo = mat_add(public_matrices[i], public_matrices[j], p)
            r = mat_rank(combo, p)
            print(f"  M_{i} + M_{j} ranki: {r}")

    # Tum rank kombinasyonlari
    print(f"\n  Tum rank dagilimi:")
    rank_dist = {}
    for coeffs in product(range(p), repeat=k):
        if all(c == 0 for c in coeffs):
            continue
        combo = mat_linear_comb(coeffs, public_matrices, p)
        r = mat_rank(combo, p)
        rank_dist[r] = rank_dist.get(r, 0) + 1
    for r in sorted(rank_dist.keys()):
        print(f"    Rank {r}: {rank_dist[r]} kombinasyon")

    print()


if __name__ == "__main__":
    main()
