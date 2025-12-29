#include <cstdio>
#include <cmath>
#include <chrono>
#include <lapacke.h>

// Своя реализация LU-разложения с частичным выбором ведущего элемента
void lu_decomposition_own(double A[][3], double L[][3], double U[][3], int P[], int n) {
    // Инициализация
    for (int i = 0; i < n; i++) {
        P[i] = i;
        for (int j = 0; j < n; j++) {
            L[i][j] = (i == j) ? 1.0 : 0.0;
            U[i][j] = A[i][j];
        }
    }
    
    // LU разложение с частичным выбором
    for (int k = 0; k < n - 1; k++) {
        // Поиск максимального элемента в столбце k
        int max_row = k;
        double max_val = std::abs(U[k][k]);
        for (int i = k + 1; i < n; i++) {
            if (std::abs(U[i][k]) > max_val) {
                max_val = std::abs(U[i][k]);
                max_row = i;
            }
        }
        
        // Перестановка строк
        if (max_row != k) {
            std::swap(P[k], P[max_row]);
            for (int j = 0; j < n; j++) {
                std::swap(U[k][j], U[max_row][j]);
            }
            for (int j = 0; j < k; j++) {
                std::swap(L[k][j], L[max_row][j]);
            }
        }
        
        // Исключение Гаусса
        for (int i = k + 1; i < n; i++) {
            L[i][k] = U[i][k] / U[k][k];
            for (int j = k; j < n; j++) {
                U[i][j] -= L[i][k] * U[k][j];
            }
        }
    }
}

int main() {
    const int n = 3;
    
    double A_lapack[3][3] = {{2, -1, 5}, {1, 1, -3}, {2, 4, 1}};
    double A_own[3][3] = {{2, -1, 5}, {1, 1, -3}, {2, 4, 1}};
    double L_own[3][3], U_own[3][3];
    int P_own[3];
    
    printf("=== LU Decomposition ===\n");
    printf("Original matrix A:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.2f ", A_lapack[i][j]);
        }
        printf("\n");
    }
    
    // LAPACK решение
    printf("\n=== LAPACK (dgetrf) ===\n");
    lapack_int ipiv[3];
    
    auto start = std::chrono::high_resolution_clock::now();
    lapack_int info = LAPACKE_dgetrf(LAPACK_ROW_MAJOR, n, n, *A_lapack, n, ipiv);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    
    if (info == 0) {
        printf("LU factorization (combined L and U):\n");
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                printf("%.6f ", A_lapack[i][j]);
            }
            printf("\n");
        }
        printf("\nPivot indices: ");
        for (int i = 0; i < n; i++) {
            printf("%d ", ipiv[i]);
        }
        printf("\nTime: %.2f microseconds\n", elapsed.count());
    }
    
    // Своя реализация
    printf("\n=== Own Implementation ===\n");
    start = std::chrono::high_resolution_clock::now();
    lu_decomposition_own(A_own, L_own, U_own, P_own, n);
    end = std::chrono::high_resolution_clock::now();
    elapsed = end - start;
    
    printf("Lower triangular L:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.6f ", L_own[i][j]);
        }
        printf("\n");
    }
    
    printf("\nUpper triangular U:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.6f ", U_own[i][j]);
        }
        printf("\n");
    }
    
    printf("\nPermutation: ");
    for (int i = 0; i < n; i++) {
        printf("%d ", P_own[i]);
    }
    printf("\nTime: %.2f microseconds\n", elapsed.count());
    
    // Проверка: L * U
    printf("\nVerification L*U (Own):\n");
    double LU[3][3] = {0};
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                LU[i][j] += L_own[i][k] * U_own[k][j];
            }
            printf("%.2f ", LU[i][j]);
        }
        printf("\n");
    }
    
    return 0;
}