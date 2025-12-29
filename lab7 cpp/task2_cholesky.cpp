#include <cstdio>
#include <cmath>
#include <chrono>
#include <lapacke.h>

// Своя реализация разложения Холецкого
bool cholesky_own(double A[][3], double L[][3], int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            L[i][j] = 0.0;
        }
    }
    
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = 0.0;
            
            if (i == j) {
                for (int k = 0; k < j; k++) {
                    sum += L[j][k] * L[j][k];
                }
                double val = A[j][j] - sum;
                if (val <= 0) return false; // Не положительно определённая
                L[j][j] = sqrt(val);
            } else {
                for (int k = 0; k < j; k++) {
                    sum += L[i][k] * L[j][k];
                }
                L[i][j] = (A[i][j] - sum) / L[j][j];
            }
        }
    }
    return true;
}

int main() {
    const int n = 3;
    
    // Положительно определённая матрица
    double A_lapack[3][3] = {{4, 2, 1}, {2, 5, 3}, {1, 3, 6}};
    double A_own[3][3] = {{4, 2, 1}, {2, 5, 3}, {1, 3, 6}};
    double L_own[3][3];
    
    // LAPACK решение
    printf("=== LAPACK (dpotrf) ===\n");
    printf("Original matrix A:\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.2f ", A_lapack[i][j]);
        }
        printf("\n");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    lapack_int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', n, *A_lapack, n);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    
    if (info == 0) {
        printf("\nLower triangular L (LAPACK):\n");
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (j <= i) {
                    printf("%.6f ", A_lapack[i][j]);
                } else {
                    printf("0.000000 ");
                }
            }
            printf("\n");
        }
        printf("Time: %.2f microseconds\n\n", elapsed.count());
    }
    
    // Своя реализация
    printf("=== Own Implementation ===\n");
    start = std::chrono::high_resolution_clock::now();
    bool success = cholesky_own(A_own, L_own, n);
    end = std::chrono::high_resolution_clock::now();
    elapsed = end - start;
    
    if (success) {
        printf("Lower triangular L (Own):\n");
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                printf("%.6f ", L_own[i][j]);
            }
            printf("\n");
        }
        printf("Time: %.2f microseconds\n\n", elapsed.count());
    }
    
    // Сравнение
    printf("=== Comparison ===\n");
    double max_error = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double error = std::abs(A_lapack[i][j] - L_own[i][j]);
            max_error = std::max(max_error, error);
        }
    }
    printf("Max error: %.2e\n", max_error);
    
    // Проверка: L * L^T = A
    printf("\nVerification L*L^T (Own):\n");
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += L_own[i][k] * L_own[j][k];
            }
            printf("%.2f ", sum);
        }
        printf("\n");
    }
    
    return 0;
}