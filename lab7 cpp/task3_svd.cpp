#include <cstdio>
#include <chrono>
#include <lapacke.h>

int main() {
    const int m = 4, n = 3;
    
    // Матрица 4x3
    double A[4][3] = {
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9},
        {10, 11, 12}
    };
    
    printf("=== SVD Decomposition (LAPACK dgesdd) ===\n");
    printf("Original matrix A (%dx%d):\n", m, n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.2f ", A[i][j]);
        }
        printf("\n");
    }
    
    // Подготовка массивов для SVD
    double U[m * m];      // m x m
    double S[n];          // min(m,n)
    double VT[n * n];     // n x n
    
    auto start = std::chrono::high_resolution_clock::now();
    lapack_int info = LAPACKE_dgesdd(LAPACK_ROW_MAJOR, 'A', m, n, 
                                      *A, n, S, U, m, VT, n);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    
    if (info == 0) {
        printf("\nSingular values S:\n");
        for (int i = 0; i < n; i++) {
            printf("S[%d] = %.6f\n", i, S[i]);
        }
        
        printf("\nLeft singular vectors U (%dx%d):\n", m, m);
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < m; j++) {
                printf("%.6f ", U[i * m + j]);
            }
            printf("\n");
        }
        
        printf("\nRight singular vectors V^T (%dx%d):\n", n, n);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                printf("%.6f ", VT[i * n + j]);
            }
            printf("\n");
        }
        
        printf("\nTime: %.2f microseconds\n", elapsed.count());
        
        // Проверка: вычислим ранг матрицы
        printf("\nMatrix rank (using tolerance 1e-10): ");
        int rank = 0;
        for (int i = 0; i < n; i++) {
            if (S[i] > 1e-10) rank++;
        }
        printf("%d\n", rank);
        
    } else {
        printf("Error: SVD failed with info = %d\n", info);
    }
    
    return 0;
}