#include <cstdio>
#include <cmath>
#include <chrono>
#include <cblas.h>

// Своя реализация умножения матриц
void matrix_multiply_own(double A[][4], double B[][5], double C[][5], int N, int M, int K) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            C[i][j] = 0.0;
            for (int k = 0; k < M; k++) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
}

int main() {
    const int N = 3, M = 4, K = 5;
    
    double A[3][4] = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12}
    };
    
    double B[4][5] = {
        {1, 0, 0, 1, 2},
        {0, 1, 0, 2, 3},
        {0, 0, 1, 3, 4},
        {1, 2, 3, 4, 5}
    };
    
    double C_blas[3][5] = {0};
    double C_own[3][5] = {0};
    
    printf("=== Matrix Multiplication: C = A * B ===\n");
    printf("A (%dx%d):\n", N, M);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < M; j++) {
            printf("%.0f ", A[i][j]);
        }
        printf("\n");
    }
    
    printf("\nB (%dx%d):\n", M, K);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            printf("%.0f ", B[i][j]);
        }
        printf("\n");
    }
    
    // BLAS решение
    printf("\n=== BLAS (cblas_dgemm) ===\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, K, M, 1.0, &A[0][0], M, &B[0][0], K, 0.0, &C_blas[0][0], K);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    
    printf("Result C (%dx%d):\n", N, K);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            printf("%.0f ", C_blas[i][j]);
        }
        printf("\n");
    }
    printf("Time: %.2f microseconds\n", elapsed.count());
    
    // Своя реализация
    printf("\n=== Own Implementation ===\n");
    start = std::chrono::high_resolution_clock::now();
    matrix_multiply_own(A, B, C_own, N, M, K);
    end = std::chrono::high_resolution_clock::now();
    elapsed = end - start;
    
    printf("Result C (%dx%d):\n", N, K);
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            printf("%.0f ", C_own[i][j]);
        }
        printf("\n");
    }
    printf("Time: %.2f microseconds\n", elapsed.count());
    
    // Сравнение
    printf("\n=== Comparison ===\n");
    double max_error = 0.0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            double error = std::abs(C_blas[i][j] - C_own[i][j]);
            max_error = std::max(max_error, error);
        }
    }
    printf("Max error: %.2e\n", max_error);
    
    return 0;
}