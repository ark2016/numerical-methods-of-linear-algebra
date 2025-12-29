#include <cstdio>
#include <cmath>
#include <chrono>
#include <lapacke.h>

// Своя реализация: метод простой итерации
void solve_iterative_own(double A[][3], double b[], double x[], int n, double tau, int max_iter, double tol) {
    for (int i = 0; i < n; i++) x[i] = 0.0;
    
    for (int iter = 0; iter < max_iter; iter++) {
        double x_new[3];
        double max_diff = 0.0;
        
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += A[i][j] * x[j];
            }
            x_new[i] = x[i] - tau * (sum - b[i]);
            max_diff = std::max(max_diff, std::abs(x_new[i] - x[i]));
        }
        
        for (int i = 0; i < n; i++) x[i] = x_new[i];
        
        if (max_diff < tol) {
            printf("Converged in %d iterations\n", iter + 1);
            break;
        }
    }
}

int main() {
    const int n = 3;
    
    // Система: 4x - y = 3, -x + 4y - z = 5, -y + 4z = 1
    double A_lapack[3][3] = {{4, -1, 0}, {-1, 4, -1}, {0, -1, 4}};
    double b_lapack[3] = {3, 5, 1};
    
    double A_own[3][3] = {{4, -1, 0}, {-1, 4, -1}, {0, -1, 4}};
    double b_own[3] = {3, 5, 1};
    
    // LAPACK решение
    printf("=== LAPACK (dgesv) ===\n");
    auto start = std::chrono::high_resolution_clock::now();
    
    lapack_int ipiv[3];
    lapack_int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, *A_lapack, n, ipiv, b_lapack, 1);
    
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::micro> elapsed = end - start;
    
    if (info == 0) {
        printf("Solution:\n");
        for (int i = 0; i < n; i++) {
            printf("x[%d] = %.6f\n", i, b_lapack[i]);
        }
        printf("Time: %.2f microseconds\n\n", elapsed.count());
    }
    
    // Своя реализация
    printf("=== Own Implementation (Simple Iteration) ===\n");
    double x_own[3];
    double tau = 0.2; // Параметр итерации
    
    start = std::chrono::high_resolution_clock::now();
    solve_iterative_own(A_own, b_own, x_own, n, tau, 10000, 1e-6);
    end = std::chrono::high_resolution_clock::now();
    elapsed = end - start;
    
    printf("Solution:\n");
    for (int i = 0; i < n; i++) {
        printf("x[%d] = %.6f\n", i, x_own[i]);
    }
    printf("Time: %.2f microseconds\n\n", elapsed.count());
    
    // Сравнение
    printf("=== Comparison ===\n");
    double max_error = 0.0;
    for (int i = 0; i < n; i++) {
        double error = std::abs(b_lapack[i] - x_own[i]);
        max_error = std::max(max_error, error);
        printf("Difference x[%d]: %.2e\n", i, error);
    }
    printf("Max error: %.2e\n", max_error);
    
    return 0;
}