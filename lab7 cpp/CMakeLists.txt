cmake_minimum_required(VERSION 3.16)
project(Lab7_LAPACK_BLAS)

set(CMAKE_CXX_STANDARD 17)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)

# Задача 1: Однопараметрический метод
add_executable(task1_iterative task1_iterative.cpp)
target_link_libraries(task1_iterative ${LAPACK_LIBRARIES} -llapacke)

# Задача 2: Разложение Холецкого
add_executable(task2_cholesky task2_cholesky.cpp)
target_link_libraries(task2_cholesky ${LAPACK_LIBRARIES} -llapacke)

# Задача 3: SVD-разложение
add_executable(task3_svd task3_svd.cpp)
target_link_libraries(task3_svd ${LAPACK_LIBRARIES} -llapacke)

# Задача 4: LU-разложение
add_executable(task4_lu task4_lu.cpp)
target_link_libraries(task4_lu ${LAPACK_LIBRARIES} -llapacke)

# Задача 5: Умножение матриц
add_executable(task5_gemm task5_gemm.cpp)
target_link_libraries(task5_gemm ${BLAS_LIBRARIES})