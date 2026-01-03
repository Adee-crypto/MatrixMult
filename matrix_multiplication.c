#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <cblas.h>
#include <omp.h>

#define SIZE_2000 2000
#define SIZE_4000 4000
#define BLOCK_SIZE 128

// Allocate 2D matrix
double** allocate_matrix(int size) {
    double** matrix = (double**)malloc(size * sizeof(double*));
    for (int i = 0; i < size; i++)
        matrix[i] = (double*)malloc(size * sizeof(double));
    return matrix;
}

// Free 2D matrix
void free_matrix(double** matrix, int size) {
    for (int i = 0; i < size; i++)
        free(matrix[i]);
    free(matrix);
}

// Fill matrix with random numbers
void generate_random_matrix(double** matrix, int size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            matrix[i][j] = (rand() % 100) + 1;
}

// ijk multiplication
void matmul_ijk(double** A, double** B, double** C, int size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++) {
            C[i][j] = 0.0;
            for (int k = 0; k < size; k++)
                C[i][j] += A[i][k] * B[k][j];
        }
}

// ikj multiplication
void matmul_ikj(double** A, double** B, double** C, int size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            C[i][j] = 0.0;

    for (int i = 0; i < size; i++)
        for (int k = 0; k < size; k++)
            for (int j = 0; j < size; j++)
                C[i][j] += A[i][k] * B[k][j];
}

// Blocked ikj multiplication
void matmul_ikj_blocking(double** A, double** B, double** C, int size, int block_size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            C[i][j] = 0.0;

    for (int i = 0; i < size; i += block_size) {
        for (int k = 0; k < size; k += block_size) {
            for (int j = 0; j < size; j += block_size) {
                for (int ii = i; ii < i + block_size && ii < size; ii++)
                    for (int kk = k; kk < k + block_size && kk < size; kk++)
                        for (int jj = j; jj < j + block_size && jj < size; jj++)
                            C[ii][jj] += A[ii][kk] * B[kk][jj];
            }
        }
    }
}

// Compute GFlops
double calculate_GFlops(double time_taken, int size) {
    double flops = 2.0 * size * size * size;
    return flops / (time_taken * 1e9);
}

// Compute relative Frobenius norm error
double relative_frobenius_error(double** C1, double** C2, int size) {
    double norm_diff = 0.0, norm_ref = 0.0;
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++) {
            double diff = C1[i][j] - C2[i][j];
            norm_diff += diff * diff;
            norm_ref += C2[i][j] * C2[i][j];
        }
    return sqrt(norm_diff) / sqrt(norm_ref);
}

// Flatten 2D matrix to 1D
void flatten_matrix(double** src, double* dst, int size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            dst[i*size + j] = src[i][j];
}

// Copy 1D array back to 2D
void copy_flat_to_2D(double* src, double** dst, int size) {
    for (int i = 0; i < size; i++)
        for (int j = 0; j < size; j++)
            dst[i][j] = src[i*size + j];
}

int main() {
    srand(time(NULL));
    openblas_set_num_threads(1); // single-threaded OpenBLAS

    int sizes[] = {SIZE_2000, SIZE_4000};

    for (int s = 0; s < 2; s++) {
        int N = sizes[s];
        printf("\n==== Testing %dx%d Matrices ====\n", N, N);

        double **A = allocate_matrix(N);
        double **B = allocate_matrix(N);
        double **C_ijk = allocate_matrix(N);
        double **C_ikj = allocate_matrix(N);
        double **C_block = allocate_matrix(N);
        double **C_blas = allocate_matrix(N);

        generate_random_matrix(A, N);
        generate_random_matrix(B, N);

        clock_t start, end;
        double time_taken, gflops;

        // ---- ijk ----
        start = clock();
        matmul_ijk(A, B, C_ijk, N);
        end = clock();
        time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
        gflops = calculate_GFlops(time_taken, N);
        printf("ijk: Time = %.4f sec, GFlops = %.4f\n", time_taken, gflops);

        // ---- ikj ----
        start = clock();
        matmul_ikj(A, B, C_ikj, N);
        end = clock();
        time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
        gflops = calculate_GFlops(time_taken, N);
        printf("ikj: Time = %.4f sec, GFlops = %.4f\n", time_taken, gflops);

        // ---- ikj blocking ----
        start = clock();
        matmul_ikj_blocking(A, B, C_block, N, BLOCK_SIZE);
        end = clock();
        time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
        gflops = calculate_GFlops(time_taken, N);
        printf("ikj blocking: Time = %.4f sec, GFlops = %.4f\n", time_taken, gflops);

        // ---- OpenBLAS ----
        double* A_flat = (double*)malloc(N*N*sizeof(double));
        double* B_flat = (double*)malloc(N*N*sizeof(double));
        double* C_flat = (double*)malloc(N*N*sizeof(double));
        flatten_matrix(A, A_flat, N);
        flatten_matrix(B, B_flat, N);

        start = clock();
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    N, N, N, 1.0, A_flat, N, B_flat, N, 0.0, C_flat, N);
        end = clock();
        time_taken = ((double)(end - start)) / CLOCKS_PER_SEC;
        gflops = calculate_GFlops(time_taken, N);
        printf("OpenBLAS dgemm: Time = %.4f sec, GFlops = %.4f\n", time_taken, gflops);

        copy_flat_to_2D(C_flat, C_blas, N);

        // Compute relative errors
        printf("Relative Frobenius Error ijk vs OpenBLAS: %.6e\n", relative_frobenius_error(C_ijk, C_blas, N));
        printf("Relative Frobenius Error ikj vs OpenBLAS: %.6e\n", relative_frobenius_error(C_ikj, C_blas, N));
        printf("Relative Frobenius Error ikj_blocking vs OpenBLAS: %.6e\n", relative_frobenius_error(C_block, C_blas, N));

        // Free memory
        free_matrix(A, N); free_matrix(B, N);
        free_matrix(C_ijk, N); free_matrix(C_ikj, N); free_matrix(C_block, N); free_matrix(C_blas, N);
        free(A_flat); free(B_flat); free(C_flat);
    }

    return 0;
}
