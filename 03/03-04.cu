// 2D matrix multiplication (GEMM)

#include <cmath>
#include <cstdio>


// In the book, this function is named gemm_cpu()
void matmul_cpu(const float* A, const float* B, float* C, int M_rows, int N_cols, int K_shared_dim)
    {
    // The outer loops iterate over the output matrix C dimensions
    for (int row = 0; row < M_rows; ++row) 
        {
        for (int column = 0; column < N_cols; ++column) 
            {
            // Accumulator for dot product computation (producto escalar de dos vectores)
            float sum = 0.0f;
            // This inner loop computes the dot product of A’s row with B’s column.
            for (int k_idx = 0; k_idx < K_shared_dim; ++k_idx) 
                { 
                sum += A[row * K_shared_dim + k_idx]
                * B[k_idx * N_cols + column];
                }
            // Stores the computed dot product in output matrix C
            C[row * N_cols + column] = sum;
            }
        }
    return;
    }


// Naive CUDA kernel for GEMM (Matrix Multiplication). In the book, this function is named gemm_kernel()
__global__ void matmul_kernel(const float* A, const float* B, float* C, int M_rows, int N_cols, int K_shared_dim) 
    {
    // Each thread computes one output element at (row, column)
    int row = blockIdx.y * blockDim.y + threadIdx.y; 
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    // Boundary check for output matrix dimensions
    if (row < M_rows && column < N_cols) 
        {
        float sum = 0.0f;
        // Loops over shared dimension K to compute the dot product
        for (int k_idx = 0; k_idx < K_shared_dim; ++k_idx) 
            {
            // Multiplies the corresponding elements from A’s row and B’s column
            sum += A[row * K_shared_dim + k_idx] * B[k_idx * N_cols + column];
            }
        // Writes the computed dot product to output matrix C
        C[row * N_cols + column] = sum;
        }
    return;    
    }


int main(void)
    {
    int M_rows = 512, N_cols = 512, K_shared_dim = 256;

    // 16 × 16 thread blocks for the output matrix
    dim3 threadsPerBlock(16, 16);
    
    // Sizes the grid to cover the entire output matrix (M × N)
    dim3 blocksPerGrid((N_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (M_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Launches the kernel to compute C = A × B
    //gemm_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M_rows, N_cols, K_shared_dim);
    
    printf("\nTodo bien.\n\n");
    return 0;    
    }