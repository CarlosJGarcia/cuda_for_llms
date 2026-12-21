// 2D matrix multiplication (GEMM)

// Calculate C = A x B (GEMM, GEneral Matrix Multiplication)
// A is (m × k)
// B is (k × n)
// C is (m × n)

#include <cmath>
#include <cstdio>
#include "utils.h"


// In the book, this function is named gemm_cpu()
void matmul_cpu(const float* A, const float* B, float* C, int M_rows, int N_cols, int K_shared_dim)
    {
    // The outer loops iterate over the dimensions of the output matrix C (m x n)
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


// Displays a  2D Matrix
void display2d(float *h_ptr, int rows, int cols, const char* text, const char* name)
    {
    int hd_idx = 0;
    printf("RAM (%s)\n", text);
    printf("%s = [\n", name);
    for (int m = 0; m < rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            printf("%f, ", h_ptr[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n\n");        
    return;    
    }


// Populates an array and prints the corresponding 2D Matrix
void initialize2dA(float *h_ptr, int rows, int cols)
    {
    int hd_idx = 0;
    for (int m = 0; m < rows; ++m)
        {
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            h_ptr[hd_idx] = (float)((n + m + 1) + ((n + 2) * 2.1)) + powf((float)(m + 2), (float)(n + 2));
            } // n
        } // m    
    display2d(h_ptr, rows, cols, "initialized", "A");
    return;    
    }


// Populates an array and prints the corresponding 2D Matrix, different algorithm
void initialize2dB(float *h_ptr, int rows, int cols)
    {
    int hd_idx = 0;
    for (int m = 0; m < rows; ++m)
        {
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            h_ptr[hd_idx] = (float)((n + m + 1) + ((n + 2) * 2.1)) + sinf((float)(m * 1.37f + n * 0.73f)) * 10.0f + cosf((float)(hd_idx) * 0.314159f);
            } // n
        } // m    
    display2d(h_ptr, rows, cols, "initialized", "B");
    return;    
    }

void print_info(int M_rows, int K, int N_cols, size_t A_bytes, size_t B_bytes, size_t C_bytes, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    size_t num_elements_A = static_cast<size_t>(M_rows) * K;
    size_t num_elements_B = static_cast<size_t>(K) * N_cols;
    size_t num_elements_C = static_cast<size_t>(M_rows) * N_cols;   

    printf("Matrix A: dimensions (%u x %u), %zu elements, array size %zu\n", M_rows, K, num_elements_A, A_bytes);
    printf("Matrix B: dimensions (%u x %u), %zu elements, array size %zu\n", K, N_cols, num_elements_B, B_bytes);
    printf("Matrix C: dimensions (%u x %u), %zu elements, array size %zu\n", M_rows, N_cols, num_elements_C, C_bytes);
    printf("threadsPerBlock: (%u, %u, %u)\n", threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);    
    printf("blocksPerGrid: (%u, %u, %u)\n", blocksPerGrid.x, blocksPerGrid.y, blocksPerGrid.z);         

    return;     
    }


// H2D -> Kernel -> D2H
// --------------------
// 1. Allocate Host memory (RAM, malloc)
// 2. Initialize data on the Host
// 3. Allocate Device memory (VRAM, cudaMalloc)
// 4. Copy data from Host to Device (cudaMemcpy)
// 5. Launch the kernel on the Device (kernel<<<1, n>>>(params))
// 6. Copy results from Device to Host (cudaMemcpy)
// 7. Free all memory (free, cudaFree)


// Kernel depvelopment
// ----------------------
// 1. Implement on CPU
// 2. Implement on GPU
// 3. Verify


int main(void)
    {    
    // Example C = A x B with A (3x2), B (2x3), C (3x3)
    int M_rows = 3;
    int N_cols = 4;
    int K_shared_dim = 2;

    // Book C = A x B with A (512x256), B (256x512), C (512x512)
    // int M_rows = 512;
    // int N_cols = 512;
    // int K_shared_dim = 256;

    // Number of bytes needed for each matrix with dimension (num_rows x num_cols). Items are of type float. size_t = unsigned integer (usually 64-bit) 
    size_t A_num_elements = static_cast<size_t>(M_rows) * K_shared_dim; 
    size_t B_num_elements = static_cast<size_t>(K_shared_dim) * N_cols;
    size_t C_num_elements = static_cast<size_t>(M_rows) * N_cols;  
    size_t A_bytes = A_num_elements * sizeof(float);    
    size_t B_bytes = B_num_elements * sizeof(float);    
    size_t C_bytes = C_num_elements * sizeof(float);    

    // 16 × 16 thread blocks for the output matrix
    dim3 threadsPerBlock(16, 16);
    
    // Sizes the grid to cover the entire output matrix (M × N)
    dim3 blocksPerGrid((N_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (M_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    const char *ANSI_red    = "\033[91m";
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";

    
    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix multiplication CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(M_rows, K_shared_dim, N_cols, A_bytes, B_bytes, C_bytes, threadsPerBlock, blocksPerGrid);
    float *h_A = static_cast<float*>(malloc(A_bytes));
    float *h_B = static_cast<float*>(malloc(B_bytes));
    float *h_C_CPU = static_cast<float*>(malloc(C_bytes));
    float *h_C_GPU = static_cast<float*>(malloc(C_bytes));

    
    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize2dA(h_A, M_rows, K_shared_dim);
    initialize2dB(h_B, K_shared_dim, N_cols);


    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, A_bytes);
    cudaMalloc((void**)&d_B, B_bytes);
    cudaMalloc((void**)&d_C, C_bytes);


    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_A, h_A, A_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, B_bytes, cudaMemcpyHostToDevice);

    
    // 5.1. Launch the CPU version of the kernel on the Host
    // This loop is the CPU equivalent of the m x n threads, but sequential instead of parallel
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    matmul_cpu(h_A, h_B, h_C_CPU, M_rows, N_cols, K_shared_dim);


    // 5.2. Launch the kernel on the Device to compute C = A × B
    printf("\n%s5.2. Run the kernel in the Device (GPU), %u threads launched of which %zu active.%s\n", ANSI_yellow, blocksPerGrid.x * blocksPerGrid.y * threadsPerBlock.x * threadsPerBlock.y, C_num_elements, ANSI_reset);
    matmul_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M_rows, N_cols, K_shared_dim);
    

    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results to Host from Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_C_GPU, d_C, C_bytes, cudaMemcpyDeviceToHost);

    // Display - after trasposing cols are rows and rows are cols
    display2d(h_C_GPU, M_rows, N_cols, "GPU compute", "C_GPU");
    display2d(h_C_CPU, M_rows, N_cols, "CPU compute", "C_CPU"); 

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_2d(h_C_GPU, h_C_CPU, M_rows, N_cols, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_C_GPU[bad_index], h_C_CPU[bad_index], ANSI_reset);


    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_A);
    free(h_B);
    free(h_C_CPU);
    free(h_C_GPU);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;    
    }