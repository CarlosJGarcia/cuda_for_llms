// 2D matrix normalization (Softmax)
// Softmax is a mathematical function that takes a vector of real numbers (often called logits) and turns them into a probability distribution
// Every output number is strictly between 0 and 1, and all outputs sum 1

#include <cmath>
#include <cstdio>
#include "utils.h"

void print_info(int rows, int cols, size_t bytes, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    size_t num_elements = static_cast<size_t>(rows) * cols; 

    printf("Matrix dimensions: (%u x %u)\n", rows, cols);
    printf("Matrix num_elements: %zu\n", num_elements);
    printf("Matrix array size %zu bytes\n", bytes);
    printf("threadsPerBlock: (%u, %u, %u)\n", threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);    
    printf("blocksPerGrid: (%u, %u, %u)\n", blocksPerGrid.x, blocksPerGrid.y, blocksPerGrid.z);         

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
void initialize2d(float *h_ptr, int rows, int cols)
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


// CPU implementation of the softmax function
void softmax_cpu(const float* in, float* out, int num_rows, int num_cols) 
    {
    // Processes each row independently
    for (int row = 0; row < num_rows; ++row) 
        {
        // First pass: finds the maximum value for numerical stability    
        float max_val = in[row * num_cols];
        for (int col = 1; col < num_cols; ++col)
            {
            if (in[row * num_cols + col] > max_val) 
                {
                max_val = in[row * num_cols + col];
                }
            }
        
        // Second pass: computes the sum of exponentials    
        float sum_exp = 0.0f;
        for (int col = 0; col < num_cols; ++col) 
            {
            sum_exp += expf(in[row * num_cols + col] - max_val);
            }

        // Third pass: normalizes to produce probabilities
        for (int col = 0; col < num_cols; ++col) 
            { 
            out[row * num_cols + col] = expf(in[row * num_cols + col] - max_val) / sum_exp;
            }
    }
    return;
    }


// Naive GPU implementation of the softmax function
__global__ void softmax_naive_kernel(const float* in, float* out,
int num_rows, int num_cols) 
    {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows && column < num_cols) 
        {
        float max_val = -1e20f;
        // First reduction: every thread in a given row reads the entire row to find the maximum value. This is highly redundant.
        for (int col_idx = 0; col_idx < num_cols; ++col_idx) 
            {
            if (in[row * num_cols + col_idx] > max_val) max_val = in[row *num_cols + col_idx];
            }

        float sum_exp = 0.0f;
        // Second reduction: every thread in that same row reads the entire row again to calculate the sum of exponentials. This is also highly redundant.
        for (int col_idx = 0; col_idx < num_cols; ++col_idx) 
            {
            sum_exp += expf(in[row * num_cols + col_idx] - max_val);
            }

        // Finally, each thread uses the max_val and sum_exp it computed to calculate and write its single output value.
        out[row * num_cols + column] = expf(in[row * num_cols + column] - max_val) / sum_exp;
        }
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
    // int num_rows = 128
    // int num_cols = 1000;
    int num_rows = 3;
    int num_cols = 2;    

    // Number of bytes needed for each matrix with dimension (num_rows x num_cols). Items are of type float. size_t = unsigned int 
    size_t num_elements = static_cast<size_t>(num_rows) * num_cols; 
    size_t bytes = num_elements * sizeof(float);

    // 16 × 16 thread blocks (256 threads total, one thread per output element)
    dim3 threadsPerBlock(16, 16);
    
    // Calculates the grid dimensions using ceiling division2. The grid covers the entire input/output matrix.
    dim3 blocksPerGrid((num_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (num_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix normalization (Softmax) CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(num_rows, num_cols, bytes, threadsPerBlock, blocksPerGrid);
    float *h_A = static_cast<float*>(malloc(bytes));
    float *h_NG = static_cast<float*>(malloc(bytes));
    float *h_NC = static_cast<float*>(malloc(bytes));


    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize2d(h_A, num_rows, num_cols);


    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_A, *d_N;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_N, bytes);    


    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);


    // 5.1. Launch the CPU version of the kernel on the Host
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    softmax_cpu(h_A, h_NC, num_rows, num_cols); 

    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    printf("\n%s5.2. Run the kernel in the Device (GPU), %d threads in parallel.%s\n", ANSI_yellow, (num_rows * num_cols), ANSI_reset);    
    softmax_naive_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_N, num_rows, num_cols);
    

    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results to Host from Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_NG, d_N, bytes, cudaMemcpyDeviceToHost);

    // Display - after trasposing cols are rows and rows are cols
    display2d(h_NG, num_cols, num_rows, "GPU compute", "TG");
    display2d(h_NC, num_cols, num_rows, "CPU compute", "TC"); 

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_2d(h_NG, h_NC, num_rows, num_cols, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_NG[bad_index], h_NC[bad_index], ANSI_reset);

    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_A);
    free(h_NG);
    free(h_NC);
    cudaFree(d_A);
    cudaFree(d_N);

    return 0;
    }