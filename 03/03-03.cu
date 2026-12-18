// 2D matrix transposition
#include <cmath>
#include <cstdio>
#include "utils.h"


// CPU implementation of matrix transposition
void transpose_cpu(const float* in, float* out, int num_rows, int num_cols) 
    {
    // Iterates over all elements in the matrix
    for (int row = 0; row < num_rows; ++row)
        {
        for (int column = 0; column < num_cols; ++column) 
            {
            // Reads from the (row, col) position and writes to the (col, row) position to transpose
            out[column * num_rows + row] = in[row *num_cols + column];
            // printf("(%d, %d): Read %d -> Write %d\n", row, column, row *num_cols + column, column * num_rows + row);
            }
        }
    return;
    }


// CUDA kernel for out-of-place matrix transposition
__global__ void transpose_kernel(const float* in, float* out, int num_rows, int num_cols) 
    {
    // Calculates this thread’s 2D coordinates in the input matrix
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Boundary check to ensure valid indices
    if (row < num_rows && column < num_cols) 
        { 
        // Calculates the 1D index for the source element in the input matrix
        int in_index = row * num_cols + column;

        // Calculates the 1D index for the destination element in the output (swaps row/col)
        int out_index = column * num_rows + row; 
        
        // Copies an element from the input to the transposed position in the output
        out[out_index] = in[in_index];
        }    

    return;    
    }


void print_info(int rows, int cols, size_t bytes, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    size_t num_elements = static_cast<size_t>(rows) * cols; 

    printf("Matrix A dimensions: (%u x %u)\n", rows, cols);
    printf("Matrix T dimensions: (%u x %u)\n", cols, rows);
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
 
    
// Compares two arrays 2D and returns true or false if they are equal or not
// If unequal, writes the first mismatching index into *bad_idx
/*
bool are_arrays_equal(const float *a, const float *b, int num_rows, int num_cols, int *bad_idx)
    {
    int idx = 0;
    *bad_idx = -1;                         // Default value. If there is a mismatch in the first index, bad_idx will be 0
    bool is_equal = true;                  // As nvcc compiles .cu as C++, there is no need for #include <stdbool.h>
    
    for (int m = 0; m < num_rows; ++m)
        {    
        for (int n = 0; n < num_cols; ++n)
            {
            idx = (num_cols * m) + n;    
            if (a[idx] != b[idx])          // Fine for addition but Epsilon tolerance (fabsf(a[idx] - b[idx]) > 1e-5f) needs to be used for operations like dot product (producto escalar)
                {
                *bad_idx = idx;
                is_equal = false;
                return is_equal;          // Break won't exit the for/for nesting so return here is the only option that avoids complexity
                }
            } // n
        } // m
    
    return is_equal;
    }
*/   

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


int main()
    {
    // int num_rows = 28;
    // int num_cols = 28;    
    int num_rows = 3;
    int num_cols = 2;    

    // Number of bytes needed for each matrix with dimension (num_rows x num_cols). Items are of type float. size_t = unsigned int 
    size_t num_elements = static_cast<size_t>(num_rows) * num_cols; 
    size_t bytes = num_elements * sizeof(float);    

    // 16 × 16 thread blocks (256 threads total)
    dim3 threadsPerBlock(16, 16);                          

    // Calculates the grid dimensions using ceiling division2
    dim3 blocksPerGrid((num_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (num_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    const char *ANSI_red    = "\033[91m";
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";

    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix transposition CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(num_rows, num_cols, bytes, threadsPerBlock, blocksPerGrid);
    float *h_A = static_cast<float*>(malloc(bytes));
    float *h_TG = static_cast<float*>(malloc(bytes));
    float *h_TC = static_cast<float*>(malloc(bytes));
    

    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize2d(h_A, num_rows, num_cols);
    
  
    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_A, *d_TG;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_TG, bytes);
    

    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    

    // 5.1. Launch the CPU version of the kernel on the Host
    // This loop is the CPU equivalent of the m x n threads, but sequential instead of parallel
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    transpose_cpu(h_A, h_TC, num_rows, num_cols); 

    //Loops over the batch to transpose each image
    for (int batch = 0; batch < 100; ++batch) 
        { 
        /*
        float* d_in = device_input + batch * 28 * 28;      // Pointer arithmetic to access each image in the batch
        float* d_out = device_output + batch * 28 * 28;

        // Launches the kernel for the current image in the batch    
        transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, num_rows, num_cols);
        */
        }    

    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    printf("\n%s5.2. Run the kernel in the Device (GPU), %d threads in parallel.%s\n", ANSI_yellow, (num_rows * num_cols), ANSI_reset);    
    transpose_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_TG, num_rows, num_cols);


    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results to Host from Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_TG, d_TG, bytes, cudaMemcpyDeviceToHost);

    // Display - after trasposing cols are rows and rows are cols
    display2d(h_TG, num_cols, num_rows, "GPU compute", "TG");
    display2d(h_TC, num_cols, num_rows, "CPU compute", "TC"); 

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_2d(h_TG, h_TC, num_rows, num_cols, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_TG[bad_index], h_TC[bad_index], ANSI_reset);

    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_A);
    free(h_TG);
    free(h_TC);
    cudaFree(d_A);
    cudaFree(d_TG);

    return 0;
    }