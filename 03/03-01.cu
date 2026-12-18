// 1D vector addition. The CUDA hello, world.

#include <cstdio>
#include <cmath>
#include "utils.h"

// 1D vector addition kernel
__global__ void vectorAdd_kernel(const float* a, const float* b, float* c, int num_elements) 
    {
    // Calculates the global thread index
    int index = blockIdx.x * blockDim.x + threadIdx.x; 
    
    // Boundary check to prevent out-of-bounds access
    if (index < num_elements) 
        { 
        // Each thread performs one element-wise addition
        c[index] = a[index] + b[index];
        }
    
    return;    
    }


// 1D vector addition CPU version
void vectorAdd_cpu(const float* a, const float* b, float* c, int thread_id)
    {
    printf("Running thread %d\n", thread_id);
    c[thread_id] = a[thread_id] + b[thread_id];
    return;    
    }
    

// Compares two arrays and returns true or false if they are equal or not
// If unequal, writes the first mismatching index into *bad_idx
/*
bool are_arrays_equal(const float *a, const float *b, int top, int *bad_idx)
    {
    *bad_idx = -1;        // Default value. If there is a mismatch in the first index, bad_idx will be 0
    bool is_equal = true; // As nvcc compiles .cu as C++, there is no need for #include <stdbool.h>
    
    for (int n = 0 ; n < top ; ++n)
        if (a[n] != b[n])          // Fine for addition but Epsilon tolerance (fabsf(a[n] - b[n]) > 1e-5f) needs to be used for operations like dot product (producto escalar)
            {
            *bad_idx = n;
            is_equal = false;
            break;
            }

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
    // 1. Allocate Host memory (RAM, malloc)    
    int n = 8, i = 0;                      // Number of items on each vector
    size_t bytes = n * sizeof(float);      // Number of bytes needed for each vector with n items of type float. size_t = unsigned int     

    const char *ANSI_red    = "\033[91m";
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";
         

    printf("\n%s1D vector addition CUDA%s\n", ANSI_yellow, ANSI_reset);
    printf("\n%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    float *h_d = (float*)malloc(bytes);


    // 2. Initialize data on the Host
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    for (i = 0; i < n; ++i)
        {
        // printf("%d\n",i);
        h_a[i] = (float)(i * 1.1);
        h_b[i] = powf((float)((i * 1.1) + 1), (float)i);  // i^î
        }

    printf("RAM (initialized) a = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_a[i]);
    printf("]\n");    
    printf("RAM (initialized) b = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_b[i]);
    printf("]\n");    
    
    
    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("\n%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_a, *d_b, *d_c;
    cudaMalloc((void**)&d_a, bytes);
    cudaMalloc((void**)&d_b, bytes);
    cudaMalloc((void**)&d_c, bytes);


    // 4. Copy data from Host to Device (cudaMemcpy cudaMemcpyHostToDevice)
    printf("\n%s4. Copy data from Host to Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);


    // 5.1. Launch the CPU version of the kernel on the Host
    // This loop is the CPU equivalent of the n threads, but sequential instead of parallel
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    for (i = 0; i < n; ++i)
        vectorAdd_cpu(h_a, h_b, h_d, i);    


    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    printf("\n%s5.2. Run the kernel in the Device (GPU), %d threads in parallel.%s\n", ANSI_yellow, n, ANSI_reset);
    vectorAdd_kernel<<<1, n>>>(d_a, d_b, d_c, n);

    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results from Device to Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    printf("RAM (GPU compute) c = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_c[i]);
    printf("]\n");    

    printf("RAM (CPU compute) d = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_d[i]);
    printf("]\n");    

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_1d(h_d, h_c, n, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_d[bad_index], h_c[bad_index], ANSI_reset);

    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_d);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    // printf("\nTodo bien.\n\n");    
    return 0;    
    }