// vecadd.cu Sums two vectors of 8 elements

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Define the kernel (a function that runs in the GPU)
// Parameters: Three pointers a, b and c. They contain the starting memory address of an array. Array elements are float.
// a, b and c point to blocks of memory 'sliced' into float-sized slots. Every slot is an item on the array (a float).
// In C/C++ a, b and c are "raw arrays" = blocks of memory accessed via pointers. 
// In mathematics and computing, these "arrays" are vectors (1-dimension). A matrix is 2-dimensional and tensors are 3-dimensional to n-dimensional.
__global__ void vectorAdd(float *a, float *b, float *c)   
    {
    int i = threadIdx.x;          // threadIdx.x is the unique ID of each GPU worker (thread). i is an index so it is an int.
    c[i] = a[i] + b[i];           // Store in c[i] the sum of items in a[i] and b[i]
    }


int main() 
    {
    // Set up variables and allocate host (CPU) memory (RAM) - use h_ prefix for host
    int n = 8;                             // Number of items on each vector
    size_t bytes = n * sizeof(float);      // Number of bytes needed for each vector. size_t = unsigned int 

    const char *ANSI_yellow = "\033[93m";
    const char *ANSI_reset = "\033[0m";    

    // Reserve host memory
    // nvcc compiles .cu files as C++ by default, so float *h = malloc(bytes) requires the (float *) casting -> float *h = (float *)malloc(bytes)
    printf("\n%sAllocating host memory%s\n", ANSI_yellow, ANSI_reset);
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);

    printf("%sAssign value to vectors in host memory%s\n", ANSI_yellow, ANSI_reset);
    for (int i = 0; i < n; ++i)            // ++i is more efficient than i++ if we just want to increment i and don't care about the previous value
        {
        h_a[i] = (float)i;
        h_b[i] = (float)(i * 2);
        }

    // Show the vectors
    printf("a = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_a[i]);
    printf("]\n");    
    printf("b = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_b[i]);
    printf("]\n");    
     

    // Declare device (GPU) pointers and allocate device memory (VRAM)
    float *d_a, *d_b, *d_c;
    printf("\n%sAllocating VRAM%s\n", ANSI_yellow, ANSI_reset);
    cudaMalloc((void**)&d_a, bytes);
    cudaMalloc((void**)&d_b, bytes);
    cudaMalloc((void**)&d_c, bytes);

    
    // Copy data from host to device
    printf("%sCopy data from RAM (host) to VRAM (device)%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // Run the kernel using 1 Block and 8 Threads
    printf("\n%sRunning the kernel in the GPU, %d threads in parallel.%s\n", ANSI_yellow, n, ANSI_reset);
    vectorAdd<<<1, n>>>(d_a, d_b, d_c);

    // Copy results back to host
    printf("%sCopy data back to host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

     // Show the result
    printf("c = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_c[i]);
    printf("]\n");    
    
    // Verification
    int success = 1;
    printf("%s\nCalculate in the CPU and compare. Result: %s", ANSI_yellow, ANSI_reset);
    for (int i = 0; i < n; ++i) 
        {
        if (fabs(h_c[i] - (h_a[i] + h_b[i])) > 1e-5f)  // never compare floats with ==
            { 
            printf("Error at index %d: Got %f, expected %f\n", i, h_c[i], (h_a[i] + h_b[i]));
            success = 0;
            break;
            }
        }
    if (success) 
        {
        printf("All elements are correct.\n\n");
        }

    // Cleanup
    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
    }
