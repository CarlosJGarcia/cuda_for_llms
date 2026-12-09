// scale-vecadd.cu scale up vecadd. Sums two vectors of 1 million elements each one

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Define the kernel (a function that runs in the GPU
// Parameters: Three pointers a, b and c. They contain the starting memory address of an array. Array elements are float.
// a, b and c point to blocks of memory 'sliced' into float-sized slots. Every slot is an item on the array (a float)
// In C/C++ a, b and c are "raw arrays" = blocks of memory accessed via pointers. 
// In mathematics and computing, these "arrays" are vectors (1-dimension)
// Scalable vector addition kernel with boundary checking
__global__ void vectorAdd(float *a, float *b, float *c, int n)   
    {
    // i is an index so it is an int.    
    // blockIdx.x  ID of the current Block (floor number)
    // blockDim. x The total number of threads in a block (how many rooms are on each floor)
    // threadIdx.x ID of the current thread within the block (door number)
    int i = blockIdx.x * blockDim.x + threadIdx.x; 
    if (i < n) 
        {
        c[i] = a[i] + b[i];                                  // Sum items in a[i] and b[i] and store the result in c[i]
        }
    }


int main() 
    {
    // Set up variables and allocate host (CPU) memory (RAM) - use h_ prefix for host
    int n = 1000000;                       // Number of items on each vector (1 million)
    size_t bytes = n * sizeof(float);      // Number of bytes needed for each vector 

    // Choose a reasonable block size. It must be a multiple of the 32-thread warp size and no larger than 1024; values from 128 to 1024 are typical.
    int threadsPerBlock = 256;

    // Integer ceiling division to ensure enough blocks to cover all elements
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock; 

    const char *ANSI_yellow = "\033[93m";
    const char *ANSI_reset = "\033[0m";    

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
    printf("\n%sRunning the kernel in the GPU%s\n", ANSI_yellow, ANSI_reset);
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, n);

    // Copy results back to host
    printf("%sCopy data back to host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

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
