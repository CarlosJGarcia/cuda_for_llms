// 1D vector addition

#include <cstdio>
#include <cmath>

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
void vectorAdd_CPU(const float* a, const float* b, float* c, int thread_id)
    {
    printf("Running thread %d\n", thread_id);
    c[thread_id] = a[thread_id] + b[thread_id];
    return;    
    }
    

// H2D -> Kernel -> D2H
// --------------------
// 1. Allocate memory on Host (RAM, malloc)
// 2. Initialize data on the Host
// 3. Allocate memory on the Device (VRAM, cudaMalloc)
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
    // 1. Allocate memory on Host (RAM, malloc)    
    int n = 8, i = 0;                      // Number of items on each vector
    size_t bytes = n * sizeof(float);      // Number of bytes needed for each vector with n items of type float. size_t = unsigned int     

    const char *ANSI_reset = "\033[0m";
    const char *ANSI_yellow = "\033[93m";

    printf("\n%s1D vector addition CUDA%s\n", ANSI_yellow, ANSI_reset);
    printf("\n%s1. Allocating host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);


    // 2. Initialize data on the Host
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    for (i = 0; i < n; ++i)
        {
        // printf("%d\n",i);
        h_a[i] = (float)(i * 1.1);
        h_b[i] = powf((float)((i * 1.1) + 1), (float)i);  // i^î
        }

    printf("a = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_a[i]);
    printf("]\n");    
    printf("b = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_b[i]);
    printf("]\n");    
    
    
    // 5. Launch the CPU version of the kernel on the Host
    // This loop is the CPU equivalent of the n threads, but sequential instead of parallel
    printf("\n%s5. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    for (i = 0; i < n; ++i)
        vectorAdd_CPU(h_a, h_b, h_c, i);    


    // 5. Launch the kernel on the Device (kernel<<<1, n>>>(params))


    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results from Device to Host%s\n", ANSI_yellow, ANSI_reset);
    printf("c = [");
    for (int i = 0; i < n; ++i)            
        printf("%f, ",h_c[i]);
    printf("]\n");    

    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    free(h_a);
    free(h_b);
    free(h_c);

    printf("\nTodo bien.\n\n");    
    return 0;    
    }