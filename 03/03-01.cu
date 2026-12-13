// 1D vector addition

#include <cstdio>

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

    
// H2D -> Kernel -> D2H
// --------------------
// 1. Allocate memory on Host (RAM, malloc)
// 2. Initialize data on the Host
// 3. Allocate memory on the Device (VRAM, cudaMalloc)
// 4. Copy data from Host to Device (cudaMemcpy)
// 5. Launch the kernel on the Device (kernel<<<1, n>>>(params))
// 6. Copy results from Device to Host (cudaMemcpy)
// 7. Free all memory (free, cudaFree)


int main()
    {
    printf("\nTodo bien.\n\n");    
    return 0;    
    }