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


int main()
    {
    printf("\nTodo bien.\n\n");    
    return 0;    
    }