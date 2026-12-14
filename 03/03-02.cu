// 2D matrix addition

#include <cstdio>

// CPU implementation of 2D matrix addition
void matrixAdd_cpu(const float* A, const float* B, float* C, int num_rows, int num_cols) 
    {
    // Nested loops iterate over all matrix elements.
    for (int row = 0; row < num_rows; ++row)
        { 
        for (int col = 0; col < num_cols; ++col) 
            {
            // Converts 2D coordinates to a 1D memory index (row-major layout)
            int index = row * num_cols + col; 
            
            // Performs element-wise addition
            C[index] = A[index] + B[index];
            }
        }
    return;
    }


// Naive CUDA kernel for 2D matrix addition    
__global__ void matrixAdd_kernel(const float* A, const float* B, float* C, int num_rows, int num_cols) 
    {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;     // Calculates the thread’s global row index    
    int column = blockIdx.x * blockDim.x + threadIdx.x;  // Calculates the thread’s global column index 
    
    // A boundary check ensures that threads outside the matrix dimensions do not work. This is critical when matrix dimensions are not perfectly divisible by the block dimensions.
    if (row < num_rows && column < num_cols) 
        { 
        // Flattens the 2D (row, column) coordinate into a 1D memory index to access the data, which is stored linearly    
        int index = row * num_cols + column;
        
        C[index] = A[index] + B[index];
        }
    
    return;
    }


int main()
    {
    printf("\nTodo bien.\n\n");    
    return 0;    
    }