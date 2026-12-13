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
    }


int main()
    {
    printf("\nTodo bien.\n\n");    
    return 0;    
    }