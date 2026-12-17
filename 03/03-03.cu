// 2D matrix transposition
#include <cstdio>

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

    
int main()
    {
    int num_rows = 28;
    int num_cols = 28;    

    dim3 threadsPerBlock(16, 16);                          // 16 × 16 thread blocks (256 threads total)

    // Calculates the grid dimensions using ceiling division2
    dim3 blocksPerGrid((num_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (num_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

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

    printf("\nTodo bien.\n\n");

    return 0;
    }