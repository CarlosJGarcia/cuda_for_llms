// 2D matrix normalization (Softmax)
// Softmax is a mathematical function that takes a vector of real numbers (often called logits) and turns them into a probability distribution
// Every output number is strictly between 0 and 1, and all outputs sum 1

#include <cmath>
#include <cstdio>

// CPU implementation of the softmax function
void softmax_cpu(const float* in, float* out, int num_rows, int num_cols) 
    {
    // Processes each row independently
    for (int row = 0; row < num_rows; ++row) 
        {
        // First pass: finds the maximum value for numerical stability    
        float max_val = in[row * num_cols];
        for (int col = 1; col < num_cols; ++col)
            {
            if (in[row * num_cols + col] > max_val) 
                {
                max_val = in[row * num_cols + col];
                }
            }
        
        // Second pass: computes the sum of exponentials    
        float sum_exp = 0.0f;
        for (int col = 0; col < num_cols; ++col) 
            {
            sum_exp += expf(in[row * num_cols + col] - max_val);
            }

        // Third pass: normalizes to produce probabilities
        for (int col = 0; col < num_cols; ++col) 
            { 
            out[row * num_cols + col] = expf(in[row * num_cols + col] - max_val) / sum_exp;
            }
    }
    return;
    }


// Naive GPU implementation of the softmax function
__global__ void softmax_naive_kernel(const float* in, float* out,
int num_rows, int num_cols) 
    {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int column = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < num_rows && column < num_cols) 
        {
        float max_val = -1e20f;
        // First reduction: every thread in a given row reads the entire row to find the maximum value. This is highly redundant.
        for (int col_idx = 0; col_idx < num_cols; ++col_idx) 
            {
            if (in[row * num_cols + col_idx] > max_val) max_val = in[row *num_cols + col_idx];
            }

        float sum_exp = 0.0f;
        // Second reduction: every thread in that same row reads the entire row again to calculate the sum of exponentials. This is also highly redundant.
        for (int col_idx = 0; col_idx < num_cols; ++col_idx) 
            {
            sum_exp += expf(in[row * num_cols + col_idx] - max_val);
            }

        // Finally, each thread uses the max_val and sum_exp it computed to calculate and write its single output value.
        out[row * num_cols + column] = expf(in[row * num_cols + column] - max_val) / sum_exp;
        }
    return;
    }


int main(void)
    {
    int num_rows = 128, num_cols = 1000;

    // 16 × 16 thread blocks (one thread per output element)
    dim3 threadsPerBlock(16, 16);
    
    // The grid covers the entire input/output matrix.
    dim3 blocksPerGrid((num_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (num_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Launches the naive softmax kernel (each thread computes one output)
    // softmax_naive_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, num_rows, num_cols);
    
    return 0;
    }