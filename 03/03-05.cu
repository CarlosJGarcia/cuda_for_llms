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


int main(void)
    {
    printf("\nTodo bien.\n\n");
    
    return 0;
    }