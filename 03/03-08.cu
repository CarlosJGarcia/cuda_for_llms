// 2D matrix Max pooling
#include <cstdio>

// CPU implementation of 2D max pooling
void maxpool2d_cpu(const float* in, float* out, int height, int width, int pool_dim) 
    {
    // The output size is the input size divided by the pool dimension.
    int output_h = height / pool_dim; 
    int output_w = width / pool_dim;
    
    // The outer loops iterate over the output pixels.
    for (int r = 0; r < output_h; ++r) 
        { 
        for (int c = 0; c < output_w; ++c) 
            {
            // Initializes the max value to a very small number
            float max_val = -1e20f; 
            
            // The inner loops scan the pooling window.
            for (int pr = 0; pr < pool_dim; ++pr) 
                { 
                for (int pc = 0; pc < pool_dim; ++pc) 
                    {
                    // Calculates the input position for the current element in the pool
                    int input_row = r * pool_dim + pr; 
                    int input_col = c * pool_dim + pc;
                    float val = in[input_row * width + input_col];
                    // Tracks the maximum value in the pooling window
                    if (val > max_val) max_val = val; 
                    }
                }
            // Stores the maximum value as an output pixel
            out[r * output_w + c] = max_val; 
            }
        }
    return;
    }


__global__ void maxpool2d_kernel(const float* in, float* out, int height, int width, int pool_dim) 
    {
    int output_col = blockIdx.x * blockDim.x + threadIdx.x;
    int output_row = blockIdx.y * blockDim.y + threadIdx.y;

    int output_h = height / pool_dim;
    int output_w = width / pool_dim;

    if (output_row < output_h && output_col < output_w) 
        {
        float max_val = -1e20f;
        for (int pool_row = 0; pool_row < pool_dim; ++pool_row) 
            {
            for (int pool_col = 0; pool_col < pool_dim; ++pool_col) 
                {
                int input_row = output_row * pool_dim + pool_row;
                int input_col = output_col * pool_dim + pool_col;
                float val = in[input_row * width + input_col];
                if (val > max_val) max_val = val;
                }
            }
        out[output_row * output_w + output_col] = max_val;
        }
    return;
    }


int main(void)
    {
    int height = 256, width = 256, pool_dim = 2;
    
    // Calculates the downsampled output dimensions
    int output_h = height / pool_dim; 
    int output_w = width / pool_dim;

    // 16 × 16 thread blocks for the downsampled output
    dim3 threadsPerBlock(16, 16);
    
    // The grid covers the smaller output feature map.
    dim3 blocksPerGrid((output_w + threadsPerBlock.x - 1) / threadsPerBlock.x, (output_h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Launches the max pooling kernel        
    // maxpool2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, height, width, pool_dim); 

    printf("\nTodo bien\n\n");
    return 0;
    }
