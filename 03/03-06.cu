// 1D vector convolution
#include<cstdio>

// CPU implementation of 1D convolution
void conv1d_cpu(const float* in, float* out, const float* kernel, int input_size, int kernel_size) 
    {
    // Calculates the output size (input shrinks by kernel_size −1)
    int output_size = input_size - kernel_size + 1;
    
    // Iterates over each output position
    for (int i = 0; i < output_size; ++i) 
        { 
        float sum = 0.0f;
        // The inner loop performs a dot product with the kernel at the current position.
        for (int j = 0; j < kernel_size; ++j) 
            {
            sum += in[i + j] * kernel[j];
            }
        
        // Stores the computed convolution result    
        out[i] = sum;
        }
    return;
    }


// GPU implementation of 1D convolution    
__global__ void conv1d_kernel(const float* in, float* out, const float* kernel, int input_size, int kernel_size) 
    {
    // Each thread computes one output element
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_size = input_size - kernel_size + 1;

    // Boundary check for output size
    if (output_idx < output_size) 
        { 
        float sum = 0.0f;
        // Performs a dot product with the kernel at this position
        for (int k_idx = 0; k_idx < kernel_size; ++k_idx)
            {
            sum += in[output_idx + k_idx] * kernel[k_idx];
            }
        // Writes the computed convolution result
        out[output_idx] = sum;
        }
    return;
    }


int main(void)
    {
    int input_size = 100000, kernel_size = 32;
    int output_size = input_size - kernel_size + 1;

    // Uses 256 threads per block for the 1D layout
    dim3 threadsPerBlock(256);

    // Calculates the blocks needed to cover the output
    dim3 blocksPerGrid((output_size + threadsPerBlock.x - 1) / threadsPerBlock.x);

    // Launches the kernel with the 1D grid
    // conv1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, d_kernel, input_size, kernel_size);
    
    printf("\nTodo bien.\n\n");

    return 0;
    }