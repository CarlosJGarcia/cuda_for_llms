// 2D matrix convolution
#include <cstdio>

// CPU implementation of 2D convolution
void conv2d_cpu(const float* in, float* out, const float* kernel, int height, int width, int kernel_dim) 
    {
    // Calculates the output dimensions (shrinks by kernel_dim −1 in each direction)
    int output_h = height - kernel_dim + 1; 
    int output_w = width - kernel_dim + 1;
    
    // The outer loops iterate over each output pixel position.
    for (int r = 0; r < output_h; ++r) 
        { 
        for (int c = 0; c < output_w; ++c) 
            {
            float sum = 0.0f;
            
            // The inner loops iterate over the kernel dimensions.
            for (int kr = 0; kr < kernel_dim; ++kr) 
                { 
                for (int kc = 0; kc < kernel_dim; ++kc) 
                    {
                    // Calculates the input position for the current kernel element
                    int input_row = r + kr;
                    int input_col = c + kc;
                    
                    // Multiplies and accumulates the input pixel with the kernel weight
                    sum += in[input_row * width + input_col] * kernel[kr * kernel_dim + kc]; 
                    }
                }   
            //  Stores the computed convolution result for this output position
            out[r * output_w + c] = sum;
            }
        }
    return; 
    }


// Naive CUDA kernel for 2D convolution
__global__ void conv2d_kernel(const float* in, float* out, const float* kernel, int height, int width, int kernel_dim) 
    {
    int output_col = blockIdx.x * blockDim.x + threadIdx.x;
    int output_row = blockIdx.y * blockDim.y + threadIdx.y;

    int output_h = height - kernel_dim + 1;
    int output_w = width - kernel_dim + 1;

    if (output_row < output_h && output_col < output_w) 
        {
        float sum = 0.0f;
        for (int kernel_row = 0; kernel_row < kernel_dim; ++kernel_row) 
            {
            for (int kernel_col = 0; kernel_col < kernel_dim; ++kernel_col) 
                {
                // Calculates the current input coordinate based on the top-left corner of the sliding window (output_row, output_col) and the position within the kernel (kernel_row, kernel_col)
                int input_row = output_row + kernel_row;  
                int input_col = output_col + kernel_col;
                // Performs one multiply-add operation, accumulating the dot product between the input patch and the kernel
                sum += in[input_row * width + input_col] * kernel[kernel_row * kernel_dim + kernel_col];  
                }
            }
        out[output_row * output_w + output_col] = sum;
        }
    return;
    }

 
 // H2D -> Kernel -> D2H
// --------------------
// 1. Allocate Host memory (RAM, malloc)
// 2. Initialize data on the Host
// 3. Allocate Device memory (VRAM, cudaMalloc)
// 4. Copy data from Host to Device (cudaMemcpy)
// 5. Launch the kernel on the Device (kernel<<<1, n>>>(params))
// 6. Copy results from Device to Host (cudaMemcpy)
// 7. Free all memory (free, cudaFree)


// Kernel depvelopment
// ----------------------
// 1. Implement on CPU
// 2. Implement on GPU
// 3. Verify   


int main(void)
    {
    int height = 256, width = 256, kernel_dim = 3;
    
    // Calculates the output feature map dimensions
    int output_h = height - kernel_dim + 1; 
    int output_w = width - kernel_dim + 1;

    // 16 × 16 thread blocks for 2D output
    dim3 threadsPerBlock(16, 16); 
    
    // Sizes the grid to cover the entire output feature map
    dim3 blocksPerGrid((output_w + threadsPerBlock.x - 1) / threadsPerBlock.x, (output_h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix convolution CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    //print_info(num_rows, num_cols, bytes, threadsPerBlock, blocksPerGrid);
    //float *h_A = static_cast<float*>(malloc(bytes));
    //float *h_NG = static_cast<float*>(malloc(bytes));
    //float *h_NC = static_cast<float*>(malloc(bytes));   

    // Launches the 2D convolution kernel
    // conv2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, d_kernel, height, width, kernel_dim); 

    printf("\nTodo bien.\n\n");
    return 0;
    }


