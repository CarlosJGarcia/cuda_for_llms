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
    height = 5;
    width = 10;
    
    // Calculates the downsampled output dimensions
    int output_h = height / pool_dim; 
    int output_w = width / pool_dim;

    // Number of bytes needed for each matrix. Items are of type float. size_t = unsigned integer (usually 64-bit) 
    size_t I_num_elements = static_cast<size_t>(height) * width;            // Input matrix
    size_t P_num_elements = static_cast<size_t>(pool_dim) * pool_dim;       // Pool matrix
    size_t O_num_elements = static_cast<size_t>(output_h) * output_w;       // Output matrix
    size_t I_bytes = I_num_elements * sizeof(float);    
    size_t P_bytes = P_num_elements * sizeof(float);    
    size_t O_bytes = O_num_elements * sizeof(float);    

    // 16 × 16 thread blocks for the downsampled output
    dim3 threadsPerBlock(16, 16);
    
    // The grid covers the smaller output feature map.
    dim3 blocksPerGrid((output_w + threadsPerBlock.x - 1) / threadsPerBlock.x, (output_h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    //const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";     


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix Max pooling CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    //print_info(height, width, kernel_dim, output_h, output_w, threadsPerBlock, blocksPerGrid);
    float *h_I = static_cast<float*>(malloc(I_bytes));       // Host Input  (Matrix height x width)
    float *h_OG = static_cast<float*>(malloc(O_bytes));      // Host Output (GPU Calculation, Matrix)
    float *h_OC = static_cast<float*>(malloc(O_bytes));      // Host Output (CPU Calculation, Matrix)
    float *h_P = static_cast<float*>(malloc(P_bytes));       // Host Pool   (Matrix)

    // Launches the max pooling kernel        
    // maxpool2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, height, width, pool_dim); 


     // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_I);
    free(h_OC);
    free(h_OG);
    free(h_P);
    // cudaFree(d_I);
    // cudaFree(d_O);
    // cudaFree(d_M);
    
    return 0;
    }
