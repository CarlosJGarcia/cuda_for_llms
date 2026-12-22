// 1D vector convolution
// kernel (also called filter or mask) is the vector ( matrix, in 2D) that slides across the input data

#include<cstdio>
#include <clocale>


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


// H2D -> Kernel -> D2H
// --------------------
// 1. Allocate Host memory (RAM, malloc)
// 2. Initialize data on the Host
// 3. Allocate Device memory (VRAM, cudaMalloc)
// 4. Copy data from Host to Device (cudaMemcpy)
// 5. Launch the kernel on the Device (kernel<<<1, n>>>(params))
// 6. Copy results from Device to Host (cudaMemcpy)
// 7. Free all memory (free, cudaFree)


// Kernel development
// ----------------------
// 1. Implement on CPU
// 2. Implement on GPU
// 3. Verify


void print_info(int in, int out, int mask, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    // Enables thousands separator
    setlocale(LC_NUMERIC, "en_US.UTF-8"); 

    printf("Convolution without padding\n\n");
    printf("Input vector lenght: %'u items\n", in);
    printf("Kernel (filter, mask) length: %u items\n", mask);
    printf("Output vector lenght: %'u items\n", out);
    printf("threadsPerBlock: (%u, %u, %u)\n", threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);    
    printf("blocksPerGrid: (%u, %u, %u)\n", blocksPerGrid.x, blocksPerGrid.y, blocksPerGrid.z);         

    return;     
    }



int main(void)
    {
    int input_size = 100000; // 100.000
    int kernel_size = 32;
    int output_size = input_size - kernel_size + 1;

    // Uses 256 threads per block for the 1D layout
    dim3 threadsPerBlock(256);

    // Calculates the blocks needed to cover the output
    dim3 blocksPerGrid((output_size + threadsPerBlock.x - 1) / threadsPerBlock.x);

    // const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s1D vector convolution CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(input_size, output_size, kernel_size, threadsPerBlock, blocksPerGrid);
    // float *h_A = static_cast<float*>(malloc(bytes));
    // float *h_NG = static_cast<float*>(malloc(bytes));
    // float *h_NC = static_cast<float*>(malloc(bytes));

    // Launches the kernel with the 1D grid
    // conv1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, d_kernel, input_size, kernel_size);
    
    printf("\n");
    return 0;
    }