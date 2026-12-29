// 1D vector convolution
// Convolution kernel (also called filter or mask) is the vector ( matrix, in 2D) that slides across the input data

#include<cstdio>
#include <clocale>
#include "utils.h"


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


// Displays a 1D Vector
void display1d(float *ptr, int items, const char* text, const char* name)
    {
    printf("RAM (%s)\n", text);
    printf("%s = [", name);
    for (int n = 0; n < items; ++n)
        {
        printf("%f, ", ptr[n]);
        }
    printf("]\n\n");        
    return;    
    }


// Populates a vector and prints the corresponding 1D Vector
void initialize1d(float *ptr, int items, const char* name)
    {
    for (int n = 0; n < items; ++n)
        {    
        ptr[n] = (float)((n+ 1) + ((n + 2) * 2.1)) + powf((float)(n), (float)(n + 2));
        }
    display1d(ptr, items, "initialized", name);
    return;    
    }


int main(void)
    {
    //int input_size = 100000; // 100.000
    //int kernel_size = 32;
    int input_size = 10;
    int kernel_size = 3;
    int output_size = input_size - kernel_size + 1;

    // Number of bytes needed for each vector. Items are of type float. size_t = unsigned int 
    // Actually as there is no padding, the output vector requires a few bytes less than the input vector but for simplicity I reserve the same amount of memory for both
    size_t bytes_vector = input_size * sizeof(float);    
    size_t bytes_mask = kernel_size * sizeof(float);    

    // Uses 256 threads per block for the 1D layout
    dim3 threadsPerBlock(256);

    // Calculates the blocks needed to cover the output
    dim3 blocksPerGrid((output_size + threadsPerBlock.x - 1) / threadsPerBlock.x);

    const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s1D vector convolution CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(input_size, output_size, kernel_size, threadsPerBlock, blocksPerGrid);
    float *h_I = static_cast<float*>(malloc(bytes_vector));
    float *h_OG = static_cast<float*>(malloc(bytes_vector));
    float *h_OC = static_cast<float*>(malloc(bytes_vector));
    float *h_M = static_cast<float*>(malloc(bytes_mask));


    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize1d(h_I, input_size, "I");
    initialize1d(h_M, kernel_size, "M");    


    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_I, *d_O, *d_M;
    cudaMalloc((void**)&d_I, bytes_vector);
    cudaMalloc((void**)&d_O, bytes_vector);
    cudaMalloc((void**)&d_M, bytes_mask);


    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_I, h_I, bytes_vector, cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, bytes_mask, cudaMemcpyHostToDevice);


    // 5.1. Launch the CPU version of the kernel on the Host
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    conv1d_cpu(h_I, h_OC, h_M, input_size, kernel_size);

    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    printf("\n%s5.2. Run the kernel in the Device (GPU)%s\n", ANSI_yellow, ANSI_reset);    
    conv1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_I, d_O, d_M, input_size, kernel_size);
    

    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results to Host from Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_OG, d_O, bytes_vector, cudaMemcpyDeviceToHost);

    // Display - after trasposing cols are rows and rows are cols
    display1d(h_OG, input_size, "GPU compute", "OG");
    display1d(h_OC, input_size, "CPU compute", "OC");


    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_2d(h_OG, h_OC, 1, input_size, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_OG[bad_index], h_OC[bad_index], ANSI_reset);
    
    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_I);
    free(h_OC);
    free(h_OG);
    free(h_M);
    cudaFree(d_I);
    cudaFree(d_O);
    cudaFree(d_M);
    
    return 0;
    }