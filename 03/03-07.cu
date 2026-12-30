// 2D matrix convolution
#include <cstdio>
#include "utils.h"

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


void print_info(int I_rows, int I_cols, int M, int O_rows, int O_cols, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    size_t I_num_elements = static_cast<size_t>(I_rows) * I_cols;   // Input matrix
    size_t M_num_elements = static_cast<size_t>(M) * M;             // Mask matrix
    size_t O_num_elements = static_cast<size_t>(O_rows) * O_cols;   // Output matrix

    printf("Input matrix   : dimensions (%u x %u), %zu elements, array size %zu bytes\n", I_rows, I_cols, I_num_elements, I_num_elements*sizeof(float));
    printf("Mask matrix    : dimensions (%u x %u), %zu elements, array size %zu bytes \n", M, M, M_num_elements, M_num_elements*sizeof(float));
    printf("Output matrix  : dimensions (%u x %u), %zu elements, array size %zu bytes\n", O_rows, O_cols, O_num_elements, O_num_elements*sizeof(float));
    printf("threadsPerBlock: (%u, %u, %u)\n", threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);    
    printf("blocksPerGrid  : (%u, %u, %u)\n", blocksPerGrid.x, blocksPerGrid.y, blocksPerGrid.z);         

    return;     
    }

 
// Populates an array and prints the corresponding 2D Matrix
void initialize2dA(float *h_ptr, int rows, int cols)
    {
    int hd_idx = 0;
    for (int m = 0; m < rows; ++m)
        {
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            h_ptr[hd_idx] = (float)((n + m + 1) + ((n + 2) * 2.1)) + powf((float)(m + 2), (float)(n + 2));
            } // n
        } // m    
    display2d(h_ptr, rows, cols, "initialized", "I");
    return;    
    }


// Populates an array and prints the corresponding 2D Matrix, different algorithm
void initialize2dB(float *h_ptr, int rows, int cols)
    {
    int hd_idx = 0;
    for (int m = 0; m < rows; ++m)
        {
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            h_ptr[hd_idx] = (float)((n + m + 1) + ((n + 2) * 2.1)) + sinf((float)(m * 1.37f + n * 0.73f)) * 10.0f + cosf((float)(hd_idx) * 0.314159f);
            } // n
        } // m    
    display2d(h_ptr, rows, cols, "initialized", "M");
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
    // int height = 256, width = 256, kernel_dim = 3;
    int height = 5;
    int width = 10;
    int kernel_dim = 3;
    
    // Calculates the output feature map dimensions (unpadded convolution)
    int output_h = height - kernel_dim + 1; 
    int output_w = width - kernel_dim + 1;

    // Number of bytes needed for each matrix. Items are of type float. size_t = unsigned integer (usually 64-bit) 
    size_t I_num_elements = static_cast<size_t>(height) * width;            // Input matrix
    size_t M_num_elements = static_cast<size_t>(kernel_dim) * kernel_dim;   // Mask matrix
    size_t O_num_elements = static_cast<size_t>(output_h) * output_w;       // Output matrix
    size_t I_bytes = I_num_elements * sizeof(float);    
    size_t M_bytes = M_num_elements * sizeof(float);    
    size_t O_bytes = O_num_elements * sizeof(float);    
    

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
    print_info(height, width, kernel_dim, output_h, output_w, threadsPerBlock, blocksPerGrid);
    float *h_I = static_cast<float*>(malloc(I_bytes));       // Host Input  (Matrix height x width)
    float *h_OG = static_cast<float*>(malloc(O_bytes));      // Host Output (GPU Calculation, Matrix)
    float *h_OC = static_cast<float*>(malloc(O_bytes));      // Host Output (CPU Calculation, Matrix)
    float *h_M = static_cast<float*>(malloc(M_bytes));       // Host Mask   (Matrix)


    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize2dA(h_I, height, width);
    initialize2dB(h_M, kernel_dim, kernel_dim);


    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_I, *d_O, *d_M;
    cudaMalloc((void**)&d_I, I_bytes);
    cudaMalloc((void**)&d_O, O_bytes);    
    cudaMalloc((void**)&d_M, M_bytes);    


    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_I, h_I, I_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, M_bytes, cudaMemcpyHostToDevice);


    // 5.1. Launch the CPU version of the kernel on the Host
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    conv2d_cpu(h_I, h_OC, h_M, height, width, kernel_dim); 

    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    size_t launched_threads = static_cast<size_t>(blocksPerGrid.x) * blocksPerGrid.y * blocksPerGrid.z * threadsPerBlock.x * threadsPerBlock.y * threadsPerBlock.z;
    printf("\n%s5.2. Run the kernel in the Device (GPU), %zu threads in parallel.%s\n", ANSI_yellow, launched_threads, ANSI_reset);    
    conv2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_I, d_O, d_M, height, width, kernel_dim); 

    // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results to Host from Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_OG, d_O, O_bytes, cudaMemcpyDeviceToHost);
    
    // Display
    display2d(h_OG, output_h, output_w, "GPU compute", "OG");
    display2d(h_OC, output_h, output_w, "CPU compute", "OC"); 

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal_2d(h_OG, h_OC, output_h, output_w, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_NG[bad_index], h_NC[bad_index], ANSI_reset);    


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


