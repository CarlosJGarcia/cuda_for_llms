// 2D matrix Max pooling
#include <cstdio>
#include "utils.h"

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


void print_info(int I_rows, int I_cols, int M, int O_rows, int O_cols, dim3 threadsPerBlock, dim3 blocksPerGrid)
    {
    size_t I_num_elements = static_cast<size_t>(I_rows) * I_cols;   // Input matrix
    size_t M_num_elements = static_cast<size_t>(M) * M;             // Mask matrix
    size_t O_num_elements = static_cast<size_t>(O_rows) * O_cols;   // Output matrix

    printf("Input matrix   : dimensions (%u x %u), %zu elements, array size %zu bytes\n", I_rows, I_cols, I_num_elements, I_num_elements*sizeof(float));
    printf("Pool matrix    : dimensions (%u x %u), %zu elements, array size %zu bytes \n", M, M, M_num_elements, M_num_elements*sizeof(float));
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
    size_t O_num_elements = static_cast<size_t>(output_h) * output_w;       // Output matrix
    size_t I_bytes = I_num_elements * sizeof(float);    
    size_t O_bytes = O_num_elements * sizeof(float);    

    // 16 × 16 thread blocks for the downsampled output
    dim3 threadsPerBlock(16, 16);
    
    // The grid covers the smaller output feature map.
    dim3 blocksPerGrid((output_w + threadsPerBlock.x - 1) / threadsPerBlock.x, (output_h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    const char *ANSI_red    = "\033[91m";   
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";     


    // 1. Allocate Host memory (RAM, malloc) 
    printf("\n%s2D matrix Max pooling CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    print_info(height, width, pool_dim, output_h, output_w, threadsPerBlock, blocksPerGrid);
    float *h_I = static_cast<float*>(malloc(I_bytes));       // Host Input  (Matrix height x width)
    float *h_OG = static_cast<float*>(malloc(O_bytes));      // Host Output (GPU Calculation, Matrix)
    float *h_OC = static_cast<float*>(malloc(O_bytes));      // Host Output (CPU Calculation, Matrix)


    // 2. Initialize data on the Host
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    initialize2dA(h_I, height, width);


    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_I, *d_O;
    cudaMalloc((void**)&d_I, I_bytes);
    cudaMalloc((void**)&d_O, O_bytes);    


    // 4. Copy data from Host to Device (cudaMemcpy)
    printf("\n%s4. Copy data to Device from Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_I, h_I, I_bytes, cudaMemcpyHostToDevice);


     // 5.1. Launch the CPU version of the kernel on the Host
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    maxpool2d_cpu(h_I, h_OC, height, width, pool_dim);
    
    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    size_t launched_threads = static_cast<size_t>(blocksPerGrid.x) * blocksPerGrid.y * blocksPerGrid.z * threadsPerBlock.x * threadsPerBlock.y * threadsPerBlock.z;
    printf("\n%s5.2. Run the kernel in the Device (GPU), %zu threads in parallel.%s\n", ANSI_yellow, launched_threads, ANSI_reset);    
    maxpool2d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_I, d_O, height, width, pool_dim); 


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
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_OG[bad_index], h_OC[bad_index], ANSI_reset);    


     // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_I);
    free(h_OC);
    free(h_OG);
    cudaFree(d_I);
    cudaFree(d_O);
    
    return 0;
    }
