// 2D matrix addition

#include <cstdio>

// CPU implementation of 2D matrix addition
void matrixAdd_cpu(const float* A, const float* B, float* C, int num_rows, int num_cols) 
    {
    // Nested loops iterate over all matrix elements.
    for (int row = 0; row < num_rows; ++row)
        { 
        for (int col = 0; col < num_cols; ++col) 
            {
            // Converts 2D coordinates to a 1D memory index (row-major layout)
            int index = row * num_cols + col; 
            
            // Performs element-wise addition
            C[index] = A[index] + B[index];
            printf("Running thread %d (%d, %d)\n", index, row, col);        
            }
        }
    return;
    }


// Naive CUDA kernel for 2D matrix addition    
__global__ void matrixAdd_kernel(const float* A, const float* B, float* C, int num_rows, int num_cols) 
    {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;     // Calculates the thread’s global row index    
    int column = blockIdx.x * blockDim.x + threadIdx.x;  // Calculates the thread’s global column index 
    
    // A boundary check ensures that threads outside the matrix dimensions do not work. This is critical when matrix dimensions are not perfectly divisible by the block dimensions.
    if (row < num_rows && column < num_cols) 
        { 
        // Flattens the 2D (row, column) coordinate into a 1D memory index to access the data, which is stored linearly    
        int index = row * num_cols + column;
        
        C[index] = A[index] + B[index];
        }
    
    return;
    }


// Compares two arrays 2D and returns true or false if they are equal or not
// If unequal, writes the first mismatching index into *bad_idx
bool are_arrays_equal(const float *a, const float *b, int num_rows, int num_cols, int *bad_idx)
    {
    int idx = 0;
    *bad_idx = -1;                         // Default value. If there is a mismatch in the first index, bad_idx will be 0
    bool is_equal = true;                  // As nvcc compiles .cu as C++, there is no need for #include <stdbool.h>
    
    for (int m = 0; m < num_rows; ++m)
        {    
        for (int n = 0; n < num_cols; ++n)
            {
            idx = (num_cols * m) + n;    
            if (a[idx] != b[idx])          // Fine for addition but Epsilon tolerance (fabsf(a[idx] - b[idx]) > 1e-5f) needs to be used for operations like dot product (producto escalar)
                {
                *bad_idx = idx;
                is_equal = false;
                return is_equal;          // Break won't exit the for/for nesting so return here is the only option that avoids complexity
                }
            } // n
        } // m
    
    return is_equal;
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


int main()
    {
    // 1. Allocate Host memory (RAM, malloc) 
    
    // Number of items on each matrix
    // int num_cols = 500;
    // int num_rows = 1000;
    int num_cols = 2;
    int num_rows = 3;
    

    // Number of bytes needed for each matrix with dimension (num_rows x num_cols). Items are of type float. size_t = unsigned int 
    // Could be int num_elements = num_rows * num_cols, but size_t num_elements = static_cast<size_t>(num_rows) * num_cols; supports large numbers (millions)
    size_t num_elements = static_cast<size_t>(num_rows) * num_cols; 
    size_t bytes = num_elements * sizeof(float);                    

    // Define a 2D block with 16 × 16 = 256 threads
    // dim3 is a struct (x, y, z) where x, y and z are unsigned int
    dim3 threadsPerBlock(16, 16);  // This is (16, 16, 1)

    // Calculate the blocks needed using ceiling division to cover all matrix elements
    dim3 blocksPerGrid((num_cols + threadsPerBlock.x - 1) / threadsPerBlock.x, (num_rows + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
    const char *ANSI_red    = "\033[91m";
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";

    printf("\n%s2D matrix addition CUDA%s\n\n", ANSI_yellow, ANSI_reset);
    printf("%s1. Allocate Host memory (RAM)%s\n", ANSI_yellow, ANSI_reset);
    printf("Matrix dimensions: (%u x %u)\n", num_rows, num_cols);
    printf("Matrix num_elements: %zu\n", num_elements);
    printf("Matrix array size %zu bytes\n", bytes);
    printf("threadsPerBlock: (%u, %u, %u)\n", threadsPerBlock.x, threadsPerBlock.y, threadsPerBlock.z);    
    printf("blocksPerGrid: (%u, %u, %u)\n", blocksPerGrid.x, blocksPerGrid.y, blocksPerGrid.z);    
       
    float *h_A = static_cast<float*>(malloc(bytes));
    float *h_B = static_cast<float*>(malloc(bytes));
    float *h_C = static_cast<float*>(malloc(bytes));
    float *h_D = static_cast<float*>(malloc(bytes));


    // 2. Initialize data on the Host
    // A (m x n) num_rows x num_cols
    printf("\n%s2. Initialize data on the Host%s\n", ANSI_yellow, ANSI_reset);
    
    int hd_idx = 0;
    float a_value = 0, b_value = 0;
    
    for (int m = 0; m < num_rows; ++m)
        {
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            a_value = (float)((n + m + 1) + ((n + 2) * 2.1));
            b_value = powf((float)(m + 2), (float)(n + 2));

            h_A[hd_idx] = a_value;
            h_B[hd_idx] = b_value;

            //printf("%d, %d (%d -> %f, %f)\n", m, n, hd_idx, a_value, b_value);
            } // n
        } // m

    printf("RAM (initialized)\n");
    printf("A = [\n");
    for (int m = 0; m < num_rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            printf("%f, ", h_A[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n\n");    
    
    printf("RAM (initialized)\n");
    printf("B = [\n");
    for (int m = 0; m < num_rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            printf("%f, ", h_B[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n");    
    
 
    // 3. Allocate Device  memory (VRAM, cudaMalloc)
    printf("\n%s3. Allocate Device memory (VRAM)%s\n", ANSI_yellow, ANSI_reset);
    float *d_A, *d_B, *d_C;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_B, bytes);
    cudaMalloc((void**)&d_C, bytes);


    // 4. Copy data from Host to Device (cudaMemcpy cudaMemcpyHostToDevice)
    printf("\n%s4. Copy data from Host to Device%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);


    // 5.1. Launch the CPU version of the kernel on the Host
    // This loop is the CPU equivalent of the m x n threads, but sequential instead of parallel
    printf("\n%s5.1. Launch the CPU version of the kernel on the Host%s\n", ANSI_yellow, ANSI_reset);
    matrixAdd_cpu(h_A, h_B, h_D, num_rows, num_cols); 
    /*
    for (int m = 0; m < num_rows; ++m)
        {
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            
            printf("Running thread %d (%d, %d)\n", hd_idx, m, n);
            } // n
        } // m
    */

    /*
    for (i = 0; i < n; ++i)
        vectorAdd_cpu(h_a, h_b, h_d, i);    
    */    



    // 5.2. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    printf("\n%s5.2. Run the kernel in the Device (GPU), %d threads in parallel.%s\n", ANSI_yellow, (num_rows * num_cols), ANSI_reset);
    
    // Launch the kernel with a 2D grid and block configuration
    matrixAdd_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, num_rows, num_cols);

    
     // 6. Copy results from Device to Host (cudaMemcpy)
    printf("\n%s6. Copy results from Device to Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    printf("RAM (GPU compute)\n");
    printf("C = [\n");
    for (int m = 0; m < num_rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            printf("%f, ", h_C[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n\n");    
    
    printf("RAM (CPU compute)\n");
    printf("D = [\n");
    for (int m = 0; m < num_rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < num_cols; ++n)
            {
            hd_idx = (2 * m) + n;
            printf("%f, ", h_D[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n\n");    

    // Verification
    int bad_index = -1;
    printf("%sComparison result: %s", ANSI_yellow, ANSI_reset);
    if (are_arrays_equal(h_D, h_C, num_rows, num_cols, &bad_index))
        printf("All elements are correct.\n");
        else
            printf("%sError at index %d. Expected(CPU) %f, got(GPU) %f%s\n", ANSI_red, bad_index, h_D[bad_index], h_C[bad_index], ANSI_reset);


    // 7. Free all memory (free, cudaFree)
    printf("\n%s7. Free Host and Device memory (RAM and VRAM)%s\n\n", ANSI_yellow, ANSI_reset);
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_D);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;    
    }