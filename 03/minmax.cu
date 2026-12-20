// 03-07: Min-Max Normalization on GPU

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include "utils.h"


#define SERIES_LENGTH 5

__device__ float minmax_func(float X, float Xmin, float Xmax)
{
    return (X - Xmin) / (Xmax - Xmin);
}

// ---------------------------------------------------------------------------
// Kernel: each thread normalizes one element of the series in-place
// ---------------------------------------------------------------------------
__global__ void minmax_normalize_kernel(float* series, float Xmin, float Xmax, int num_elements)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < num_elements)
    {
        // Replace the value with its min-max normalized counterpart
        series[index] = minmax_func(series[index], Xmin, Xmax);
    }
}

// ---------------------------------------------------------------------------
// Host helper: prints an array of floats
// ---------------------------------------------------------------------------
void print_array(const char* label, const float* arr, int n)
{
    printf("%s= [", label);
    for (int i = 0; i < n; ++i)
    {
        if (i > 0) printf(", ");
        printf("%5.3f", arr[i]);
    }
    printf("]\n");
}

// ---------------------------------------------------------------------------
// Host helper: finds min and max values in an array
// ---------------------------------------------------------------------------
void find_min_max(const float* arr, int n, float* out_min, float* out_max)
{
    *out_min = arr[0];
    *out_max = arr[0];
    for (int i = 1; i < n; ++i)
    {
        if (arr[i] < *out_min) *out_min = arr[i];
        if (arr[i] > *out_max) *out_max = arr[i];
    }
}

// ---------------------------------------------------------------------------
// Host helper: generates random float values in [0, 10)
// ---------------------------------------------------------------------------
void generate_random(float* arr, int n, unsigned seed)
{
    srand(seed);
    for (int i = 0; i < n; ++i)
    {
        arr[i] = (float)(rand() % 100) / 10.0f;   // random in [0.0, 9.9]
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main()
{
    const char *ANSI_red    = "\033[91m";
    const char *ANSI_reset  = "\033[0m";
    const char *ANSI_yellow = "\033[93m";
    const char *ANSI_green  = "\033[92m";

    printf("\n%sMin-Max Normalization on GPU%s\n\n", ANSI_yellow, ANSI_reset);

    // -------------------------------------------------------------------
    // Host data
    // -------------------------------------------------------------------
    const int num_elements = 8;                   // series has 8 values
    size_t bytes = num_elements * sizeof(float);  // total bytes per array

    float h_original[num_elements];               // copy of the original series
    float h_normalized[num_elements];             // min-max normalized series (host-side)
    float h_copy[num_elements];                   // temporary copy for printing

    // 1. Generate 8 random values
    generate_random(h_original, num_elements, 42);

    // 2. Print the original series
    printf("%s2. Original series on Host%s\n", ANSI_yellow, ANSI_reset);
    print_array("  original", h_original, num_elements);

    // 3. Find Xmin and Xmax on the host
    float Xmin, Xmax;
    find_min_max(h_original, num_elements, &Xmin, &Xmax);

    printf("\n%s3. Min-Max parameters (Host side)%s\n", ANSI_yellow, ANSI_reset);
    printf("    Xmin = %.3f\n", Xmin);
    printf("    Xmax = %.3f\n", Xmax);

    // 4. Copy the original series to host-side copy and to device memory
    memcpy(h_copy, h_original, bytes);

    float *d_original, *d_normalized;
    cudaMalloc((void**)&d_original, bytes);
    cudaMalloc((void**)&d_normalized, bytes);

    cudaMemcpy(d_original, h_original, bytes, cudaMemcpyHostToDevice);

    // 5. Launch the normalization kernel on the GPU
    printf("\n%s5. Run min-max normalization on GPU%s\n", ANSI_yellow, ANSI_reset);
    int threads_per_block = 256;
    int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

    minmax_normalize_kernel<<<num_blocks, threads_per_block>>>(
        d_normalized, Xmin, Xmax, num_elements);

    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("%sCUDA Kernel Error: %s%s\n", ANSI_red, cudaGetErrorString(err), ANSI_reset);
        return 1;
    }

    // Also wait for completion and propagate any execution errors
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
    {
        printf("%sCUDA Execution Error: %s%s\n", ANSI_red, cudaGetErrorString(err), ANSI_reset);
        return 1;
    }

    // 6. Copy the normalized series back to the host
    printf("\n%s6. Copy normalized results from Device to Host%s\n", ANSI_yellow, ANSI_reset);
    cudaMemcpy(h_normalized, d_normalized, bytes, cudaMemcpyDeviceToHost);

    // 7. Print the normalized series
    printf("\n%s7. Normalized series on Host%s\n", ANSI_yellow, ANSI_reset);
    print_array("  normalized", h_normalized, num_elements);

    // 8. Verification: every value should be in [0, 1]
    printf("\n%s8. Verification%s\n", ANSI_yellow, ANSI_reset);
    bool all_ok = true;
    for (int i = 0; i < num_elements; ++i)
    {
        if (h_normalized[i] < -1e-6f || h_normalized[i] > 1.0f + 1e-6f)
        {
            printf("%s  Index %d: value %.3f is out of range [0, 1]%s\n",
                   ANSI_red, i, h_normalized[i], ANSI_reset);
            all_ok = false;
        }
    }
    if (all_ok)
        printf("%s  All values are in the valid range [0, 1].%s\n", ANSI_green, ANSI_reset);

    // 9. Free memory
    printf("\n%s9. Free Host and Device memory%s\n\n", ANSI_yellow, ANSI_reset);
    cudaFree(d_original);
    cudaFree(d_normalized);

    printf("Done.\n\n");
    return 0;
}
