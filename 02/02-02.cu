// GPU implementation of 3D tensor addition

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// 3D tensor addition kernel (a function that runs in the GPU)
__global__ void tensorAdd3D_kernel(const float* A, const float* B, float* C, int depth, int height, int width) 
    {
    int x_dim = blockIdx.x * blockDim.x + threadIdx.x;
    int y_dim = blockIdx.y * blockDim.y + threadIdx.y;
    int z_dim = blockIdx.z * blockDim.z + threadIdx.z;

    if (z_dim < depth && y_dim < height && x_dim < width) 
        { 
        int index = z_dim * (height * width) + y_dim * width + x_dim; 
        C[index] = A[index] + B[index];
        }
    }


int main()
    {
    int depth = 32, height = 128, width = 128;
    size_t numElements = (size_t)depth * height * width;
    size_t bytes = numElements * sizeof(float);

    // Allocate and initialize host (CPU) memory
    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes);

    for (size_t i = 0; i < numElements; ++i) 
        {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
        }

    // Declare and allocate device (GPU) memory
    float *d_A = NULL, *d_B = NULL, *d_C = NULL;
    cudaMalloc((void**)&d_A, bytes);
    cudaMalloc((void**)&d_B, bytes);
    cudaMalloc((void**)&d_C, bytes);

    // Copy input tensors from host to device
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    // Launch the 3D kernel
    dim3 threadsPerBlock(8, 8, 8);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x, (height + threadsPerBlock.y - 1) / threadsPerBlock.y, (depth + threadsPerBlock.z - 1) / threadsPerBlock.z);
    tensorAdd3D_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, depth, height, width);    

    // Copy result back from device to host
    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    // Verification (1.0f + 2.0f = 3.0f)
    printf("C[0] = %.1f, C[last] = %.1f\n", h_C[0], h_C[numElements - 1]);

    // Free device and host memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
    }


