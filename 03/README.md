# Chapter 03 Tracker

| File | Description | Notes |
|---------|----------|-------|
| 03-01.cu | 1D vector addition | The CUDA hello, world |
| 03-02.cu | 2D matrix addition | |
| 03-03.cu | 2D matrix transposition | |
| 03-04.cu | 2D Matrix Multiplication | GEMM |
| 03-05.cu | 2D matrix normalization | Softmax |
| 03-06.cu | 1D vector Convolution | |
| 03-07.cu | 2D matrix Convolution | CNN |
| 03-08.cu | 2D matrix Max pooling | CNN |
| minmax.cu | 1D vector minmax normalization | |
| softmax.cu | 1D vector softmax normalization | |
| utils.h | Shared utility functions | |
| ptx.sh | Generates a .ptx from the CUDA kernel in a .cu | PTX is the ASM of CUDA and compiles to .cubin |
| run_test.sh | Compiles, runs and tests all .cu files in this folder | |


---
### The naive kernels

| Section | | Description | Usage | File |
|---------|-|-------------|-------|------|
| 3.1.2 | Kernel 1 | Transpose | | 03-03.cu |
| 3.2.1 | Kernel 2 | Matrix Multiplication (GEMM) | NN training and inference | 03-04.cu |
| 3.2.2 | Kernel 3 | Softmax | | 03-05.cu |
| 3.3.1 | Kernel 4 | 1D Convolution | Time series, sequences and signals | 03-06.cu |
| 3.3.2 | Kernel 5 | 2D Convolution | Computer vision, feature detection | 03-07.cu |
| 3.3.3 | Kernel 6 | 2D Max pooling | Computer vision, reduce spatial dimensions (height and width) | 03-08.cu | 


---
### Notes

- H2D -> Kernel -> D2H:

    1. Allocate memory on Host (RAM, malloc)
    2. Initialize data on the Host
    3. Allocate memory on the Device (VRAM, cudaMalloc)
    4. Copy data from Host to Device (RAM -> VRAM, cudaMemcpy cudaMemcpyHostToDevice)
    5. Launch the kernel on the Device (kernel<<<1, n>>>(params))
    6. Copy results from Device to Host (VRAM -> RAM, cudaMemcpy cudaMemcpyDeviceToHost)
    7. Free all memory (free, cudaFree)


- Kernel development:

    1. Implement on CPU
    2. Implement on GPU
    3. Verify


- Normalization

Normalization: Modify the values in a dataset so they are in a common scale (ofen a range), allowing to be compared fairly
Min-Max normalization: Rescales all values linearly to the [0, 1] range, keeping their exact relative distances
Softmax normalization: Transforms all values into probabilities in the (0, 1) range so that their sum is 1. Does not keep their linear distances.

Normalization is used in statistics and machine learning when working with values on different scales. For example age [0, 100] and salary [0, 10,000,000]. 
Usually we normalize both datasets to a standard scale like [0, 1].


- Convolution

Convolution is used in CNN (Convolutional Neural Networks) to detect features (edges, corners and textures) in images