# Chapter 03 Tracker

| File | Description | Notes |
|---------|----------|-------|
| 03-01.cu | 1D vector addition | The CUDA hello, world |
| 03-02.cu | 2D matrix addition | |
| 03-03.cu | 2D matrix transposition | |
| 03-04.cu | 2D matrix multiplication | GEMM |
| 03-05.cu | 2D matrix normalization | Softmax |
| utils.h | Shared utility functions | |
| ptx.sh | Generates a .ptx from the CUDA kernel in a .cu | PTX is the ASM of CUDA and compiles to .cubin |
| run_test.sh | Compiles, runs and tests all .cu files in this folder | |


---
### The naive kernels

| Section | | Description | Usage | File |
|---------|-|-------------|-------|------|
| 3.1.2 | Kernel 1 | Transpose | | 03-03.cu |
| 3.2.1 | Kernel 2 | GEMM | | |
| 3.2.2 | Kernel 3 | Softmax | | |
| 3.3.1 | Kernel 4 | 1D Convolution | Signals and sequences | |
| 3.3.2 | Kernel 5 | 2D Convolution | Computer vision| |
| 3.3.3 | Kernel 6 | 2D Max pooling | Feature detection | | 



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



