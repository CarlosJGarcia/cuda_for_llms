// CPU implementation of 3D tensor addition

#include <stdio.h>
#include <stdlib.h>

// 3D tensor addition
void tensorAdd3D_cpu(const float* A, const float* B, float* C, int depth, int height, int width)
    {
    for (int d = 0; d < depth; ++d) 
        { 
        for (int h = 0; h < height; ++h)
            {
            for (int w = 0; w < width; ++w) 
                {
                int index = d * (height * width) + h * width + w;
                C[index] = A[index] + B[index]; 
                }
            }
        }
    }


// Defines the function tensorAdd3D_cpu() with these parameters:
// A and B: Pointers to data (contiguous blocks of memory) of float type, but only for reading data
// C: Pointer to data of float type, with possibility of writing
// depth, height and width: integers

int main(void)
    {
    // Create a small 3D tensor: 2 x 3 x 4 = 24 elements total
    int depth = 2, height = 3, width = 4;
    int size = depth * height * width;

    const char *ANSI_yellow = "\033[93m";
    const char *ANSI_reset = "\033[0m";

    printf("\n%sTensor size: %d x %d x %d = %d elements%s\n\n", ANSI_yellow, depth, height, width, size, ANSI_reset);

    // Allocate host memory
    float *A = (float*)malloc(size * sizeof(float));
    float *B = (float*)malloc(size * sizeof(float));
    float *C = (float*)malloc(size * sizeof(float));

    // Fill tensors with simple known values
    for (int i = 0; i < size; ++i)
        {
        A[i] = (float)i;
        B[i] = (float)(i + 1);
        C[i] = 0.0f;
        }

    // Call tensorAdd3D_cpu
    printf("%sCalling tensorAdd3D_cpu(A, B, C)%s\n\n", ANSI_yellow, ANSI_reset);
    tensorAdd3D_cpu(A, B, C, depth, height, width);

    // Print first slice (depth=0)
    printf("First slice (d=0):\n");
    for (int h = 0; h < height; ++h)
        {
        for (int w = 0; w < width; ++w)
            {
            int index = h * width + w;
            printf("  C[%d] = A[%d] + B[%d] = %.1f + %.1f = %.1f\n",
                   index, index, index, A[index], B[index], C[index]);
            }
        }

    // Verify all elements
    int ok = 1;
    for (int i = 0; i < size; ++i)
        {
        if (C[i] != A[i] + B[i])
            {
            ok = 0;
            printf("MISMATCH at %d: C[%d]=%.1f expected=%.1f\n", i, i, C[i], A[i] + B[i]);
            }
        }

    printf("\n%sResult: %s%s\n\n", ANSI_yellow, ok ? "PASS" : "FAIL", ANSI_reset);

    free(A); free(B); free(C);
    return 0;
    }
