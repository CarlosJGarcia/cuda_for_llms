#pragma once
#include <stdbool.h>

// Shared utility functions for the CUDA example applications.
// Include this header in any .cu file that needs common helpers.


// ---------------------------------------------------------------------------
// 1D array comparison
// Used by: 03-01.cu (vector addition)
// ---------------------------------------------------------------------------
// Compares two arrays and returns true or false if they are equal or not
// If unequal, writes the first mismatching index into *bad_idx
bool are_arrays_equal_1d(const float *a, const float *b, int top, int *bad_idx)
    {
    *bad_idx = -1;        // Default value. If there is a mismatch in the first index, bad_idx will be 0
    bool is_equal = true; // As nvcc compiles .cu as C++, there is no need for #include <stdbool.h>
    
    for (int n = 0 ; n < top ; ++n)
        if (a[n] != b[n])          // Fine for addition but Epsilon tolerance (fabsf(a[n] - b[n]) > 1e-5f) needs to be used for operations like dot product (producto escalar)
            {
            *bad_idx = n;
            is_equal = false;
            break;
            }

    return is_equal;
    }


// ---------------------------------------------------------------------------
// 2D array comparison (row-major layout)
// Used by: 03-02.cu (matrix addition) and 03-03.cu (matrix transposition)
// ---------------------------------------------------------------------------
// Compares two arrays 2D and returns true or false if they are equal or not
// If unequal, writes the first mismatching index into *bad_idx
bool are_arrays_equal_2d(const float *a, const float *b, int num_rows, int num_cols, int *bad_idx)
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
