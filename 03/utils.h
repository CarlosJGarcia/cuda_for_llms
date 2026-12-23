// Shared utility functions for the CUDA example applications.
// Include this header (.h) in any .cu file that needs common helpers.

#pragma once
#include <stdbool.h>


// Equivalent to numpy.isclose(a, b) with fixed tolerances
// Otherwise we get many cases in which the CPU calculates 322.861969 and the GPU 322.862000, different numbers by 0.000031
bool isclose(float a, float b)
    {
    float RTOL = 1e-5f;
    float ATOL = 1e-6f;

    if (isnan(a) || isnan(b)) return false;
    if (isinf(a) || isinf(b)) return a == b;
    return fabsf(a - b) <= (ATOL + RTOL * fabsf(b));
    }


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
        // Instead of (a[n] != b[n]) I use !isclose(a[n], b[bn])
        // != is fine for addition
        // But for operations like dot product (producto escalar) we need Epsilon tolerance (fabsf(a[n] - b[n]) > 1e-5f)
        if (!isclose(a[n],b[n]))          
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
            // Instead of (a[n] != b[n]) I use !isclose(a[n], b[bn])
            // != is fine for addition
            // But for operations like dot product (producto escalar) we need Epsilon tolerance (fabsf(a[n] - b[n]) > 1e-5f)
            if (!isclose(a[idx],b[idx]))   
                {
                *bad_idx = idx;
                is_equal = false;
                return is_equal;          // Break won't exit the for/for nesting so return here is the only option that avoids complexity
                }
            } // n
        } // m
    
    return is_equal;
    }


// Displays a 2D Matrix
void display2d(float *h_ptr, int rows, int cols, const char* text, const char* name)
    {
    int hd_idx = 0;
    printf("RAM (%s)\n", text);
    printf("%s = [\n", name);
    for (int m = 0; m < rows; ++m)
        {    
        printf("[");
        for (int n = 0; n < cols; ++n)
            {
            hd_idx = (cols * m) + n;
            printf("%f, ", h_ptr[hd_idx]);
            } // n
            printf("],\n");    
        } // m
        printf("]\n\n");        
    return;    
    }

    
// Populates an array and prints the corresponding 2D Matrix
void initialize2d(float *h_ptr, int rows, int cols, bool display)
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
    if (display) 
        display2d(h_ptr, rows, cols, "initialized", "A");
    return;    
    }