// 2D matrix convolution
#include <cstdio>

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


int main(void)
    {
    printf("\nTodo bien\n\n");
    return 0;
    }

