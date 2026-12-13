// Scope test
#include <cstdio>

// Host-side parameters. Can be used within any function: main() or normalizeImageBatch()
const char *ANSI_reset = "\033[0m";
const char *ANSI_yellow = "\033[93m";
const char *MODEL_NAME = "openai-community/gpt2-xl";
int batch_size = 64, channels = 3, height = 128, width = 128;


void normalizeImageBatch(float input, float output, float mean, float std, int batch_size, int channels, int height, int width)
    {
    printf("\n%snormalizeImageBatch()%s\n", ANSI_yellow, ANSI_reset);
    printf("Model name: %s\n", MODEL_NAME);        
    printf("Input: %f\n", input);
    printf("Output: %f\n", output);
    printf("Mean: %f\n", mean);
    printf("Std: %f\n", std);
    printf("Batch size: %d\n", batch_size);    
    printf("Channels: %d\n", channels);    
    printf("Height: %d\n", height);    
    printf("Width: %d\n", height);    
    
    return;
    }


int main()
    {
    normalizeImageBatch(0, 0, 0, 0, 0, 0, 0, 0);
    
    printf("\n%sMain%s\n", ANSI_yellow, ANSI_reset);
    printf("Model name: %s\n", MODEL_NAME);
    printf("Batch size: %d\n", batch_size);    
    printf("Channels: %d\n", channels);    
    printf("Height: %d\n", height);    
    printf("Width: %d\n\n", width);
    
    return 0;    
    }