#include <stdio.h>

int main() 
    {
    printf("\nThe size of a float is %d bytes\n\n", (int)sizeof(float));  // Convert to int because sizeof() returns an unsigned int and %d expects an int

    return 0;
    }