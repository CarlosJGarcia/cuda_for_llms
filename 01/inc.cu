#include <cstdio>

int main()
    {
    int n = 1;
    printf("\nn = %d\n", n);
    printf("n++ = %d\n", n++);    // n++ makes a copy, returns the value of the copy and then increments
    printf("n = %d\n\n", n);

    n = 1;
    printf("n = %d\n", n);
    printf("++n = %d\n\n", ++n);    // ++n first increments and then returns the value
    
    return 0;
    }