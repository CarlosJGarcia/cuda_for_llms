# include <stdio.h>

int main()
    {
    int n = 1;
    printf("\nn = %d\n", n);
    printf("n++ = %d\n", n++);    // n++ hace una copia, devuelve el valor y luego incrementa
    printf("n = %d\n\n", n);

    n = 1;
    printf("n = %d\n", n);
    printf("++n = %d\n\n", ++n);    // ++n primero incrementa y luego devuelve el valor
    }