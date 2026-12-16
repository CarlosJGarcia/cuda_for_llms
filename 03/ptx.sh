# ./ptx filename - generates filename.ptx from the CUDA kernel in filename.cu
#!/usr/bin/env bash

if [ -z "$1" ]; then
    echo "Usage: ./ptx <filename>"
    exit 1
fi

clear
nvcc -arch=native -ptx $1.cu -o $1.ptx
