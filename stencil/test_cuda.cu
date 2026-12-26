#include <stdio.h>
#include <cuda_runtime.h>

__global__ void test()
{
    printf("CUDA fonctionne\n");
}

int main()
{
    test<<<1, 1>>>();

    cudaError_t error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        fprintf(stderr, "%s\n", cudaGetErrorString(error));
        return 1;
    }

    return 0;
}

