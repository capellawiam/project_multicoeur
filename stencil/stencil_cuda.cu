#include <starpu.h>
#include <starpu_cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

extern "C" void stencil_count_cuda(void);

__global__ void stencil_kernel(
    const float *top,
    const float *center,
    const float *bottom,
    float *dst,
    int width,
    int rows,
    int top_rows
)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x >= width)
    {
        return;
    }

    const float coefs[9] =
    {
        0.25f / 3.0f, 0.50f / 3.0f, 0.25f / 3.0f,
        0.50f / 3.0f, -1.0f,        0.50f / 3.0f,
        0.25f / 3.0f, 0.50f / 3.0f, 0.25f / 3.0f
    };

    for (
        size_t y = (size_t)blockIdx.y * blockDim.y + threadIdx.y;
        y < (size_t)rows;
        y += (size_t)blockDim.y * gridDim.y
    )
    {
        size_t index = y * width + x;

        if (x == 0 || x == width - 1)
        {
            dst[index] = center[index];
            continue;
        }

        const float *lines[3];

        lines[0] = y == 0
            ? top + (size_t)(top_rows - 1) * width
            : center + (y - 1) * width;

        lines[1] = center + y * width;

        lines[2] = y == (size_t)(rows - 1)
            ? bottom
            : center + (y + 1) * width;

        float value = center[index];

        #pragma unroll
        for (int sx = 0; sx < 3; sx++)
        {
            #pragma unroll
            for (int sy = 0; sy < 3; sy++)
            {
                float product = __fmul_rn(
                    lines[sy][x + sx - 1],
                    coefs[sy * 3 + sx]
                );

                value = __fadd_rn(value, product);
            }
        }

        dst[index] = value;
    }
}

extern "C" void stencil_cuda(void *buffers[], void *cl_arg)
{
    int width;

    starpu_codelet_unpack_args(cl_arg, &width);

    const float *top =
        (const float *)STARPU_VECTOR_GET_PTR(buffers[0]);

    const float *center =
        (const float *)STARPU_VECTOR_GET_PTR(buffers[1]);

    const float *bottom =
        (const float *)STARPU_VECTOR_GET_PTR(buffers[2]);

    float *dst =
        (float *)STARPU_VECTOR_GET_PTR(buffers[3]);

    int rows =
        STARPU_VECTOR_GET_NX(buffers[1]) / width;

    int top_rows =
        STARPU_VECTOR_GET_NX(buffers[0]) / width;

    dim3 threads(32, 8);

    unsigned int grid_x =
        ((unsigned int)width + threads.x - 1) / threads.x;

    unsigned int grid_y =
        ((unsigned int)rows + threads.y - 1) / threads.y;

    if (grid_y > 65535)
    {
        grid_y = 65535;
    }

    dim3 blocks(grid_x, grid_y);

    cudaStream_t stream = starpu_cuda_get_local_stream();

    stencil_kernel<<<blocks, threads, 0, stream>>>(
        top,
        center,
        bottom,
        dst,
        width,
        rows,
        top_rows
    );

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        fprintf(stderr, "%s\n", cudaGetErrorString(error));
        abort();
    }

    stencil_count_cuda();
}
