#include <immintrin.h>

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <starpu.h>
#include <stdint.h>

#define ELEMENT_TYPE float

#define DEFAULT_MESH_WIDTH 2000
#define DEFAULT_MESH_HEIGHT 1000
#define DEFAULT_NB_ITERATIONS 100
#define DEFAULT_NB_REPEAT 10

#define STENCIL_WIDTH 3
#define STENCIL_HEIGHT 3

#define TOP_BOUNDARY_VALUE 10
#define BOTTOM_BOUNDARY_VALUE 5
#define LEFT_BOUNDARY_VALUE -10
#define RIGHT_BOUNDARY_VALUE -5

#define MAX_DISPLAY_COLUMNS 20
#define MAX_DISPLAY_LINES 100


#define EPSILON 1e-3

static const ELEMENT_TYPE stencil_coefs[STENCIL_HEIGHT * STENCIL_WIDTH] =
    {
        0.25 / 3,  0.50 / 3, 0.25 / 3,
        0.50 / 3, -1.00,     0.50 / 3,
        0.25 / 3,  0.50 / 3, 0.25 / 3};

enum e_initial_mesh_type
{
        initial_mesh_zero = 1,
        initial_mesh_random = 2
};

struct s_settings
{
        int mesh_width;
        int mesh_height;
        enum e_initial_mesh_type initial_mesh_type;
        int nb_iterations;
        int nb_repeat;
        int enable_output;
        int enable_verbose;
};

#define PRINT_ERROR(MSG)                                                    \
        do                                                                  \
        {                                                                   \
                fprintf(stderr, "%s:%d - %s\n", __FILE__, __LINE__, (MSG)); \
                exit(EXIT_FAILURE);                                         \
        } while (0)

#define IO_CHECK(OP, RET)                   \
        do                                  \
        {                                   \
                if ((RET) < 0)              \
                {                           \
                        perror((OP));       \
                        exit(EXIT_FAILURE); \
                }                           \
        } while (0)

#ifndef NB_BLOCKS
#define NB_BLOCKS 48
#endif

static void stencil_cpu(void *buffers[], void *cl_arg)
{
    int width;

    starpu_codelet_unpack_args(cl_arg, &width);

    const ELEMENT_TYPE *top =
        (const ELEMENT_TYPE *)STARPU_VECTOR_GET_PTR(buffers[0]);

    const ELEMENT_TYPE *center =
        (const ELEMENT_TYPE *)STARPU_VECTOR_GET_PTR(buffers[1]);

    const ELEMENT_TYPE *bottom =
        (const ELEMENT_TYPE *)STARPU_VECTOR_GET_PTR(buffers[2]);

    ELEMENT_TYPE *dst =
        (ELEMENT_TYPE *)STARPU_VECTOR_GET_PTR(buffers[3]);

    int rows = STARPU_VECTOR_GET_NX(buffers[1]) / width;
    int top_rows = STARPU_VECTOR_GET_NX(buffers[0]) / width;

    for (int y = 0; y < rows; y++)
    {
        const ELEMENT_TYPE *lines[3];

        lines[0] = y == 0
            ? top + (top_rows - 1) * width
            : center + (y - 1) * width;

        lines[1] = center + y * width;

        lines[2] = y == rows - 1
            ? bottom
            : center + (y + 1) * width;

        dst[y * width] = center[y * width];

        for (int x = 1; x < width - 1; x++)
        {
            ELEMENT_TYPE value = center[y * width + x];

            for (int sx = 0; sx < STENCIL_WIDTH; sx++)
            {
                for (int sy = 0; sy < STENCIL_HEIGHT; sy++)
                {
                    value += lines[sy][x + sx - 1]
                        * stencil_coefs[sy * STENCIL_WIDTH + sx];
                }
            }

            dst[y * width + x] = value;
        }

        dst[y * width + width - 1] =
            center[y * width + width - 1];
    }
}

static struct starpu_codelet stencil_cl =
{
    .where = STARPU_CPU,
    .cpu_funcs = {stencil_cpu},
    .nbuffers = 4,
    .modes = {STARPU_R, STARPU_R, STARPU_R, STARPU_W},
    .name = "stencil"
};


static void usage(void)
{
        fprintf(stderr, "usage: stencil [OPTIONS...]\n");
        fprintf(stderr, "    --mesh-width  MESH_WIDTH\n");
        fprintf(stderr, "    --mesh-height MESH_HEIGHT\n");
        fprintf(stderr, "    --initial-mesh <zero|random>\n");
        fprintf(stderr, "    --nb-iterations NB_ITERATIONS\n");
        fprintf(stderr, "    --nb-repeat NB_REPEAT\n");
        fprintf(stderr, "    --output\n");
        fprintf(stderr, "    --verbose\n");
        fprintf(stderr, "\n");
        exit(EXIT_FAILURE);
}

static void init_settings(struct s_settings **pp_settings)
{
        assert(*pp_settings == NULL);
        struct s_settings *p_settings = calloc(1, sizeof(*p_settings));
        if (p_settings == NULL)
        {
                PRINT_ERROR("memory allocation failed");
        }
        p_settings->mesh_width = DEFAULT_MESH_WIDTH;
        p_settings->mesh_height = DEFAULT_MESH_HEIGHT;
        p_settings->initial_mesh_type = initial_mesh_zero;
        p_settings->nb_iterations = DEFAULT_NB_ITERATIONS;
        p_settings->nb_repeat = DEFAULT_NB_REPEAT;
        p_settings->enable_verbose = 0;
        p_settings->enable_output = 0;
        *pp_settings = p_settings;
}

static void parse_cmd_line(int argc, char *argv[], struct s_settings *p_settings)
{
        int i = 1;
        while (i < argc)
        {
                if (strcmp(argv[i], "--mesh-width") == 0)
                {
                        i++;
                        if (i >= argc)
                        {
                                usage();
                        }
                        int value = atoi(argv[i]);
                        if (value < STENCIL_WIDTH)
                        {
                                fprintf(stderr, "invalid MESH_WIDTH argument\n");
                                exit(EXIT_FAILURE);
                        }
                        p_settings->mesh_width = value;
                }
                else if (strcmp(argv[i], "--mesh-height") == 0)
                {
                        i++;
                        if (i >= argc)
                        {
                                usage();
                        }
                        int value = atoi(argv[i]);
                        if (value < STENCIL_HEIGHT)
                        {
                                fprintf(stderr, "invalid MESH_HEIGHT argument\n");
                                exit(EXIT_FAILURE);
                        }
                        p_settings->mesh_height = value;
                }
                else if (strcmp(argv[i], "--initial-mesh") == 0)
                {
                        i++;
                        if (i >= argc)
                        {
                                usage();
                        }
                        if (strcmp(argv[i], "zero") == 0)
                        {
                                p_settings->initial_mesh_type = initial_mesh_zero;
                        }
                        else if (strcmp(argv[i], "random") == 0)
                        {
                                p_settings->initial_mesh_type = initial_mesh_random;
                        }
                        else
                        {
                                fprintf(stderr, "invalid initial mesh type\n");
                                exit(EXIT_FAILURE);
                        }
                }
                else if (strcmp(argv[i], "--nb-iterations") == 0)
                {
                        i++;
                        if (i >= argc)
                        {
                                usage();
                        }
                        int value = atoi(argv[i]);
                        if (value < 1)
                        {
                                fprintf(stderr, "invalid NB_ITERATIONS argument\n");
                                exit(EXIT_FAILURE);
                        }
                        p_settings->nb_iterations = value;
                }
                else if (strcmp(argv[i], "--nb-repeat") == 0)
                {
                        i++;
                        if (i >= argc)
                        {
                                usage();
                        }
                        int value = atoi(argv[i]);
                        if (value < 1)
                        {
                                fprintf(stderr, "invalid NB_REPEAT argument\n");
                                exit(EXIT_FAILURE);
                        }
                        p_settings->nb_repeat = value;
                }
                else if (strcmp(argv[i], "--output") == 0)
                {
                        p_settings->enable_output = 1;
                }
                else if (strcmp(argv[i], "--verbose") == 0)
                {
                        p_settings->enable_verbose = 1;
                }
                else
                {
                        usage();
                }

                i++;
        }

        if (p_settings->enable_output)
        {
                p_settings->nb_repeat = 1;
                if (p_settings->nb_iterations > 100)
                {
                        p_settings->nb_iterations = 100;
                }
        }
}

static void delete_settings(struct s_settings **pp_settings)
{
        assert(*pp_settings != NULL);
        free(*pp_settings);
        pp_settings = NULL;
}

static void allocate_mesh(ELEMENT_TYPE **pp_mesh, struct s_settings *p_settings)
{
        assert(*pp_mesh == NULL);
        ELEMENT_TYPE *p_mesh = calloc(p_settings->mesh_width * p_settings->mesh_height, sizeof(*p_mesh));
        if (p_mesh == NULL)
        {
                PRINT_ERROR("memory allocation failed");
        }
        *pp_mesh = p_mesh;
}

static void delete_mesh(ELEMENT_TYPE **pp_mesh)
{
        assert(*pp_mesh != NULL);
        free(*pp_mesh);
        pp_mesh = NULL;
}

static void init_mesh_zero(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        const int margin_x = (STENCIL_WIDTH - 1) / 2;
        const int margin_y = (STENCIL_HEIGHT - 1) / 2;
        int x;
        int y;
        for (y = margin_y; y < p_settings->mesh_height - margin_y; y++)
        {
                for (x = margin_x; x < p_settings->mesh_width - margin_x; x++)
                {
                        p_mesh[y * p_settings->mesh_width + x] = 0;
                }
        }
}

static void init_mesh_random(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        const int margin_x = (STENCIL_WIDTH - 1) / 2;
        const int margin_y = (STENCIL_HEIGHT - 1) / 2;
        int x;
        int y;
        for (y = margin_y; y < p_settings->mesh_height - margin_y; y++)
        {
                for (x = margin_x; x < p_settings->mesh_width - margin_x; x++)
                {
                        ELEMENT_TYPE value = rand() / (ELEMENT_TYPE)RAND_MAX * 20 - 10;
                        p_mesh[y * p_settings->mesh_width + x] = value;
                }
        }
}
static void init_mesh_values(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        switch (p_settings->initial_mesh_type)
        {
        case initial_mesh_zero:
                init_mesh_zero(p_mesh, p_settings);
                break;

        case initial_mesh_random:
                init_mesh_random(p_mesh, p_settings);
                break;

        default:
                PRINT_ERROR("invalid initial mesh type");
        }
}

static void copy_mesh(ELEMENT_TYPE *p_dst_mesh, const ELEMENT_TYPE *p_src_mesh, struct s_settings *p_settings)
{
        memcpy(p_dst_mesh, p_src_mesh, p_settings->mesh_width * p_settings->mesh_height * sizeof(*p_dst_mesh));
}

static void apply_boundary_conditions(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        const int margin_x = (STENCIL_WIDTH - 1) / 2;
        const int margin_y = (STENCIL_HEIGHT - 1) / 2;
        int x;
        int y;

        for (x = 0; x < p_settings->mesh_width; x++)
        {
                for (y = 0; y < margin_y; y++)
                {
                        p_mesh[y * p_settings->mesh_width + x] = TOP_BOUNDARY_VALUE;
                        p_mesh[(p_settings->mesh_height - 1 - y) * p_settings->mesh_width + x] = BOTTOM_BOUNDARY_VALUE;
                }
        }

        for (y = margin_y; y < p_settings->mesh_height - margin_y; y++)
        {
                for (x = 0; x < margin_x; x++)
                {
                        p_mesh[y * p_settings->mesh_width + x] = LEFT_BOUNDARY_VALUE;
                        p_mesh[y * p_settings->mesh_width + (p_settings->mesh_width - 1 - x)] = RIGHT_BOUNDARY_VALUE;
                }
        }
}

static void print_settings_csv_header(void)
{
        printf("mesh_width,mesh_height,nb_iterations,nb_repeat");
}

static void print_settings_csv(struct s_settings *p_settings)
{
        printf("%d,%d,%d,%d", p_settings->mesh_width, p_settings->mesh_height, p_settings->nb_iterations, p_settings->nb_repeat);
}

static void print_results_csv_header(void)
{
        printf("rep,timing,check_status");
}

static void print_results_csv(int rep, double timing_in_seconds, int check_status)
{
        printf("%d,%le,%d", rep, timing_in_seconds, check_status);
}

static void print_csv_header(void)
{
        print_settings_csv_header();
        printf(",");
        print_results_csv_header();
        printf("\n");
}

static void print_mesh(const ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        int x;
        int y;

        printf("[\n");
        for (y = 0; y < p_settings->mesh_height; y++)
        {
                if (y >= MAX_DISPLAY_LINES)
                {
                        printf("...\n");
                        break;
                }
                printf("[%03d: ", y);
                for (x = 0; x < p_settings->mesh_width; x++)
                {
                        if (x >= MAX_DISPLAY_COLUMNS)
                        {
                                printf("...");
                                break;
                        }
                        printf(" %+8.2lf", p_mesh[y * p_settings->mesh_width + x]);
                }
                printf("]\n");
        }
        printf("]");
}

static void write_mesh_to_file(FILE *file, const ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        int x;
        int y;
        int ret;

        for (y = 0; y < p_settings->mesh_height; y++)
        {
                for (x = 0; x < p_settings->mesh_width; x++)
                {
                        if (x > 0)
                        {
                                ret = fprintf(file, ",");
                                IO_CHECK("fprintf", ret);
                        }

                        ret = fprintf(file, "%lf", p_mesh[y * p_settings->mesh_width + x]);
                        IO_CHECK("fprintf", ret);
                }

                ret = fprintf(file, "\n");
                IO_CHECK("fprintf", ret);
        }
}



static void seq_optimised_stencil_func(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        const int margin_x = (STENCIL_WIDTH - 1) / 2;
        const int margin_y = (STENCIL_HEIGHT - 1) / 2;
        int x;
        int y;

        ELEMENT_TYPE *p_temporary_mesh = malloc(p_settings->mesh_width * p_settings->mesh_height * sizeof(*p_mesh));
        if (p_temporary_mesh == NULL)
        {
                PRINT_ERROR("memory allocation failed");
        }

        for (y = margin_y; y < p_settings->mesh_height - margin_y; y++)
        {
                for (x = margin_x; x < p_settings->mesh_width - margin_x; x++)
                {
                        ELEMENT_TYPE value = p_mesh[y * p_settings->mesh_width + x];
                        int stencil_x, stencil_y;
                        for (stencil_x = 0; stencil_x < STENCIL_WIDTH; stencil_x++)
                        {
                                for (stencil_y = 0; stencil_y < STENCIL_HEIGHT; stencil_y++)
                                {
                                        value +=
                                            p_mesh[(y + stencil_y - margin_y) * p_settings->mesh_width + (x + stencil_x - margin_x)] * stencil_coefs[stencil_y * STENCIL_WIDTH + stencil_x];
                                }
                        }
                        p_temporary_mesh[y * p_settings->mesh_width + x] = value;
                }
        }

        for (y = margin_y; y < p_settings->mesh_height - margin_y; y++)
        {
                for (x = margin_x; x < p_settings->mesh_width - margin_x; x++)
                {
                        p_mesh[y * p_settings->mesh_width + x] = p_temporary_mesh[y * p_settings->mesh_width + x];
                }
        }

        free(p_temporary_mesh);
}



static void avx2_stencil_func(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
    const int width = p_settings->mesh_width;
    const int height = p_settings->mesh_height;
    const int margin_x = (STENCIL_WIDTH - 1) / 2;
    const int margin_y = (STENCIL_HEIGHT - 1) / 2;

    ELEMENT_TYPE *p_temporary_mesh = malloc(
        (size_t)width * height * sizeof(*p_mesh)
    );

    if (p_temporary_mesh == NULL)
    {
        PRINT_ERROR("memory allocation failed");
    }

    __m256 coefficients[STENCIL_WIDTH * STENCIL_HEIGHT];

    for (int i = 0; i < STENCIL_WIDTH * STENCIL_HEIGHT; i++)
    {
        coefficients[i] = _mm256_set1_ps(stencil_coefs[i]);
    }

    for (int y = margin_y; y < height - margin_y; y++)
    {
        int x = margin_x;

        for (; x <= width - margin_x - 8; x += 8)
        {
            __m256 value = _mm256_loadu_ps(&p_mesh[y * width + x]);

            for (int stencil_x = 0; stencil_x < STENCIL_WIDTH; stencil_x++)
            {
                for (int stencil_y = 0; stencil_y < STENCIL_HEIGHT; stencil_y++)
                {
                    int index = (y + stencil_y - margin_y) * width
                              + (x + stencil_x - margin_x);

                    __m256 neighbors = _mm256_loadu_ps(&p_mesh[index]);

                    __m256 coef = coefficients[
                        stencil_y * STENCIL_WIDTH + stencil_x
                    ];

                    value = _mm256_add_ps(
                        value,
                        _mm256_mul_ps(neighbors, coef)
                    );
                }
            }

            _mm256_storeu_ps(
                &p_temporary_mesh[y * width + x],
                value
            );
        }

        for (; x < width - margin_x; x++)
        {
            ELEMENT_TYPE value = p_mesh[y * width + x];

            for (int stencil_x = 0; stencil_x < STENCIL_WIDTH; stencil_x++)
            {
                for (int stencil_y = 0; stencil_y < STENCIL_HEIGHT; stencil_y++)
                {
                    value +=
                        p_mesh[(y + stencil_y - margin_y) * width
                               + (x + stencil_x - margin_x)]
                        * stencil_coefs[stencil_y * STENCIL_WIDTH + stencil_x];
                }
            }

            p_temporary_mesh[y * width + x] = value;
        }
    }

    for (int y = margin_y; y < height - margin_y; y++)
    {
        for (int x = margin_x; x < width - margin_x; x++)
        {
            p_mesh[y * width + x] = p_temporary_mesh[y * width + x];
        }
    }

    free(p_temporary_mesh);
}



static void run_seq(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        int i;
        for (i = 0; i < p_settings->nb_iterations; i++)
        {
                seq_optimised_stencil_func(p_mesh, p_settings);

                if (p_settings->enable_output)
                {
                        char filename[32];
                        snprintf(filename, 32, "run_mesh_%03d.csv", i);
                        FILE *file = fopen(filename, "w");
                        if (file == NULL)
                        {
                                perror("fopen");
                                exit(EXIT_FAILURE);
                        }
                        write_mesh_to_file(file, p_mesh, p_settings);
                        fclose(file);
                }

                if (p_settings->enable_verbose)
                {
                        printf("mesh after iteration %d\n", i);
                        print_mesh(p_mesh, p_settings);
                        printf("\n\n");
                }
        }
}



static void run_avx2(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
        int i;
        for (i = 0; i < p_settings->nb_iterations; i++)
        {
                avx2_stencil_func(p_mesh, p_settings);

                if (p_settings->enable_output)
                {
                        char filename[32];
                        snprintf(filename, 32, "run_mesh_%03d.csv", i);
                        FILE *file = fopen(filename, "w");
                        if (file == NULL)
                        {
                                perror("fopen");
                                exit(EXIT_FAILURE);
                        }
                        write_mesh_to_file(file, p_mesh, p_settings);
                        fclose(file);
                }

                if (p_settings->enable_verbose)
                {
                        printf("mesh after iteration %d\n", i);
                        print_mesh(p_mesh, p_settings);
                        printf("\n\n");
                }
        }
}



static void run_starpu(ELEMENT_TYPE *p_mesh, struct s_settings *p_settings)
{
    const int width = p_settings->mesh_width;
    const int height = p_settings->mesh_height;

    int nb_blocks = height <= 1024 ? 24 : 48;

    if (nb_blocks > height - 2)
    {
        nb_blocks = height - 2;
    }

    ELEMENT_TYPE *p_temporary_mesh = malloc(
        (size_t)width * height * sizeof(*p_mesh)
    );

    if (p_temporary_mesh == NULL)
    {
        PRINT_ERROR("memory allocation failed");
    }

    apply_boundary_conditions(p_temporary_mesh, p_settings);

    starpu_data_handle_t handles[2][NB_BLOCKS + 2];

    ELEMENT_TYPE *meshes[2] = {
        p_mesh,
        p_temporary_mesh
    };

    for (int k = 0; k < 2; k++)
    {
        starpu_vector_data_register(
            &handles[k][0],
            STARPU_MAIN_RAM,
            (uintptr_t)meshes[k],
            width,
            sizeof(ELEMENT_TYPE)
        );

        for (int b = 0; b < nb_blocks; b++)
        {
            int start = 1 + b * (height - 2) / nb_blocks;
            int end = 1 + (b + 1) * (height - 2) / nb_blocks;

            starpu_vector_data_register(
                &handles[k][b + 1],
                STARPU_MAIN_RAM,
                (uintptr_t)(meshes[k] + (size_t)start * width),
                (size_t)(end - start) * width,
                sizeof(ELEMENT_TYPE)
            );
        }

        starpu_vector_data_register(
            &handles[k][nb_blocks + 1],
            STARPU_MAIN_RAM,
            (uintptr_t)(meshes[k] + (size_t)(height - 1) * width),
            width,
            sizeof(ELEMENT_TYPE)
        );
    }

    int src = 0;
    int dst = 1;

    for (int i = 0; i < p_settings->nb_iterations; i++)
    {
        for (int b = 1; b <= nb_blocks; b++)
        {
            int ret = starpu_task_insert(
                &stencil_cl,
                STARPU_R, handles[src][b - 1],
                STARPU_R, handles[src][b],
                STARPU_R, handles[src][b + 1],
                STARPU_W, handles[dst][b],
                STARPU_VALUE, &width, sizeof(width),
                0
            );

            if (ret != 0)
            {
                PRINT_ERROR("task submission failed");
            }
        }

        starpu_task_wait_for_all();

        int tmp = src;
        src = dst;
        dst = tmp;

        if (p_settings->enable_output || p_settings->enable_verbose)
        {
            for (int b = 0; b < nb_blocks + 2; b++)
            {
                if (starpu_data_acquire(handles[src][b], STARPU_R) != 0)
                {
                    PRINT_ERROR("data acquisition failed");
                }
            }

            if (p_settings->enable_output)
            {
                char filename[32];

                snprintf(filename, 32, "run_mesh_%03d.csv", i);

                FILE *file = fopen(filename, "w");

                if (file == NULL)
                {
                    perror("fopen");
                    exit(EXIT_FAILURE);
                }

                write_mesh_to_file(file, meshes[src], p_settings);
                fclose(file);
            }

            if (p_settings->enable_verbose)
            {
                printf("mesh after iteration %d\n", i);
                print_mesh(meshes[src], p_settings);
                printf("\n\n");
            }

            for (int b = 0; b < nb_blocks + 2; b++)
            {
                starpu_data_release(handles[src][b]);
            }
        }
    }

    for (int k = 0; k < 2; k++)
    {
        for (int b = 0; b < nb_blocks + 2; b++)
        {
            starpu_data_unregister(handles[k][b]);
        }
    }

    if (src != 0)
    {
        copy_mesh(p_mesh, meshes[src], p_settings);
    }

    free(p_temporary_mesh);
}



int main(int argc, char *argv[])
{
    if (argc < 3 || strcmp(argv[1], "--version") != 0)
    {
        fprintf(stderr, "Usage: %s --version 1|2|3 [OPTIONS]\n", argv[0]);
        return EXIT_FAILURE;
    }

    int version = atoi(argv[2]);

    if (version < 1 || version > 3)
    {
        fprintf(stderr, "Invalid version\n");
        return EXIT_FAILURE;
    }

    argv[2] = argv[0];
    argv += 2;
    argc -= 2;

    struct s_settings *p_settings = NULL;

    init_settings(&p_settings);
    parse_cmd_line(argc, argv, p_settings);

    if (version == 3)
    {
        if (starpu_init(NULL) != 0)
        {
            PRINT_ERROR("StarPU initialization failed");
        }
    }

    ELEMENT_TYPE *p_mesh = NULL;

    allocate_mesh(&p_mesh, p_settings);

    printf("version,width,height,iterations,rep,time,sample\n");

    for (int rep = 0; rep < p_settings->nb_repeat; rep++)
    {
        init_mesh_values(p_mesh, p_settings);
        apply_boundary_conditions(p_mesh, p_settings);

        struct timespec start, end;

        clock_gettime(CLOCK_MONOTONIC, &start);

        switch (version)
        {
            case 1:
                run_seq(p_mesh, p_settings);
                break;

            case 2:
                run_avx2(p_mesh, p_settings);
                break;

            case 3:
                run_starpu(p_mesh, p_settings);
                break;
        }

        clock_gettime(CLOCK_MONOTONIC, &end);

        double elapsed =
            (end.tv_sec - start.tv_sec)
            + 1e-9 * (end.tv_nsec - start.tv_nsec);

        size_t center =
            (size_t)(p_settings->mesh_height / 2)
            * p_settings->mesh_width
            + p_settings->mesh_width / 2;

        printf("%d,%d,%d,%d,%d,%.9f,%.9g\n",
               version,
               p_settings->mesh_width,
               p_settings->mesh_height,
               p_settings->nb_iterations,
               rep,
               elapsed,
               (double)p_mesh[center]);
    }

    delete_mesh(&p_mesh);
    delete_settings(&p_settings);

    if (version == 3)
    {
        starpu_shutdown();
    }

    return EXIT_SUCCESS;
}
