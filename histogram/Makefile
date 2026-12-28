PROG = histogram
PROG_CUDA = histogram_cuda

CFLAGS = -Wall -g -O3 -fopenmp
LDLIBS = -lm

NVCC = nvcc
NVCCFLAGS = -g -O3

.PHONY: all cuda clean

all: $(PROG) $(PROG_CUDA)

cuda: $(PROG_CUDA)

$(PROG_CUDA): $(PROG_CUDA).cu
	$(NVCC) $(NVCCFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -fv $(PROG) $(PROG_CUDA)
