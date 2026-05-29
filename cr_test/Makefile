ARCH     ?= sm_121 #sm_86
NVCC     ?= nvcc
CUSP     := ..
CCCL     := ../cccl

INCLUDES  = -I$(CUSP) -I$(CCCL)/thrust -I$(CCCL)/libcudacxx/include -I$(CCCL)/cub
#NVCCFLAGS = -arch=$(ARCH) $(INCLUDES)
NVCCFLAGS =  -O3 -arch=$(ARCH) $(INCLUDES)

TARGETS = cr_spmv cr_diffusion cr_diffusion_cpu

.PHONY: all run clean

all: $(TARGETS)

%.o: %.cu %.h
	$(NVCC) $(NVCCFLAGS) -std=c++17  -c $< -o $@

cr_spmv: cr_spmv.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cr_diffusion: cr_diffusion.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cr_diffusion_cpu: cr_diffusion_cpu.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

OBJS = DiffusionDiscretizationGPU.o CUSP_CGSolver.o

test2: $(OBJS) test2.cu
	$(NVCC) $(NVCCFLAGS) -std=c++17 -o $@ test2.cu $(OBJS)

run: cr_spmv cr_diffusion cr_diffusion_cpu
	./cr_spmv
	./cr_diffusion 32 300 standard
	./cr_diffusion 32 300 mis
	./cr_diffusion_cpu 32 300

clean:
	rm -f $(TARGETS)
