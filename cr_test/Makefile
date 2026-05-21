ARCH     ?= sm_90
NVCC     ?= nvcc
CUSP     := ..
CCCL     := ../../cccl

INCLUDES  = -I$(CUSP) -I$(CCCL)/thrust -I$(CCCL)/libcudacxx/include -I$(CCCL)/cub
#NVCCFLAGS = -arch=$(ARCH) $(INCLUDES)
NVCCFLAGS =  -O3 $(INCLUDES)

TARGETS = cr_spmv cr_diffusion

.PHONY: all run clean

all: $(TARGETS)

cr_spmv: cr_spmv.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

cr_diffusion: cr_diffusion.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: cr_spmv cr_diffusion
	./cr_spmv
	./cr_diffusion 32 300

clean:
	rm -f $(TARGETS)
