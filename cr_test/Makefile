ARCH     ?= sm_90
NVCC     ?= nvcc
CUSP     := ..
CCCL     := ../cccl

INCLUDES  = -I$(CUSP) -I$(CCCL)/thrust -I$(CCCL)/libcudacxx/include -I$(CCCL)/cub
NVCCFLAGS = -arch=$(ARCH) $(INCLUDES)

TARGET = cr_spmv

.PHONY: all run clean

all: $(TARGET)

$(TARGET): cr_spmv.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)
