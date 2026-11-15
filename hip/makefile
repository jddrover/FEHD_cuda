# FEHD for AMD GPUs (HIP / ROCm).
#
# Needs ROCm with hipBLAS, hipSOLVER and hipRAND, plus the same CPU libraries as the CUDA
# version (BLAS, LAPACKE, FFTW3).
#
# GPU_ARCH selects the GPU to compile for. "native" asks the compiler to detect the GPU in
# this machine (ROCm 6 or newer). To build for another card, give its gfx name, e.g.
#     make GPU_ARCH=gfx1100      (Radeon RX 7900 series)
#     make GPU_ARCH=gfx90a       (Instinct MI200 series)
# "rocminfo | grep gfx" lists the GPUs in the current machine.

ROCM_PATH ?= /opt/rocm
HIPCC     = $(ROCM_PATH)/bin/hipcc
GPU_ARCH ?= native

LIBS = -lhipblas -lhipsolver -lblas -llapacke -lfftw3 -lstdc++fs

# -O3 optimises both host and GPU code.
HIPFLAGS = -O3 --offload-arch=$(GPU_ARCH)

SRCS = driver_new.cpp FEHD.cpp GC.hip kernels_vruj.hip kernels.hip mkARGPU.hip utility.cpp \
       workArray.hip dataCompute.cpp dataManip.cpp

FEHDvruj_hip: $(SRCS)
	$(HIPCC) $(HIPFLAGS) $(SRCS) -o $@ $(LIBS)

# Checks the wavefront-width-dependent reduction kernel against a CPU reference.
test_blockDots: test_blockDots.cpp kernels_vruj.hip
	$(HIPCC) $(HIPFLAGS) test_blockDots.cpp kernels_vruj.hip -o $@
