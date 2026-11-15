# FEHD for AMD GPUs (HIP)

A port of FEHD_cuda (the `vruj` version in the parent directory) to AMD GPUs using
HIP and ROCm. It uses the same algorithm, command-line options, input format and output
files as the CUDA version; see `../README.md` for how to run it.

## Requirements

- ROCm 6.0 or newer, with hipBLAS, hipSOLVER and hipRAND (`hipblas-dev`, `hipsolver-dev`,
  `hiprand-dev` on Ubuntu)
- BLAS, LAPACKE and FFTW3, as for the CUDA version

## Building

    make                    # build for the GPU in this machine
    make GPU_ARCH=gfx1100   # or name a GPU architecture explicitly

`ROCM_PATH` (default `/opt/rocm`) can be changed the same way. The program is
`FEHDvruj_hip`.

## Checking a new GPU

    make test_blockDots && ./test_blockDots

This checks the one kernel whose reduction depends on the GPU's wavefront width against a
CPU reference. Every line should end in `OK`.

## Differences from the CUDA version

| CUDA | HIP |
|---|---|
| cuBLAS | hipBLAS |
| cuSOLVER `gesvd` | hipSOLVER `gesvd` (rocSOLVER underneath) |
| cuRAND device API | hipRAND device API |
| `__shfl_down_sync` with 32-thread warps | `__shfl_down` with width 32, so it works with 32- or 64-wide wavefronts |

- The AR model is still fitted with a truncated SVD, with the same cutoff rule.
- rocSOLVER's SVD is a different implementation from cuSOLVER's, and hipRAND's random
  numbers differ from cuRAND's. Results therefore agree with the CUDA version to within
  the optimizer's usual run-to-run variation, not bit for bit.
