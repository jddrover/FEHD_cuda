#ifndef MKARGPU_H
#define MKARGPU_H
#include "utility.h"
#include "dataClass.h"

MVAR<float> mkARGPU(dataClass<float>,paramContainer);
// Frees the GPU buffers and handles mkARGPU keeps between calls. Call once when done.
void mkARGPU_release();
//void orthonormalizeR(dataList, dataList &, matrix &);
MVAR<float> rotate_model(MVAR<float>, std::vector<float>);
#endif 
