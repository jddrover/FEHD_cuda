#include <hip/hip_runtime.h>
#include "workArray.h"
#include "utility.h"
#include <vector>
void allocateParams(workForGranger &workArray,int numComps,int particleBlockSize,paramContainer params)
{
  int numFreqs = params.numFreqs;
  int numLags = params.numLags;
  hipMalloc((void**)&workArray.q_dev, sizeof(float)*numComps*particleBlockSize);
  hipMalloc((void**)&workArray.q_tmp, sizeof(float)*numComps*particleBlockSize);
  hipMalloc((void**)&workArray.G_dev, sizeof(hipComplex)*numComps*numComps*numFreqs);
  hipMalloc((void**)&workArray.s_dev, sizeof(hipComplex)*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.absqtGq_dev, sizeof(float)*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.Gq_dev, sizeof(hipComplex)*numComps*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.Gq2_dev, sizeof(float)*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.GCvals_dev, sizeof(float)*particleBlockSize);
  hipMalloc((void**)&workArray.AR_dev,sizeof(float)*numComps*numComps*numLags);
  hipMalloc((void**)&workArray.lagList_dev,sizeof(int)*numLags);
  hipMalloc((void**)&workArray.gradient_dev,sizeof(float)*numComps*particleBlockSize);
  hipMalloc((void**)&workArray.GsGq_dev,sizeof(hipComplex)*numComps*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.Gs_dev,sizeof(hipComplex)*numComps*numFreqs*numComps);
  hipMalloc((void**)&workArray.Gsq_dev,sizeof(hipComplex)*numComps*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.delF_dev,sizeof(float)*numComps*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.delF_proj_dev,sizeof(float)*numComps*numFreqs*particleBlockSize);
  hipMalloc((void**)&workArray.GstarGq_dev,sizeof(hipComplex)*numFreqs*numComps*particleBlockSize);
  return;
}

void allocateParams_v2(workForGranger &workArray,int numComps,int particleBlockSize,
                       paramContainer params,int numSteps)
{
  // Only what version 2 needs. Nothing here is numComps x numFreqs x numParticles except
  // Y and Z (3*C*F*P floats each); version 1 allocates about 10*C*F*P floats.
  // sizeof(...) is a size_t, so every product below is computed in 64-bit.
  const int numFreqs = params.numFreqs;
  const int numLags  = params.numLags;
  const int P = particleBlockSize;
  hipMalloc((void**)&workArray.q_dev,        sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.q_tmp,        sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.gradient_dev, sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.delF_proj_dev,sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.GCvals_dev,   sizeof(float)*P);
  hipMalloc((void**)&workArray.G_dev,        sizeof(hipComplex)*numComps*numComps*numFreqs);
  hipMalloc((void**)&workArray.AR_dev,       sizeof(float)*numComps*numComps*numLags);
  hipMalloc((void**)&workArray.lagList_dev,  sizeof(int)*numLags);

  hipMalloc((void**)&workArray.K_dev,        sizeof(float)*3*numComps*numComps*numFreqs);
  hipMalloc((void**)&workArray.Y_dev,        sizeof(float)*3*numComps*numFreqs*P);
  hipMalloc((void**)&workArray.Z_dev,        sizeof(float)*3*numComps*numFreqs*P);
  hipMalloc((void**)&workArray.qq_dev,       sizeof(float)*3*numFreqs*P);
  hipMalloc((void**)&workArray.qd_dev,       sizeof(float)*3*numFreqs*P);
  hipMalloc((void**)&workArray.dd_dev,       sizeof(float)*3*numFreqs*P);
  hipMalloc((void**)&workArray.steps_dev,    sizeof(float)*numSteps);
  return;
}

void allocateParams_v3(workForGranger &workArray,int numComps,int particleBlockSize,
                       paramContainer params,int paddedComps)
{
  // Version 3 stores nothing per (particle, frequency, component). The largest buffer is
  // qq: 3 floats per (particle, frequency).
  const int numFreqs = params.numFreqs;
  const int numLags  = params.numLags;
  const int P = particleBlockSize;
  hipMalloc((void**)&workArray.q_dev,        sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.q_tmp,        sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.delF_proj_dev,sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.GCvals_dev,   sizeof(float)*P);
  hipMalloc((void**)&workArray.G_dev,        sizeof(hipComplex)*numComps*numComps*numFreqs);
  hipMalloc((void**)&workArray.AR_dev,       sizeof(float)*numComps*numComps*numLags);
  hipMalloc((void**)&workArray.lagList_dev,  sizeof(int)*numLags);
  hipMalloc((void**)&workArray.K_dev,        sizeof(float)*3*paddedComps*paddedComps*numFreqs);
  hipMalloc((void**)&workArray.qq_dev,       sizeof(float)*3*numFreqs*P);
  hipMalloc((void**)&workArray.bestGC_dev,   sizeof(float)*P);
  hipMalloc((void**)&workArray.bestQ_dev,    sizeof(float)*numComps*P);
  hipMalloc((void**)&workArray.recycleCount_dev, sizeof(int));
  return;
}

void freeWorkArray(workForGranger &workArray)
{
  hipFree(workArray.q_dev);
  hipFree(workArray.q_tmp);
  hipFree(workArray.G_dev);
  hipFree(workArray.s_dev);
  hipFree(workArray.absqtGq_dev);
  hipFree(workArray.Gq_dev);
  hipFree(workArray.Gq2_dev);
  hipFree(workArray.GCvals_dev);
  hipFree(workArray.AR_dev);
  hipFree(workArray.lagList_dev);
  hipFree(workArray.gradient_dev);
  hipFree(workArray.GsGq_dev);
  hipFree(workArray.Gs_dev);
  hipFree(workArray.Gsq_dev);
  hipFree(workArray.delF_dev);
  hipFree(workArray.delF_proj_dev);
  hipFree(workArray.GstarGq_dev);

  hipFree(workArray.K_dev);
  hipFree(workArray.Y_dev);
  hipFree(workArray.Z_dev);
  hipFree(workArray.qq_dev);
  hipFree(workArray.qd_dev);
  hipFree(workArray.dd_dev);
  hipFree(workArray.steps_dev);
  hipFree(workArray.bestGC_dev);
  hipFree(workArray.bestQ_dev);
  hipFree(workArray.recycleCount_dev);

  workArray = workForGranger();   // reset every pointer to nullptr
  return;
}
