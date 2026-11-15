#include <iostream>
#include "mkARGPU.h"
#include "kernels.h"
#include <vector>
#include <cblas.h>
#include <lapacke.h>
#include <algorithm>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>
#include <hip/hip_runtime.h>
#include "dataClass.h"
#include "dataCompute.h"

namespace {

// hipBLAS/hipSOLVER handles and GPU buffers, kept for the whole run instead of being created
// and freed on every call. FEHD calls mkARGPU once per step with one fewer component each
// time, so the first call allocates the largest buffers and later calls reuse them.
// Released by mkARGPU_release().
struct ARWorkspace
{
  hipblasHandle_t hipblasH = nullptr;
  hipsolverDnHandle_t hipsolverH = nullptr;
  float *LHS = nullptr;         size_t LHScap = 0;
  float *RHS = nullptr;         size_t RHScap = 0;
  float *LHSbackup = nullptr;   size_t LHSbackupCap = 0; // gesvd destroys its input; the residuals need it.
  float *Workspace = nullptr;   size_t WorkspaceCap = 0;
  int   *devInfo = nullptr;     size_t devInfoCap = 0;
  float *U = nullptr;           size_t Ucap = 0;
  float *S = nullptr;           size_t Scap = 0;
  float *VT = nullptr;          size_t VTcap = 0;
  float *UTb = nullptr;         size_t UTbCap = 0;
  float *A = nullptr;           size_t Acap = 0;
};
ARWorkspace arWS;

// Make sure buf holds at least count elements, reallocating only when it has to grow.
// Every buffer is completely overwritten before it is read, so old contents do not matter.
template<typename T>
void ensureCapacity(T *&buf, size_t &cap, size_t count, const char *name)
{
  if(count <= cap)
    return;
  if(buf != nullptr)
    hipFree(buf);
  buf = nullptr;
  if(hipMalloc(&buf,sizeof(T)*count) != hipSuccess)
    {
      std::cout << "GPU allocation failed - " << name << std::endl;
      exit(1);
    }
  cap = count;
}

} // namespace

void mkARGPU_release()
{
  ARWorkspace &w = arWS;
  float *fbufs[] = {w.LHS,w.RHS,w.LHSbackup,w.Workspace,w.U,w.S,w.VT,w.UTb,w.A};
  for(float *b : fbufs)
    if(b != nullptr) hipFree(b);
  if(w.devInfo != nullptr) hipFree(w.devInfo);
  if(w.hipblasH != nullptr) hipblasDestroy(w.hipblasH);
  if(w.hipsolverH != nullptr) hipsolverDnDestroy(w.hipsolverH);
  w = ARWorkspace();
}

MVAR<float> mkARGPU(dataClass<float> dataArray,paramContainer params)
{
  int numEpochs = dataArray.getNumEpochs();
  int epochPts = dataArray.getEpochPoints();
  int numComps = dataArray.getNumComps();
  
  // Determine the maximum lag and sort the lags into increasing order.
  std::vector<int> lagList(params.lagList);
  int maxLag = *std::max_element(lagList.begin(),lagList.end());
  std::sort(lagList.begin(),lagList.end());
  int numLags = lagList.size();

  int epochAdj = epochPts-maxLag; // The lagged epochs are maxLag shorter.

  // Problem dimensions, to save typing.
  int m = numEpochs*epochAdj;   // rows: every predicted time point of every epoch
  int n = numLags*numComps;     // columns: (lag, component) pairs

  // Build the regression matrices directly in the column-major layout hipSOLVER uses.
  //   RHS (m x numComps):  RHS(row, comp)                    = x_comp(t)
  //   LHS (m x n):         LHS(row, lagIndx*numComps + comp) = x_comp(t - lag)
  // with row = epoch*epochAdj + (t - maxLag), t = maxLag..epochPts-1 within each epoch.
  // Data are stored time-major (components interleaved), so first copy each component
  // into its own contiguous series; then every (column, epoch) block is one contiguous copy.
  const size_t totalPts = (size_t)numEpochs*epochPts;
  std::vector<float> series(totalPts*numComps);
  {
    const std::vector<float> data = dataArray.dataArray();
    for(size_t tp=0;tp<totalPts;tp++)
      for(int comp=0;comp<numComps;comp++)
        series[comp*totalPts+tp] = data[tp*numComps+comp];
  }

  std::vector<float> RHST((size_t)m*numComps);
  std::vector<float> LHST((size_t)m*n);
  for(int comp=0;comp<numComps;comp++)
    for(int epoch=0;epoch<numEpochs;epoch++)
      {
        const float *src = series.data() + comp*totalPts + (size_t)epoch*epochPts;
        std::copy(src+maxLag, src+epochPts, RHST.begin() + (size_t)comp*m + (size_t)epoch*epochAdj);
        for(int lagindx=0;lagindx<numLags;lagindx++)
          {
            const int lag = lagList[lagindx];
            const size_t col = (size_t)lagindx*numComps + comp;
            std::copy(src+maxLag-lag, src+epochPts-lag, LHST.begin() + col*m + (size_t)epoch*epochAdj);
          }
      }

  ARWorkspace &w = arWS;
  if(w.hipblasH == nullptr)
    hipblasCreate(&w.hipblasH);
  if(w.hipsolverH == nullptr)
    hipsolverDnCreate(&w.hipsolverH);
  hipblasHandle_t hipblasH = w.hipblasH;
  hipsolverDnHandle_t hipsolverH = w.hipsolverH;

  ensureCapacity(w.LHS,w.LHScap,LHST.size(),"LHS_DEVICE");
  ensureCapacity(w.RHS,w.RHScap,RHST.size(),"RHS_DEVICE");
  ensureCapacity(w.LHSbackup,w.LHSbackupCap,LHST.size(),"LHS_DEVICE_BACKUP");
  float *LHS_DEVICE = w.LHS;
  float *RHS_DEVICE = w.RHS;
  float *LHS_DEVICE_BACKUP = w.LHSbackup;

  if(hipMemcpy(LHS_DEVICE,LHST.data(),sizeof(float)*LHST.size(),hipMemcpyHostToDevice) != hipSuccess)
    {
      std::cout << "Host->Device copy failed - LHS_DEVICE" << std::endl;
      exit(1);
    }  
  if(hipMemcpy(RHS_DEVICE,RHST.data(),sizeof(float)*RHST.size(),hipMemcpyHostToDevice)  != hipSuccess)
    {
      std::cout << "Host->Device copy failed - RHS_DEVICE" << std::endl;
      exit(1);
    } 
  // Fill in the backup (a device-to-device copy).
  if(hipblasScopy(hipblasH,LHST.size(),LHS_DEVICE,1,LHS_DEVICE_BACKUP,1) != HIPBLAS_STATUS_SUCCESS)
    {
      std::cout << "hipblas copy failed - LHS_DEVICE->BACKUP" << std::endl;
      exit(1);
    } 

  // Determine the size of the work array needed, and create it.
  int Lwork=0;
  // Unlike cuSOLVER, hipSOLVER's query also takes jobu/jobvt; they must match the gesvd call below.
  if(hipsolverDnSgesvd_bufferSize(hipsolverH,'S','S',m,n,&Lwork) != HIPSOLVER_STATUS_SUCCESS)
    {
      std::cout << "hipsolver SVD buffersize calculator failed in mkARGPU" << std::endl;
      exit(1);
    }
  ensureCapacity(w.Workspace,w.WorkspaceCap,(size_t)Lwork,"Workspace");
  float *Workspace = w.Workspace;

  float *d_rwork = nullptr; // This is an option. I really don't want to deal with it.
  ensureCapacity(w.devInfo,w.devInfoCap,1,"devInfo");
  int *devInfo = w.devInfo;

  //SVD matrices - returns V transposed.
  ensureCapacity(w.U,w.Ucap,(size_t)m*n,"U");
  ensureCapacity(w.S,w.Scap,(size_t)n,"S");
  ensureCapacity(w.VT,w.VTcap,(size_t)n*n,"VT");
  float *U = w.U;
  float *S = w.S;
  float *VT = w.VT;
  // Compute the SVD
  
  if(hipsolverDnSgesvd(hipsolverH,'S','S',m,n,
		      LHS_DEVICE,m,S,U,m,VT,n,
		      Workspace,Lwork,d_rwork,devInfo) != HIPSOLVER_STATUS_SUCCESS)
    {
      std::cout << "Computation of SVD in mkARGPU failed" << std::endl;
      exit(1);
    }
  // Bounce out to the host.
  // Doing this whole thing on the GPU instead of the CPU might be stupid.
  std::vector<float> Shost(n);
  if(hipMemcpy(Shost.data(),S,sizeof(float)*n,hipMemcpyDeviceToHost) != hipSuccess)
    {
      std::cout << "Device->Host copy failed - S" << std::endl;
      exit(1);
    }

  if(params.verbose)
    std::cout << "Smallest Singular Value: " << Shost[n-1] << std::endl;

  float tol;

  float Ptol = params.Ptol;
  float P = 0.0;
  float singValSum = 0.0;
  
  if(Ptol < 1.0)
    {
      for(int indx=0;indx<n;indx++)
	singValSum += Shost[indx];
      for(int indx=0;indx<n;indx++)
	{
	  P += Shost[indx]/singValSum;
	  if(P>Ptol)
	    {
	      tol = Shost[indx];
	      break;
	    }
	}
    }
  else
    tol = 0.0;

  
  if(params.verbose)
    std::cout << "Tolerance is : " << tol << std::endl;
  
  ensureCapacity(w.UTb,w.UTbCap,(size_t)n*numComps,"UTb");
  float *UTb = w.UTb;
  
  const float alphaY = 1.0;
  const float betaY = 0.0;
  
  if(hipblasSgemm(hipblasH,HIPBLAS_OP_T,HIPBLAS_OP_N,n,numComps,m,
		 &alphaY,U,m,RHS_DEVICE,m,
		 &betaY,UTb,n) != HIPBLAS_STATUS_SUCCESS)
    {
      std::cout << "hipblas sgemm failed" << std::endl;
      exit(1);
    }

  int blksize = 1024;
  int grdsize = (int)(n*numComps+blksize-1)/blksize;
  const dim3 blockSize(blksize);
  const dim3 gridSize(grdsize);

  scaleByS<<<gridSize,blockSize>>>(S,UTb,n,numComps,tol);
  if(hipGetLastError() != hipSuccess)
    {
      std::cout << "GPU kernel scaleByS failed" << std::endl;
      exit(1);
    }

  ensureCapacity(w.A,w.Acap,(size_t)n*numComps,"Adev");
  float *Adev = w.A;
  
  if(hipblasSgemm(hipblasH,HIPBLAS_OP_T,HIPBLAS_OP_N,n,numComps,n,
		 &alphaY,VT,n,UTb,n,
		 &betaY,Adev,n) != HIPBLAS_STATUS_SUCCESS)
    {
      std::cout << "hipblas sgemm failed" << std::endl;
      exit(1);
    }
  
  const float alphaRes = -1.0f;
  const float betaRes = 1.0f;
  
  if(hipblasSgemm(hipblasH,HIPBLAS_OP_N,HIPBLAS_OP_N,m,numComps,n,
		 &alphaRes,LHS_DEVICE_BACKUP,m, Adev,n,
		 &betaRes, RHS_DEVICE,m) != HIPBLAS_STATUS_SUCCESS)
    {
      std::cout << "hipblas sgemm failed" << std::endl;
      exit(1);
    }
  // RHS_DEVICE now contains the residuals.
  
  std::vector<float> residualsTmp(m*numComps,0);
  std::vector<float> Rout(m*numComps,0);
  if(hipMemcpy(residualsTmp.data(),RHS_DEVICE,sizeof(float)*numComps*m,hipMemcpyDeviceToHost) != hipSuccess)
    {
      std::cout << "Device->Host copy failed - residuals." << std::endl;
      exit(1);
    }

  for(int row=0;row<numComps;row++)
    for(int col=0;col<m;col++)
      Rout[col*numComps+row] = residualsTmp[row*m+col];

  std::vector<float> Aout(numComps*numComps*numLags);
  std::vector<float> Ahost(numLags*numComps*numComps,0);
  if(hipMemcpy(Ahost.data(),Adev,sizeof(float)*n*numComps,hipMemcpyDeviceToHost) != hipSuccess)
    {
      std::cout << "Device->Host copy failed - A." << std::endl;
      exit(1);
    }
  for(int row=0;row<numComps;row++)
    for(int col=0;col<numComps*numLags;col++)
      Aout[col*numComps+row] = Ahost[row*numComps*numLags+col];
 

  MVAR<float> toReturn(Aout,Rout,numComps,lagList);


  // The GPU buffers and handles stay allocated for the next call (see ARWorkspace).
  return toReturn;
}

//void orthonormalizeR(dataList residuals, dataList &ortho_residuals, matrix &L)
//{
//  PCA(residuals, ortho_residuals, L);
//}

MVAR<float> rotate_model(MVAR<float> model, std::vector<float> L)
{
  int numComps = model.numComps;
  int numLags = model.lagList.size();

  int N = model.R.size()/numComps;
  if(L.size() != numComps*numComps)
    {
      std::cout << "When transforming the model to have orthonormal residuals, the transformation matrix is the wrong size" << std::endl;
      exit(1);
    }
  
  int info1,info2; // Error checking
  std::vector<float> LBAK(L);

  // Invert the matrix
  // Uses LAPACK to LU=A (trf) and back solve (tri)
  std::vector<int> ipiv(numComps,0);
  
  info1 = LAPACKE_sgetrf(LAPACK_COL_MAJOR,numComps,numComps,L.data(),numComps,ipiv.data());
  info2 = LAPACKE_sgetri(LAPACK_COL_MAJOR,numComps,L.data(),numComps,ipiv.data());
  if(info1 != 0 || info2 != 0)
    {
      std::cout << "When transforming the model to have orthonormal residuals, the transformation matrix did not invert" << std::endl;
      exit(1);
    }
  
  // Multiply L A L^-1 for each lag matrix in the AR model
  const float alpha=1.0f;
  const float beta=0.0f;

  std::vector<float> Aout(model.A);
  for(int lag=0; lag<numLags; lag++)
    {
      std::vector<float> lagMat = model.getLag(lag);
      std::vector<float> tmp(numComps*numComps,0.0);
      cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
		  numComps,numComps,numComps,alpha,LBAK.data(),numComps,
		  lagMat.data(),numComps,
		  beta, tmp.data(),numComps);
      
      cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
		  numComps,numComps,numComps, alpha,tmp.data(),numComps,
		  L.data(),numComps,
		  beta,Aout.data()+lag*numComps*numComps,numComps);
    }
  std::vector<float> Rout(model.R);
  cblas_sgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,
	      numComps,N,numComps,
	      alpha,LBAK.data(),numComps,model.R.data(),numComps,
	      beta,Rout.data(),numComps);
  
  MVAR<float> ARout(Aout,Rout,numComps,model.lagList);
  return ARout;
}
	
