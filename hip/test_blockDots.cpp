// Checks the blockDots kernel (used when more than 32 components are analysed) against a
// CPU reference. Its reduction depends on the GPU's wavefront width, so run this once on
// each new AMD GPU:   make test_blockDots && ./test_blockDots
#include <hip/hip_runtime.h>
#include "kernels_vruj.h"
#include <vector>
#include <cstdio>
#include <cmath>
#include <random>
int main(){
  for(int nC : {5,32,33,40,70}){
    int F=13, P=1000, FP=F*P;
    std::mt19937 g(nC); std::uniform_real_distribution<float> u(-1,1);
    std::vector<float> x((size_t)P*nC), Y((size_t)FP*3*nC), out(3*FP);
    for(auto&v:x) v=u(g); for(auto&v:Y) v=u(g);
    float *dx,*dY,*dout; hipMalloc(&dx,x.size()*4); hipMalloc(&dY,Y.size()*4); hipMalloc(&dout,out.size()*4);
    hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice); hipMemcpy(dY,Y.data(),Y.size()*4,hipMemcpyHostToDevice);
    const int blk=256, grd=(FP+blk/32-1)/(blk/32);
    blockDots<<<grd,blk>>>(dout,dx,dY,nC,F,P);
    hipMemcpy(out.data(),dout,out.size()*4,hipMemcpyDeviceToHost);
    double worst=0;
    for(int pf=0;pf<FP;pf++){ int p=pf/F; for(int b=0;b<3;b++){ double s=0; for(int c=0;c<nC;c++) s+=(double)x[(size_t)p*nC+c]*Y[(size_t)pf*3*nC+b*nC+c];
      worst=std::max(worst,std::fabs(s-out[b*FP+pf])/(1+std::fabs(s))); } }
    printf("numComps=%2d  max rel error vs CPU = %.2e %s\n",nC,worst,worst<1e-5?"OK":"MISMATCH");
  }
}
