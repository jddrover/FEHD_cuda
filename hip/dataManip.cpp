#include "dataClass.h"
#include "dataManip.h"
#include "dataCompute.h"
#include <vector>
#include <cmath>
#include <cblas.h>
#include <string>
#include <complex>
#include <algorithm>
#include <iostream>
#include <cstdlib>

  
// Zero-phase Butterworth filter (forward-backward), applied per epoch and
// per component. Same method as scipy.signal.sosfiltfilt with padtype='odd':
//  - each epoch is extended at both ends by an odd (point-mirrored) copy of
//    padlen = 3*(filtOrder+1) samples (fewer if the epoch is short),
//  - each pass starts from the filter's steady-state for a constant input
//    equal to the first sample it sees,
// so there are no start-up transients at the epoch edges. All filtering is
// done in double precision internally.
namespace {
template<class T>
dataClass<T> butterFilterImpl(dataClass<T> datain,std::string filtType,T fCutoff,int filtOrder)
{
  dataClass<T> OP(datain.getEpochPoints());
  int sampRate = datain.getSampRate();
  OP.setSampRate(sampRate);

  if(filtType != "LP" && filtType != "HP")
    {
      std::cout << "butterFilter: filtType must be \"LP\" or \"HP\"" << std::endl;
      exit(1);
    }
  if(filtOrder < 2 || filtOrder % 2 != 0)
    {
      std::cout << "butterFilter: filtOrder must be a positive even number" << std::endl;
      exit(1);
    }
  if(sampRate <= 0 || fCutoff <= 0 || fCutoff >= 0.5*sampRate)
    {
      std::cout << "butterFilter: fCutoff must be between 0 and the Nyquist frequency" << std::endl;
      exit(1);
    }
  int epochPts = datain.getEpochPoints();
  if(epochPts < 2)
    {
      std::cout << "butterFilter: epochs must have at least 2 points" << std::endl;
      exit(1);
    }

  // Second-order sections from the bilinear transform (prewarped cutoff).
  // Section s: y[n] = nb0 x[n] + nb1 x[n-1] + nb2 x[n-2] - da1 y[n-1] - da2 y[n-2]
  int numSec = filtOrder/2;
  double phiCPrime = std::tan(M_PI*double(fCutoff)/double(sampRate));
  double phiCPrimeSq = phiCPrime*phiCPrime;
  std::vector<double> nb(3*numSec), da(3*numSec);
  for(int i=1;i<=numSec;i++)
    {
      double c = 2.0*std::cos(M_PI*(2.0*i-1.0)/(2.0*filtOrder));
      double a0,a1,a2,b0,b1,b2;
      if(filtType == "LP")
	{
	  a0 = phiCPrimeSq; a1 = 2.0*phiCPrimeSq; a2 = phiCPrimeSq;
	  b0 = 1.0+c*phiCPrime+phiCPrimeSq; b1 = 2.0*(phiCPrimeSq-1.0); b2 = 1.0-c*phiCPrime+phiCPrimeSq;
	}
      else
	{
	  a0 = 1.0/phiCPrimeSq; a1 = -2.0/phiCPrimeSq; a2 = 1.0/phiCPrimeSq;
	  b0 = 1.0+c/phiCPrime+1.0/phiCPrimeSq; b1 = 2.0*(1.0-1.0/phiCPrimeSq); b2 = 1.0-c/phiCPrime+1.0/phiCPrimeSq;
	}
      int s = i-1;
      nb[3*s+0] = a0/b0; nb[3*s+1] = a1/b0; nb[3*s+2] = a2/b0;
      da[3*s+0] = 1.0;   da[3*s+1] = b1/b0; da[3*s+2] = b2/b0;
    }

  // Steady-state internal states (transposed direct form II) of the cascade
  // for a constant unit input, as in scipy.signal.sosfilt_zi.
  std::vector<double> zi(2*numSec);
  double level = 1.0; // constant level arriving at the current section
  for(int s=0;s<numSec;s++)
    {
      double H1 = (nb[3*s]+nb[3*s+1]+nb[3*s+2])/(1.0+da[3*s+1]+da[3*s+2]); // DC gain
      double z2 = level*(nb[3*s+2]-da[3*s+2]*H1);
      double z1 = level*(nb[3*s+1]-da[3*s+1]*H1)+z2;
      zi[2*s] = z1; zi[2*s+1] = z2;
      level *= H1;
    }

  auto runCascade = [&](std::vector<double>& v,double x0)
    {
      std::vector<double> z(2*numSec);
      for(int k=0;k<2*numSec;k++) z[k] = zi[k]*x0;
      for(size_t n=0;n<v.size();n++)
	{
	  double x = v[n];
	  for(int s=0;s<numSec;s++)
	    {
	      double y = nb[3*s]*x + z[2*s];
	      z[2*s]   = nb[3*s+1]*x - da[3*s+1]*y + z[2*s+1];
	      z[2*s+1] = nb[3*s+2]*x - da[3*s+2]*y;
	      x = y;
	    }
	  v[n] = x;
	}
    };

  int padlen = std::min(3*(filtOrder+1),epochPts-1);
  int numComps = datain.getNumComps();
  std::vector<double> ext(epochPts+2*padlen);

  for(int epoch=0;epoch<datain.getNumEpochs();epoch++)
    {
      std::vector<T> epochData = datain.isoEpoch(epoch).dataArray();
      for(int comp=0;comp<numComps;comp++)
	{
	  auto x = [&](int tp){ return double(epochData[tp*numComps+comp]); };
	  // Odd extension at both ends
	  for(int i=0;i<padlen;i++)
	    ext[i] = 2.0*x(0) - x(padlen-i);
	  for(int tp=0;tp<epochPts;tp++)
	    ext[padlen+tp] = x(tp);
	  for(int j=0;j<padlen;j++)
	    ext[padlen+epochPts+j] = 2.0*x(epochPts-1) - x(epochPts-2-j);

	  // Forward pass, then backward pass
	  runCascade(ext,ext.front());
	  std::reverse(ext.begin(),ext.end());
	  runCascade(ext,ext.front());
	  std::reverse(ext.begin(),ext.end());

	  for(int tp=0;tp<epochPts;tp++)
	    epochData[tp*numComps+comp] = T(ext[padlen+tp]);
	}
      OP.addEpoch(epochData,OP.getNumEpochs());
    }
  return OP;
}
} // namespace

dataClass<float> butterFilter(dataClass<float> datain,std::string filtType,float fCutoff,int filtOrder)
{
  return butterFilterImpl<float>(datain,filtType,fCutoff,filtOrder);
}

dataClass<double> butterFilter(dataClass<double> datain,std::string filtType,double fCutoff,int filtOrder)
{
  return butterFilterImpl<double>(datain,filtType,fCutoff,filtOrder);
}
  

dataClass<float> linearTrans(dataClass<float> datain,std::vector<float> L)
{
  // Transform is M x C, data is C x N
  int C = datain.getNumComps();
  int N = datain.getTotalPoints();
  int M;
  if(C > 0 && L.size() > 0 && L.size() % size_t(C) == 0)
    M = int(L.size()/C);
  else
    {
      std::cout << "The transformation matrix is incompatible" << std::endl;
      exit(1);
    }
  // The output size will be M*N
  std::vector<float> outSet(M*N,0.0);
  cblas_sgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,M,N,C,
	      1.0,L.data(),M,datain.dataArray().data(),C,
	      0.0,outSet.data(),M);

  dataClass<float> toReturn(datain.getEpochPoints(),M,outSet,datain.getSampRate());
  return toReturn;
}


dataClass<double> linearTrans(dataClass<double> datain,std::vector<double> L)
{
  // Transform is M x C, data is C x N
  int C = datain.getNumComps();
  int N = datain.getTotalPoints();
  int M;
  if(C > 0 && L.size() > 0 && L.size() % size_t(C) == 0)
    M = int(L.size()/C);
  else
    {
      std::cout << "The transformation matrix is incompatible" << std::endl;
      exit(1);
    }
  // The output size will be M*N
  std::vector<double> outSet(M*N,0.0);
  cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,M,N,C,
	      1.0,L.data(),M,datain.dataArray().data(),C,
	      0.0,outSet.data(),M);

  dataClass<double> toReturn(datain.getEpochPoints(),M,outSet,datain.getSampRate());
  return toReturn;
}

dataClass<float> removeMean(dataClass<float> datain)
{
  
  int numComps = datain.getNumComps();
  int epochPts = datain.getEpochPoints();
  int numEpochs = datain.getNumEpochs();

  dataClass<float> toReturn(epochPts);
  toReturn.setSampRate(datain.getSampRate());
  std::vector<float> sumVec(numComps,0.0);

  std::vector<float> dd(numComps*epochPts,0.0);
  std::vector<float> ones(epochPts,1.0);
  
  float scaleFactor = 1.0/float(epochPts);
  
  for(int epoch=0;epoch<numEpochs;epoch++)
    {
      dd = datain.isoEpoch(epoch).dataArray();
      std::fill(sumVec.begin(),sumVec.end(),0.0); // each epoch's own mean
      for(int tp=0;tp<epochPts;tp++)
	cblas_saxpy(numComps,scaleFactor,dd.data()+tp*numComps,1,sumVec.data(),1);

      for(int comp=0;comp<numComps;comp++)
	cblas_saxpy(epochPts,-sumVec[comp],ones.data(),1,dd.data()+comp,numComps);
      
      
      toReturn.addEpoch(dd,epoch);
    }
  
  return toReturn;
}

dataClass<double> removeMean(dataClass<double> datain)
{
  
  int numComps = datain.getNumComps();
  int epochPts = datain.getEpochPoints();
  int numEpochs = datain.getNumEpochs();

  dataClass<double> toReturn(epochPts);
  toReturn.setSampRate(datain.getSampRate());
  std::vector<double> sumVec(numComps,0.0);

  std::vector<double> dd(numComps*epochPts,0.0);
  std::vector<double> ones(epochPts,1.0);
  
  double scaleFactor = 1.0/double(epochPts);
  
  for(int epoch=0;epoch<numEpochs;epoch++)
    {
      dd = datain.isoEpoch(epoch).dataArray();
      std::fill(sumVec.begin(),sumVec.end(),0.0); // each epoch's own mean
      for(int tp=0;tp<epochPts;tp++)
	cblas_daxpy(numComps,scaleFactor,dd.data()+tp*numComps,1,sumVec.data(),1);

      for(int comp=0;comp<numComps;comp++)
	cblas_daxpy(epochPts,-sumVec[comp],ones.data(),1,dd.data()+comp,numComps);

      toReturn.addEpoch(dd,epoch);
    }
  return toReturn;
}

dataClass<float> applyTapers(dataClass<float> tapers,dataClass<float> datain)
{
  if(tapers.getNumEpochs() != 1)
    {
      std::cout << "tapers arguments should be a single epoch" << std::endl;
      exit(1);
    }
  if(tapers.getEpochPoints() != datain.getEpochPoints())
    {
      std::cout << "The number of points per epoch is different in the two arguments" << std::endl;
      exit(1);
    }
  int numComps = datain.getNumComps();
  int numTapers = tapers.getNumComps();
  int epochPts = tapers.getEpochPoints();
  int N = datain.getTotalPoints();
  
  std::vector<float> scaleVec = tapers.dataArray();
  std::vector<float> dataVec = datain.dataArray();
  std::vector<float> dataOut(numTapers*numComps*N);
      
  for(int epoch=0;epoch<datain.getNumEpochs();epoch++)
    for(int tp=0;tp<epochPts;tp++)
      for(int tap=0;tap<numTapers;tap++)
	for(int comp=0;comp<numComps;comp++)
	  dataOut[epoch*epochPts*(numComps*numTapers)+tp*(numComps*numTapers)+tap*numComps+comp] =
	    scaleVec[tp*numTapers+tap]*dataVec[epoch*epochPts*numComps+tp*numComps+comp];
       
  dataClass<float> toReturn(epochPts,numComps*numTapers,dataOut,datain.getSampRate());
  
  return toReturn;
}

dataClass<double> applyTapers(dataClass<double> tapers,dataClass<double> datain)
{
  if(tapers.getNumEpochs() != 1)
    {
      std::cout << "tapers arguments should be a single epoch" << std::endl;
      exit(1);
    }
  if(tapers.getEpochPoints() != datain.getEpochPoints())
    {
      std::cout << "The number of points per epoch is different in the two arguments" << std::endl;
      exit(1);
    }
  int numComps = datain.getNumComps();
  int numTapers = tapers.getNumComps();
  int epochPts = tapers.getEpochPoints();
  int N = datain.getTotalPoints();
  
  std::vector<double> scaleVec = tapers.dataArray();
  std::vector<double> dataVec = datain.dataArray();
  std::vector<double> dataOut(numTapers*numComps*N);
      
  for(int epoch=0;epoch<datain.getNumEpochs();epoch++)
    for(int tp=0;tp<epochPts;tp++)
      for(int tap=0;tap<numTapers;tap++)
	for(int comp=0;comp<numComps;comp++)
	  dataOut[epoch*epochPts*(numComps*numTapers)+tp*(numComps*numTapers)+tap*numComps+comp] =
	    scaleVec[tp*numTapers+tap]*dataVec[epoch*epochPts*numComps+tp*numComps+comp];
       
  dataClass<double> toReturn(epochPts,numComps*numTapers,dataOut,datain.getSampRate());
  
  return toReturn;
}

// Removes the sinusoidal line at f0 (and optionally its harmonics 2*f0, 3*f0,
// ... up to Nyquist) from every component of every epoch, using the
// multitaper regression estimate of the line's complex amplitude
// (Thomson, 1982):
//   mu = sum_k U_k(0) X_k(f) / sum_k U_k(0)^2,
// where X_k(f) is the tapered DFT evaluated at the exact line frequency f
// (not the nearest FFT bin) and U_k(0) is the sum of taper k. The fitted
// sinusoid 2*Re(mu*exp(2*pi*i*f*t)) is then subtracted. Harmonics are fitted
// one after another on the residual. Tapers use a half-bandwidth of 1 Hz.
namespace {
template<class T>
dataClass<T> removeFLinesImpl(dataClass<T> datain,T f0,int numHarmonics)
{
  int sampRate = datain.getSampRate();
  int epochPts = datain.getEpochPoints();
  int numComps = datain.getNumComps();
  int numEpochs = datain.getNumEpochs();
  if(sampRate <= 0)
    {
      std::cout << "removeFLines: the sample rate must be positive" << std::endl;
      exit(1);
    }
  double fs = double(sampRate);
  double Nyquist = fs/2.0;
  double Tsec = double(epochPts)/fs;

  int numTapers = int(2.0*Tsec-1.0); // half-bandwidth W = 1 Hz, K = 2*T*W - 1
  if(numTapers < 1)
    {
      std::cout << "removeFLines: epochs must be at least 1 s long (need at least one taper)" << std::endl;
      exit(1);
    }
  if(f0 <= 0 || f0 >= Nyquist)
    {
      std::cout << "removeFLines: f0 must be between 0 and the Nyquist frequency" << std::endl;
      exit(1);
    }
  if(numHarmonics < 1)
    {
      std::cout << "removeFLines: numHarmonics must be at least 1" << std::endl;
      exit(1);
    }

  dataClass<T> tapers = dpss(epochPts,T(Tsec),numTapers);
  std::vector<T> h = tapers.dataArray(); // h[tp*numTapers+k]

  // U_k(0): DC value of each taper's spectrum (odd tapers give ~0).
  std::vector<double> U0(numTapers,0.0);
  for(int tp=0;tp<epochPts;tp++)
    for(int k=0;k<numTapers;k++)
      U0[k] += double(h[tp*numTapers+k]);
  double Unrm = 0.0;
  for(int k=0;k<numTapers;k++)
    Unrm += U0[k]*U0[k];

  std::vector<std::complex<double>> ph(epochPts);   // exp(-2*pi*i*f*t)
  std::vector<std::complex<double>> Xk(numTapers);

  dataClass<T> dataOut(epochPts);
  dataOut.setSampRate(sampRate);
  for(int epoch=0;epoch<numEpochs;epoch++)
    {
      std::vector<T> x = datain.isoEpoch(epoch).dataArray();
      for(int harm=1;harm<=numHarmonics;harm++)
	{
	  double f = double(harm)*double(f0);
	  if(f >= Nyquist)
	    break;
	  for(int tp=0;tp<epochPts;tp++)
	    ph[tp] = std::polar(1.0,-2.0*M_PI*f*double(tp)/fs);

	  for(int comp=0;comp<numComps;comp++)
	    {
	      std::fill(Xk.begin(),Xk.end(),std::complex<double>(0.0,0.0));
	      for(int tp=0;tp<epochPts;tp++)
		{
		  std::complex<double> v = double(x[tp*numComps+comp])*ph[tp];
		  for(int k=0;k<numTapers;k++)
		    Xk[k] += double(h[tp*numTapers+k])*v;
		}
	      std::complex<double> mu(0.0,0.0);
	      for(int k=0;k<numTapers;k++)
		mu += U0[k]*Xk[k];
	      mu /= Unrm;
	      for(int tp=0;tp<epochPts;tp++)
		x[tp*numComps+comp] -= T(2.0*(mu*std::conj(ph[tp])).real());
	    }
	}
      dataOut.addEpoch(x,epoch); // adds each epoch at the end
    }
  
  return dataOut;
}
} // namespace

dataClass<float> removeFLines(dataClass<float> datain,float f0,int numHarmonics)
{
  return removeFLinesImpl<float>(datain,f0,numHarmonics);
}

dataClass<double> removeFLines(dataClass<double> datain,double f0,int numHarmonics)
{
  return removeFLinesImpl<double>(datain,f0,numHarmonics);
}


