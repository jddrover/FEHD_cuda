#ifndef DATACLASS_H
#define DATACLASS_H

#include <vector>
#include <iostream>
#include <cmath>
#include <string>
#include <algorithm>
#include <cstdlib>


template<typename T>
struct MVAR {
  std::vector<T> A;
  std::vector<T> R;

  int numComps;
  std::vector<int> lagList;
  
  MVAR(std::vector<T> Ain,std::vector<T> Rin,int numCompsin,std::vector<int> lagListin)
  {
    A = Ain;
    R = Rin;
    numComps = numCompsin;
    lagList = lagListin;
  }

  std::vector<T> getLag(int lag)
  {
    std::vector<T> lagMatrix(numComps*numComps);
    std::copy(A.begin()+lag*numComps*numComps,A.begin()+(lag+1)*numComps*numComps,lagMatrix.begin());
    return lagMatrix;
  }
};


template<typename T>
struct spectra {
  std::vector<std::vector<T>> S;
  std::vector<float> f;

  spectra(std::vector<std::vector<T>> Sin)
  {
    S = Sin;
  }
};

template<class T>
class dataClass {
public:
  dataClass(int,int = 0,std::vector<T> = {},int = 1);
  int getNumEpochs();
  int getNumComps();
  int getEpochPoints();
  int getTotalPoints();
  dataClass<T> isoEpoch(int);
  std::vector<T> dataArray();
  void removeEpoch(int);
  void addEpoch(std::vector<T>,int = 0);
  void addEpoch(dataClass<T>,int = 0);
  void removeComponents(std::vector<int>);
  void keepComponents(std::vector<int>);
  void addComponent(std::vector<T>);
  void setSampRate(int);
  int getSampRate();
  
private:
  int N;
  int numEpochs;
  int epochPts;
  int numComps;
  int sampRate;
  std::vector<T> dataVector;
  std::vector<std::string> timeLabels;
  std::vector<std::string> compLabels;
};
// End of header


// Definitions from here

template<class T>
dataClass<T>::dataClass(int ePts,int comps,std::vector<T> datain,int samp)
{
  dataVector = datain;
  numComps = comps;
  epochPts = ePts;
  sampRate = samp;
  if(datain.size() == 0)
    {
      N = 0;
      numEpochs = 0;
    }
  else
    {
      if(numComps <= 0 || epochPts <= 0)
	{
	  std::cout << "numComps and epochPts must be positive when data is supplied." << std::endl;
	  exit(1);
	}
      // Integer remainder tests: exact at any size (float tests lose precision above 2^24).
      if(datain.size() % size_t(numComps) == 0)
	N = int(datain.size()/numComps);
      else
	{
	  std::cout << "data does not divide into components cleanly." << std::endl;
	  exit(1);
	}
      if(N % epochPts == 0)
	numEpochs = int(N/epochPts);
      else
	{
	  std::cout << "data does not divide into epochs cleanly." << std::endl;
	  exit(1);
	}
    }
}

template<class T>
int dataClass<T>::getNumEpochs()
{
  return numEpochs;
}

template<class T>
int dataClass<T>::getNumComps()
{
  return numComps;
}

template<class T>
int dataClass<T>::getEpochPoints()
{
  return epochPts;
}

template<class T>
int dataClass<T>::getTotalPoints()
{
  return N;
}

template<class T>
dataClass<T> dataClass<T>::isoEpoch(int epochNum)
{
  std::vector<T> outPut(epochPts*numComps);

  if(epochNum < 0 || epochNum>=numEpochs)
    {
      std::cout << "Epoch out of bounds" << std::endl;
      exit(1);
    }
  else
    {
      std::copy(dataVector.begin()+epochNum*epochPts*numComps,
		dataVector.begin()+(epochNum+1)*epochPts*numComps,
		outPut.begin());
    }

  dataClass<T> toReturn(epochPts,numComps,outPut,sampRate);
  
  return toReturn;
}

template<class T>
void dataClass<T>::removeEpoch(int epochNum)
{
  if(epochNum < 0 || epochNum>=getNumEpochs())
    {
      std::cout << "Epoch out of bounds" << std::endl;
      exit(1);
    }
  else
    {
      dataVector.erase(dataVector.begin()+epochNum*epochPts*numComps,
		       dataVector.begin()+(epochNum+1)*epochPts*numComps);
      numEpochs = numEpochs - 1;
      N = N-epochPts;
    }
  return;
}

// Removes a single component.
// Zero indexing applies.
template<class T>
void dataClass<T>::removeComponents(std::vector<int> compsToRemove)
{
  // Sort the list of components to remove.
  std::sort(compsToRemove.begin(),compsToRemove.end());
  // Remove any duplicates
  std::vector<int>::iterator it;
  it = std::unique(compsToRemove.begin(),compsToRemove.end());
  compsToRemove.resize(std::distance(compsToRemove.begin(),it));

  // Nothing to remove (calling back()/front() on an empty vector is undefined).
  if(compsToRemove.empty())
    return;
  if(compsToRemove.back() >= numComps)
    {
      std::cout << "Requested removal of a non-existant component (out of bounds)" << std::endl;
      exit(1);
    }
  if(compsToRemove.front() < 0)
    {
      std::cout << "Requested removal of a negative index" << std::endl;
      exit(1);
    }

  else
    {
      std::vector<int> allComps;
      for(int indx=0;indx<numComps;indx++)
	allComps.push_back(indx);
      std::vector<int> compsToKeep(numComps);
      it = std::set_difference(allComps.begin(),allComps.end(),
			       compsToRemove.begin(),compsToRemove.end(),
			       compsToKeep.begin());
      compsToKeep.resize(it-compsToKeep.begin());
      keepComponents(compsToKeep);
    }

  return;
}

template<class T>
void dataClass<T>::keepComponents(std::vector<int> compList)
{
  std::sort(compList.begin(),compList.end());
  std::vector<int>::iterator it = std::unique(compList.begin(),compList.end());
  compList.resize(it-compList.begin());

  int numToKeep = compList.size();
  
  std::vector<T> rArray(numToKeep*N);
  if(numToKeep > numComps)
    {
      std::cout << "Component list is too long." << std::endl;
      exit(1);
    }

  for(int comp : compList)
    {
      if(comp < 0 || comp>=numComps)
	{
	  std::cout << "A component index is out of range." << std::endl;
	  exit(1);
	}
    }
  
  for(int tp=0;tp<N;tp++)
    for(int comp=0;comp<numToKeep;comp++)
      {
	rArray[tp*numToKeep+comp] = dataVector[tp*numComps+compList[comp]];
      }

  dataVector.resize(numToKeep*N);
  std::copy(rArray.begin(),rArray.end(),dataVector.begin());
  numComps = numToKeep;

  return;
}

template<class T>
void dataClass<T>::addComponent(std::vector<T> datain)
{
  // When the dataClass is empty 
  if(dataVector.size() == 0)
    {
      if(epochPts <= 0 || datain.size() % size_t(epochPts) != 0)
	{
	  std::cout << "New component does not divide epochs" << std::endl;
	  exit(1);
	}
      dataVector = datain;
      numComps = 1;
      N = datain.size();
      numEpochs = int(datain.size()/epochPts);
    }
  else
    {
      if(datain.size() != size_t(N))
	{
	  std::cout << "Component to be added is the wrong length" << std::endl;
	  exit(1);
	}
      // Build the interleaved array in one pass. (The previous version kept
      // using an iterator after vector::insert, which invalidates it.)
      std::vector<T> newData(size_t(N)*(numComps+1));
      for(int tp=0;tp<N;tp++)
	{
	  std::copy(dataVector.begin()+size_t(tp)*numComps,
		    dataVector.begin()+size_t(tp+1)*numComps,
		    newData.begin()+size_t(tp)*(numComps+1));
	  newData[size_t(tp)*(numComps+1)+numComps] = datain[tp];
	}
      dataVector.swap(newData);
      numComps = numComps+1;
    }

  return;
}

// Adds every epoch of datain, starting at epoch position loc.
template<class T>
void dataClass<T>::addEpoch(dataClass<T> datain,int loc)
{
  if(datain.getEpochPoints() != epochPts)
    {
      std::cout << "Added epoch needs to have the same number of epoch points" << std::endl;
      exit(1);
    }
  if(datain.getNumEpochs() == 0)
    return;
  
  for(int epoch=0;epoch<datain.getNumEpochs();epoch++)
    addEpoch(datain.isoEpoch(epoch).dataArray(),loc+epoch);
  
  return;
}

template<class T>
void dataClass<T>::addEpoch(std::vector<T> datain,int loc)
{  
  if(dataVector.size() == 0)
    {
      if(epochPts > 0 && datain.size() > 0 && datain.size() % size_t(epochPts) == 0)
	numComps = int(datain.size()/epochPts);
      else
	{
	  std::cout << "The epoch to be added does not have the correct size" << std::endl;
	  exit(1);
	}
      
      dataVector = datain;
      N = epochPts;
      numEpochs = 1;
    }
  
  else if(datain.size() != size_t(epochPts)*numComps)
    {
      std::cout << "The epoch to be added does not have the correct size" << std::endl;
      exit(1);
    }
  else
    {
      if(loc < 0 || loc > numEpochs)
	{
	  std::cout << "Specified location is out of bounds" << std::endl;
	  exit(1);
	}
      dataVector.insert(dataVector.begin()+size_t(numComps)*epochPts*loc,datain.begin(),datain.end());
      N += epochPts;
      numEpochs++;
    }
  
  return;
}
template<class T>
std::vector<T> dataClass<T>::dataArray()
{
  return dataVector;
}

template<class T>
void dataClass<T>::setSampRate(int samp)
{
  sampRate = samp;
}

template<class T>
int dataClass<T>::getSampRate()
{
  return sampRate;
}

  


#endif


