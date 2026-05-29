#pragma once

#include <cusp/cr_matrix.h>
#include <cusp/cr_connectivity.h>
#include <cusp/array1d.h>
#include <cusp/monitor.h>
#include <cusp/krylov/cg.h>
#include <cusp/precond/aggregation/smoothed_aggregation.h>
#include <cusp/gallery/poisson.h>
#include <cusp/print.h>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/fill.h>

#include <cstdio>
#include <cmath>
#include <cassert>
#include <vector>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <string>

typedef typename cusp::array1d<double, cusp::device_memory> XArray;
typedef typename cusp::array1d<int, cusp::device_memory> IntArray;
typedef typename cusp::cr_matrix<int, double, cusp::device_memory> CRMatrix;
typedef typename cusp::CRConnectivity<int> CRConnectivity;

struct FaceArrays
{
    std::vector<int>    c0, c1;       // cell indices (c1=-1 for boundary)
    std::vector<double> diffCoeff;
};

class Mesh
{
public:
  Mesh(const FaceArrays& h_int, const FaceArrays& h_bnd) :
    _c0(h_int.c0),
    _c1(h_int.c1),
    _bc0(h_bnd.c0),
    _diffInt(h_int.diffCoeff),
    _diffB(h_bnd.diffCoeff)
  {}
  
  IntArray _c0, _c1, _bc0;
  XArray _diffInt, _diffB;
};

class CUSP_LinearSystem
{
 public:
 CUSP_LinearSystem( CRMatrix& host_system) :
  _crmatrix(host_system)
  {}

  CRMatrix& getMatrix() {return _crmatrix;}
  
 private:
  CRMatrix& _crmatrix;
    
};

class CUSP_CGSolver
{
 public:
  void solve(CUSP_LinearSystem& ls, XArray& x, XArray& b, const int max_iter, const bool use_standard_agg);
  
};
