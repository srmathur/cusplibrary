#pragma once
#include "CUSP_CGSolver.h"


class DiffusionDiscretizationGPU
{
 public:
  DiffusionDiscretizationGPU() {}
  void discretize(CUSP_LinearSystem& ls, Mesh& mesh);
};

    
