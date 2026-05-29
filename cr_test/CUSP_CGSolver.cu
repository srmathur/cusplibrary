#include "CUSP_CGSolver.h"
#include "utils.h"
#include <cusp/precond/cr_smoothed_aggregation.h>


void  CUSP_CGSolver::solve(CUSP_LinearSystem& ls, XArray& x, XArray& b, const int max_iter,
                           const bool use_standard_agg)
{
    CRMatrix& matrix  = ls.getMatrix();
    GpuTimer gpu;
    CpuTimer cpu;
    
    // ---- CR-native SA preconditioner build ----
    printf("[CR-SA preconditioner build  (agg=%s)]\n",
           use_standard_agg ? "standard" : "mis");
    cpu.tic();
    cusp::precond::cr_smoothed_aggregation<int, double, cusp::device_memory>
        M(matrix, 0.0, 4.0/3.0, 10, 500, use_standard_agg);
    cudaDeviceSynchronize();
    double t_sa_ms = cpu.toc();
    printf("  Time:   %.1f ms  (wall clock, includes GPU work)\n", t_sa_ms);
    printf("  Levels: %zu\n\n", M.levels.size());

    cusp::monitor<double> monitor(b, max_iter, 1e-10, 0, /*verbose=*/false);

    printf("[CG solve  (tol=1e-10, max_iter=%d)]\n", max_iter);
    gpu.tic();
    cusp::krylov::cg(matrix, x, b, monitor, M);
    float t_cg_ms = gpu.toc();

    const int    iters    = (int)monitor.iteration_count();
    const double res_norm = monitor.residual_norm();

    
    printf("  Converged:      %s\n", monitor.converged() ? "yes" : "NO");
    printf("  Iterations:     %d\n", iters);
    printf("  Final residual: %.3e\n", res_norm);
    printf("  Total time:     %.2f ms\n", t_cg_ms);
    printf("  Time / iter:    %.3f ms\n", t_cg_ms / iters);


}
