#include "DiffusionDiscretizationGPU.h"
#include "utils.h"


// ============================================================
// CUDA kernels
// ============================================================

/*
 * One thread per interior face.
 * Off-diagonal writes: direct (no conflict, each face owns its two slots).
 * Diagonal writes:     atomicAdd (multiple faces share a cell).
 */
__global__ void fill_interior_faces_kernel(
    int            nFaces,
    const int*     face_c0,
    const int*     face_c1,
    const double*  face_diffCoeff,
    const int*     offdiag01_idx,
    const int*     offdiag10_idx,
    double*        offdiag_values,
    double*        diagonal_values)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nFaces) return;

    int    c0 = face_c0[f];
    int    c1 = face_c1[f];
    double dc = face_diffCoeff[f];

    // Off-diagonal: direct write, no sync needed
    offdiag_values[offdiag01_idx[f]] -= dc;
    offdiag_values[offdiag10_idx[f]] -= dc;

    // Diagonal: atomic accumulation directly into diagonal_values
    atomicAdd(&diagonal_values[c0], dc);
    atomicAdd(&diagonal_values[c1], dc);
}

/*
 * One thread per boundary face.
 * Only adds to the diagonal of the adjacent interior cell.
 */
__global__ void fill_boundary_faces_kernel(
    int            nFaces,
    const int*     face_c0,
    const double*  face_diffCoeff,
    double*        diagonal_values)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nFaces) return;

    atomicAdd(&diagonal_values[face_c0[f]], face_diffCoeff[f]);
}

std::pair<float,float> run_assembly(
    int nInt, int nBnd, int block,
    int* p_ic0, int* p_ic1, double* p_idc,
    int* p_bc0, double* p_bdc,
    const int* p_od01, const int* p_od10,
    double* p_offdiag_vals,
    double* p_diag_vals)
{
    GpuTimer t;

    t.tic();
    fill_interior_faces_kernel<<<(nInt + block - 1) / block, block>>>(
        nInt, p_ic0, p_ic1, p_idc, p_od01, p_od10, p_offdiag_vals, p_diag_vals);
    float t_int = t.toc();

    t.tic();
    fill_boundary_faces_kernel<<<(nBnd + block - 1) / block, block>>>(
        nBnd, p_bc0, p_bdc, p_diag_vals);
    float t_bnd = t.toc();

    return {t_int, t_bnd};
}

void DiffusionDiscretizationGPU::discretize(CUSP_LinearSystem& ls, Mesh& mesh)
{
  const int    ASSEMBLY_RUNS = 5;   // repeated timed runs for stable assembly numbers
  
  CRMatrix& matrix = ls.getMatrix();

  const CRConnectivity& conn = *(matrix.connectivity);
  
  // Raw device pointers for kernel calls
  int*    p_ic0  = mesh._c0.data().get();
  int*    p_ic1  = mesh._c1.data().get();
  double* p_idc  = mesh._diffInt.data().get();
  int*    p_bc0  = mesh._bc0.data().get();
  double* p_bdc  = mesh._diffB.data().get();
  printf("get podo start\n");
  const int*    p_od01         = conn.device_offdiag01_idx().data().get();
  const int*    p_od10         = conn.device_offdiag10_idx().data().get();
  printf("get podo end\n");
  double* p_offdiag_vals = matrix.values.data().get();
  double* p_diag_vals    = matrix.diagonal_values.data().get();
  printf("get vals end\n");

  const int  nInt  = (int)mesh._c0.size();
  const int  nBnd  = (int)mesh._bc0.size();
  
  const int block = 256;


    // ---- Assembly: warm-up then timed runs ----
    auto zero_cr = [&]() {
        thrust::fill(matrix.values.begin(),          matrix.values.end(),          0.0);
        thrust::fill(matrix.diagonal_values.begin(), matrix.diagonal_values.end(), 0.0);
    };

    zero_cr();
    run_assembly(nInt, nBnd, block,
                 p_ic0, p_ic1, p_idc, p_bc0, p_bdc,
                 p_od01, p_od10, p_offdiag_vals, p_diag_vals);
    cudaDeviceSynchronize();

    std::vector<float> t_int_runs(ASSEMBLY_RUNS), t_bnd_runs(ASSEMBLY_RUNS);
    for (int r = 0; r < ASSEMBLY_RUNS; r++) {
        zero_cr();
        auto [ti, tb] = run_assembly(nInt, nBnd, block,
                                     p_ic0, p_ic1, p_idc, p_bc0, p_bdc,
                                     p_od01, p_od10, p_offdiag_vals, p_diag_vals);
        cudaDeviceSynchronize();
        t_int_runs[r] = ti;
        t_bnd_runs[r] = tb;
    }

    float t_int_min  = *std::min_element(t_int_runs.begin(), t_int_runs.end());
    float t_bnd_min  = *std::min_element(t_bnd_runs.begin(), t_bnd_runs.end());
    float t_int_avg  = std::accumulate(t_int_runs.begin(), t_int_runs.end(), 0.f) / ASSEMBLY_RUNS;
    float t_bnd_avg  = std::accumulate(t_bnd_runs.begin(), t_bnd_runs.end(), 0.f) / ASSEMBLY_RUNS;
    float t_total_min = t_int_min + t_bnd_min;

    const double int_bytes_per_face = 80.0;
    const double bnd_bytes_per_face = 32.0;
    double int_gbytes = nInt * int_bytes_per_face / 1e9;
    double bnd_gbytes = nBnd * bnd_bytes_per_face / 1e9;

    printf("[Matrix assembly  (%d runs, best/avg)]\n", ASSEMBLY_RUNS);
    printf("  Interior faces (%d):\n", nInt);
    printf("    time:  %.3f ms best  /  %.3f ms avg\n", t_int_min, t_int_avg);
    printf("    thru:  %.1f Mfaces/s  (best)\n", nInt / (t_int_min * 1e-3) / 1e6);
    printf("    bw:    %.1f GB/s  (%.0f B/face model)\n",
           int_gbytes / (t_int_min * 1e-3), int_bytes_per_face);
    printf("  Boundary faces (%d):\n", nBnd);
    printf("    time:  %.3f ms best  /  %.3f ms avg\n", t_bnd_min, t_bnd_avg);
    printf("    thru:  %.1f Mfaces/s  (best)\n", nBnd / (t_bnd_min * 1e-3) / 1e6);
    printf("  Total assembly: %.3f ms\n\n", t_total_min);


}
