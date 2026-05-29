#pragma once

// ============================================================
// Timing helpers
// ============================================================

// CUDA-event timer: measures elapsed GPU time in milliseconds.
// tic() starts, toc() stops, syncs, and returns ms.
struct GpuTimer
{
    cudaEvent_t start, stop;
    GpuTimer()  { cudaEventCreate(&start); cudaEventCreate(&stop); }
    ~GpuTimer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    void tic()  { cudaEventRecord(start); }
    float toc() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
};

// Wall-clock timer (CPU side, measures real time including GPU launches).
struct CpuTimer
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point t0;
    void   tic() { t0 = Clock::now(); }
    double toc() { // returns ms
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};
