#pragma once

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace sidewinder {

// =============================================================================
// Hardware & Git Provenance Telemetry Logger (Off-Hot-Path Infrastructure)
// =============================================================================
struct DeviceProvenance {
    std::string gpu_name{"Unknown_GPU"};
    int sm_major{0};
    int sm_minor{0};
    int sm_count{0};
    int max_smem_per_sm_bytes{0};
    int max_regs_per_sm{0};
    double clock_rate_ghz{0.0};
    double mem_clock_rate_ghz{0.0};
    int mem_bus_width_bits{0};
    double peak_hbm_bw_gbps{0.0};
    double peak_fp32_tflops{0.0};
};

// Queries CUDA runtime for exact device specs and estimates theoretical peak
// memory bandwidth (GB/s) and FP32 CUDA Core throughput (TFLOPS).
[[nodiscard]] inline DeviceProvenance query_device_provenance(int device_id = 0) {
    DeviceProvenance prov{};
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return prov;
    }

    prov.gpu_name = prop.name;
    for (char& c : prov.gpu_name) {
        if (c == ' ' || c == ',') c = '_';
    }
    prov.sm_major = prop.major;
    prov.sm_minor = prop.minor;
    prov.sm_count = prop.multiProcessorCount;
    prov.max_smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    prov.max_regs_per_sm = prop.regsPerMultiprocessor;

    int clock_khz = 0;
    int mem_clock_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device_id);
    cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device_id);

    prov.clock_rate_ghz = static_cast<double>(clock_khz) / 1.0e6;
    prov.mem_clock_rate_ghz = static_cast<double>(mem_clock_khz) / 1.0e6;
    prov.mem_bus_width_bits = prop.memoryBusWidth;

    prov.peak_hbm_bw_gbps =
        2.0 * prov.mem_clock_rate_ghz * (static_cast<double>(prov.mem_bus_width_bits) / 8.0);

    // FP32 CUDA Cores per SM * 2 FLOPs/FMA:
    //   sm_75 (Turing T4)      :  64 cores/SM -> 128 FLOPs/clk/SM
    //   sm_80 (Ampere A100)    :  64 cores/SM -> 128 FLOPs/clk/SM
    //   sm_86 / sm_89 (Ada L4) : 128 cores/SM -> 256 FLOPs/clk/SM
    //   sm_90 (Hopper H100)    : 128 cores/SM -> 256 FLOPs/clk/SM
    double fp32_cores_per_sm = 64.0;
    if ((prop.major == 8 && prop.minor >= 6) || prop.major >= 9) {
        fp32_cores_per_sm = 128.0;
    }
    prov.peak_fp32_tflops =
        (static_cast<double>(prov.sm_count) * prov.clock_rate_ghz * fp32_cores_per_sm * 2.0) / 1000.0;

    return prov;
}

[[nodiscard]] inline std::string query_git_commit_hash() {
#if defined(_WIN32)
    FILE* pipe = _popen("git rev-parse --short HEAD 2>NUL", "r");
#else
    FILE* pipe = popen("git rev-parse --short HEAD 2>/dev/null", "r");
#endif
    if (!pipe) return "unknown";
    char buffer[64]{};
    std::string result = "unknown";
    if (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result = buffer;
        while (!result.empty() && (result.back() == '\n' || result.back() == '\r')) {
            result.pop_back();
        }
    }
#if defined(_WIN32)
    _pclose(pipe);
#else
    pclose(pipe);
#endif
    return result.empty() ? "unknown" : result;
}

[[nodiscard]] inline std::string current_iso8601_utc() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#if defined(_WIN32)
    gmtime_s(&tm_utc, &t);
#else
    gmtime_r(&t, &tm_utc);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

struct SgemmBenchmarkRecord {
    std::string kernel_name;
    int32_t m{1024};
    int32_t n{1024};
    int32_t k{1024};
    double latency_min_ms{0.0};
    double latency_p50_ms{0.0};
    double latency_p99_ms{0.0};
    double achieved_gflops{0.0};
    double cublas_gflops{0.0};
    double pct_cublas{0.0};
    double pct_peak_fp32{0.0};
    double arithmetic_intensity{0.0};
    double max_abs_err{0.0};
    double max_rel_err{0.0};
};

inline bool append_sgemm_csv(
    const std::string& csv_path,
    const DeviceProvenance& dev,
    const SgemmBenchmarkRecord& rec
) {
    namespace fs = std::filesystem;
    const fs::path p(csv_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    const bool write_header = !fs::exists(p) || fs::file_size(p) == 0;
    std::ofstream out(csv_path, std::ios::app);
    if (!out.is_open()) return false;

    if (write_header) {
        out << "timestamp_utc,git_commit,gpu_name,sm_arch,sm_count,"
               "peak_fp32_tflops,peak_hbm_gbps,"
               "kernel,m,n,k,"
               "latency_min_ms,latency_p50_ms,latency_p99_ms,"
               "achieved_gflops,cublas_gflops,pct_cublas,pct_peak_fp32,"
               "arithmetic_intensity,max_abs_err,max_rel_err\n";
    }

    out << std::fixed << std::setprecision(4)
        << current_iso8601_utc() << ","
        << query_git_commit_hash() << ","
        << dev.gpu_name << ","
        << "sm_" << dev.sm_major << dev.sm_minor << ","
        << dev.sm_count << ","
        << dev.peak_fp32_tflops << ","
        << dev.peak_hbm_bw_gbps << ","
        << rec.kernel_name << ","
        << rec.m << "," << rec.n << "," << rec.k << ","
        << std::setprecision(5)
        << rec.latency_min_ms << ","
        << rec.latency_p50_ms << ","
        << rec.latency_p99_ms << ","
        << std::setprecision(2)
        << rec.achieved_gflops << ","
        << rec.cublas_gflops << ","
        << rec.pct_cublas << ","
        << rec.pct_peak_fp32 << ","
        << rec.arithmetic_intensity << ","
        << std::scientific << std::setprecision(4)
        << rec.max_abs_err << ","
        << rec.max_rel_err << "\n";

    return true;
}

struct FlashBenchmarkRecord {
    int32_t batch{1};
    int32_t heads{1};
    int32_t seq_len{1024};
    int32_t head_dim{64};
    int32_t br{32};
    int32_t bc{32};
    bool is_causal{false};
    double latency_min_ms{0.0};
    double latency_p50_ms{0.0};
    double latency_p99_ms{0.0};
    double achieved_gflops{0.0};
    double pct_peak_fp32{0.0};
    double achieved_hbm_gbps{0.0};
    double pct_peak_hbm_bw{0.0};
    double arithmetic_intensity{0.0};
    double max_abs_err{0.0};
    double max_rel_err{0.0};
};

inline bool append_flash_csv(
    const std::string& csv_path,
    const DeviceProvenance& dev,
    const FlashBenchmarkRecord& rec
) {
    namespace fs = std::filesystem;
    const fs::path p(csv_path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }

    const bool write_header = !fs::exists(p) || fs::file_size(p) == 0;
    std::ofstream out(csv_path, std::ios::app);
    if (!out.is_open()) return false;

    if (write_header) {
        out << "timestamp_utc,git_commit,gpu_name,sm_arch,sm_count,"
               "peak_fp32_tflops,peak_hbm_gbps,"
               "batch,heads,seq_len,head_dim,br,bc,causal,"
               "latency_min_ms,latency_p50_ms,latency_p99_ms,"
               "achieved_gflops,pct_peak_fp32,"
               "achieved_hbm_gbps,pct_peak_hbm_bw,"
               "arithmetic_intensity,max_abs_err,max_rel_err\n";
    }

    out << std::fixed << std::setprecision(4)
        << current_iso8601_utc() << ","
        << query_git_commit_hash() << ","
        << dev.gpu_name << ","
        << "sm_" << dev.sm_major << dev.sm_minor << ","
        << dev.sm_count << ","
        << dev.peak_fp32_tflops << ","
        << dev.peak_hbm_bw_gbps << ","
        << rec.batch << ","
        << rec.heads << ","
        << rec.seq_len << ","
        << rec.head_dim << ","
        << rec.br << ","
        << rec.bc << ","
        << (rec.is_causal ? "true" : "false") << ","
        << std::setprecision(5)
        << rec.latency_min_ms << ","
        << rec.latency_p50_ms << ","
        << rec.latency_p99_ms << ","
        << std::setprecision(2)
        << rec.achieved_gflops << ","
        << rec.pct_peak_fp32 << ","
        << rec.achieved_hbm_gbps << ","
        << rec.pct_peak_hbm_bw << ","
        << rec.arithmetic_intensity << ","
        << std::scientific << std::setprecision(4)
        << rec.max_abs_err << ","
        << rec.max_rel_err << "\n";

    return true;
}

} // namespace sidewinder
