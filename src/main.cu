#include <sidewinder/config.cuh>
#include <sidewinder/flash_fwd.cuh>
#include <sidewinder/provenance.h>
#include <sidewinder/sgemm.cuh>

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

struct CliOptions {
    std::string mode{"sgemm"};        // "sgemm" | "flash"
    std::string kernel{"cublas"};     // sgemm: "naive" | "tiled" | "vec4" | "cublas" | "all"
    // SGEMM dimensions
    int32_t m{1024};
    int32_t n{1024};
    int32_t k{1024};
    // FlashAttention dimensions
    int32_t batch{2};
    int32_t heads{8};
    int32_t seq_len{1024};
    int32_t head_dim{64};
    bool causal{false};
    // Common options
    int32_t warmup{10};
    int32_t iters{50};
    bool check{false};
    bool check_cpu{false};
    std::string output_csv{};
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --mode <sgemm|flash>        Benchmark/verify track (default: sgemm)\n"
        "  --kernel <name>             SGEMM kernel: naive|tiled|vec4|cublas|all (default: cublas)\n"
        "  --m <int> --n <int> --k <int>  SGEMM matrix dims (default: 1024 1024 1024)\n"
        "  --batch <int>               FlashAttention batch B (default: 2)\n"
        "  --heads <int>               FlashAttention heads H (default: 8)\n"
        "  --seq-len <int>             FlashAttention seq length N (default: 1024)\n"
        "  --head-dim <int>            FlashAttention head dim d in {64,128} (default: 64)\n"
        "  --causal                    Enable causal masking for FlashAttention\n"
        "  --warmup <int>              Warmup iterations (default: 10)\n"
        "  --iters <int>               Timed iterations (default: 50)\n"
        "  --check                     Verify against cuBLAS (sgemm) or CPU ref (flash)\n"
        "  --check-cpu                 Force exact FP32 CPU reference check for SGEMM (slow on large M/N/K)\n"
        "  --output <path>             Append provenance telemetry row to CSV\n"
        "  --help                      Show this help message\n",
        prog
    );
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_int = [&]() -> int32_t {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing integer argument after %s\n", arg.c_str());
                std::exit(EXIT_FAILURE);
            }
            return static_cast<int32_t>(std::atoi(argv[++i]));
        };
        auto next_str = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing string argument after %s\n", arg.c_str());
                std::exit(EXIT_FAILURE);
            }
            return std::string(argv[++i]);
        };

        if (arg == "--mode") opts.mode = next_str();
        else if (arg == "--kernel") opts.kernel = next_str();
        else if (arg == "--m") opts.m = next_int();
        else if (arg == "--n") opts.n = next_int();
        else if (arg == "--k") opts.k = next_int();
        else if (arg == "--batch") opts.batch = next_int();
        else if (arg == "--heads") opts.heads = next_int();
        else if (arg == "--seq-len") opts.seq_len = next_int();
        else if (arg == "--head-dim") opts.head_dim = next_int();
        else if (arg == "--warmup") opts.warmup = next_int();
        else if (arg == "--iters") opts.iters = next_int();
        else if (arg == "--causal") opts.causal = true;
        else if (arg == "--check") opts.check = true;
        else if (arg == "--check-cpu") { opts.check = true; opts.check_cpu = true; }
        else if (arg == "--output") opts.output_csv = next_str();
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); std::exit(EXIT_SUCCESS); }
        else {
            std::fprintf(stderr, "Unknown CLI argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    return opts;
}

template <typename LaunchFn>
std::vector<double> time_kernel_rounds(
    LaunchFn&& launch_fn,
    float* d_out,
    size_t out_bytes,
    int32_t warmup,
    int32_t iters
) {
    for (int32_t w = 0; w < warmup; ++w) {
        SW_CUDA_CHECK(cudaMemset(d_out, 0, out_bytes));
        SW_CUDA_CHECK(launch_fn());
    }
    SW_CUDA_CHECK(cudaDeviceSynchronize());

    const int32_t num_iters = std::max(1, iters);
    std::vector<double> latencies_ms(static_cast<size_t>(num_iters), 0.0);

    cudaEvent_t start_ev{};
    cudaEvent_t stop_ev{};
    SW_CUDA_CHECK(cudaEventCreate(&start_ev));
    SW_CUDA_CHECK(cudaEventCreate(&stop_ev));

    for (int32_t i = 0; i < num_iters; ++i) {
        // Reset output buffer strictly outside [start, stop] before every round
        SW_CUDA_CHECK(cudaMemset(d_out, 0, out_bytes));
        SW_CUDA_CHECK(cudaEventRecord(start_ev));
        SW_CUDA_CHECK(launch_fn());
        SW_CUDA_CHECK(cudaEventRecord(stop_ev));
        SW_CUDA_CHECK(cudaEventSynchronize(stop_ev));

        float ms = 0.0f;
        SW_CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        latencies_ms[static_cast<size_t>(i)] = static_cast<double>(ms);
    }

    SW_CUDA_CHECK(cudaEventDestroy(start_ev));
    SW_CUDA_CHECK(cudaEventDestroy(stop_ev));
    std::sort(latencies_ms.begin(), latencies_ms.end());
    return latencies_ms;
}

int run_sgemm_mode(const CliOptions& opts, const sidewinder::DeviceProvenance& dev) {
    const size_t elems_a = static_cast<size_t>(opts.m) * opts.k;
    const size_t elems_b = static_cast<size_t>(opts.k) * opts.n;
    const size_t elems_c = static_cast<size_t>(opts.m) * opts.n;

    std::vector<float> h_A(elems_a);
    std::vector<float> h_B(elems_b);
    std::vector<float> h_C(elems_c, 0.0f);
    std::vector<float> h_C_ref(elems_c, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float& x : h_A) x = dist(rng);
    for (float& x : h_B) x = dist(rng);

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;
    SW_CUDA_CHECK(cudaMalloc(&d_A, elems_a * sizeof(float)));
    SW_CUDA_CHECK(cudaMalloc(&d_B, elems_b * sizeof(float)));
    SW_CUDA_CHECK(cudaMalloc(&d_C, elems_c * sizeof(float)));
    SW_CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), elems_a * sizeof(float), cudaMemcpyHostToDevice));
    SW_CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), elems_b * sizeof(float), cudaMemcpyHostToDevice));

    sidewinder::SgemmParams params{};
    params.a_ptr = d_A;
    params.b_ptr = d_B;
    params.c_ptr = d_C;
    params.m = opts.m;
    params.n = opts.n;
    params.k = opts.k;

    const double total_flops = sidewinder::compute_sgemm_flops(opts.m, opts.n, opts.k);
    const double comp_bytes = sidewinder::compute_sgemm_compulsory_bytes(opts.m, opts.n, opts.k);
    const double arith_intensity = (comp_bytes > 0.0) ? (total_flops / comp_bytes) : 0.0;

    // Always time cuBLAS baseline so we can report % cuBLAS parity
    const auto cublas_lats = time_kernel_rounds(
        [&]() { return sidewinder::launch_cublas_sgemm(params); },
        d_C, elems_c * sizeof(float), opts.warmup, opts.iters
    );
    const double cublas_p50_ms = cublas_lats[cublas_lats.size() / 2];
    const double cublas_gflops = (total_flops / (cublas_p50_ms * 1.0e-3)) / 1.0e9;
    SW_CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C, elems_c * sizeof(float), cudaMemcpyDeviceToHost));

    if (opts.check_cpu) {
        sidewinder::sgemm_reference_cpu_fp32(
            h_A.data(), h_B.data(), h_C_ref.data(), opts.m, opts.n, opts.k
        );
    }

    std::vector<std::string> targets;
    if (opts.kernel == "all") {
        targets = {"cublas", "naive", "tiled", "vec4"};
    } else {
        targets = {opts.kernel};
    }

    bool all_passed = true;
    for (const std::string& kname : targets) {
        std::vector<double> lats;
        if (kname == "cublas") {
            lats = cublas_lats;
            h_C = h_C_ref;
        } else {
            sidewinder::SgemmVariant var = sidewinder::SgemmVariant::Naive;
            if (kname == "tiled") var = sidewinder::SgemmVariant::Tiled2D;
            else if (kname == "vec4") var = sidewinder::SgemmVariant::Vec4Coarsened;
            else if (kname != "naive") {
                std::fprintf(stderr, "Unknown SGEMM kernel '%s'\n", kname.c_str());
                return EXIT_FAILURE;
            }
            lats = time_kernel_rounds(
                [&]() { return sidewinder::launch_sgemm(var, params); },
                d_C, elems_c * sizeof(float), opts.warmup, opts.iters
            );
            SW_CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, elems_c * sizeof(float), cudaMemcpyDeviceToHost));
        }

        const double lat_min = lats.front();
        const double lat_p50 = lats[lats.size() / 2];
        const double lat_p99 = lats[std::min<size_t>(lats.size() - 1, (lats.size() * 99) / 100)];
        const double gflops = (total_flops / (lat_p50 * 1.0e-3)) / 1.0e9;
        const double pct_cublas = (cublas_gflops > 0.0) ? (100.0 * gflops / cublas_gflops) : 0.0;
        const double pct_peak = (dev.peak_fp32_tflops > 0.0)
            ? (100.0 * (gflops / 1.0e3) / dev.peak_fp32_tflops) : 0.0;

        sidewinder::ValidationMetrics val{};
        if (opts.check) {
            val = sidewinder::compare_against_reference_fp32(
                h_C.data(), h_C_ref.data(), elems_c, 1.0e-3, 1.0e-4
            );
            if (!val.passed) all_passed = false;
        }

        std::printf(" [SGEMM %-7s] M=%d N=%d K=%d | p50=%.4f ms | %.1f GFLOPS (%.1f%% cuBLAS, %.1f%% FP32 peak)",
                    kname.c_str(), opts.m, opts.n, opts.k, lat_p50, gflops, pct_cublas, pct_peak);
        if (opts.check) {
            std::printf(" | %s (max_abs=%.2e, max_rel=%.2e)",
                        val.passed ? "PASS" : "FAIL", val.max_abs_err, val.max_rel_err);
        }
        std::printf("\n");

        if (!opts.output_csv.empty()) {
            sidewinder::SgemmBenchmarkRecord rec{};
            rec.kernel_name = kname;
            rec.m = opts.m;
            rec.n = opts.n;
            rec.k = opts.k;
            rec.latency_min_ms = lat_min;
            rec.latency_p50_ms = lat_p50;
            rec.latency_p99_ms = lat_p99;
            rec.achieved_gflops = gflops;
            rec.cublas_gflops = cublas_gflops;
            rec.pct_cublas = pct_cublas;
            rec.pct_peak_fp32 = pct_peak;
            rec.arithmetic_intensity = arith_intensity;
            rec.max_abs_err = val.max_abs_err;
            rec.max_rel_err = val.max_rel_err;
            sidewinder::append_sgemm_csv(opts.output_csv, dev, rec);
        }
    }

    SW_CUDA_CHECK(cudaFree(d_A));
    SW_CUDA_CHECK(cudaFree(d_B));
    SW_CUDA_CHECK(cudaFree(d_C));
    return (opts.check && !all_passed) ? EXIT_FAILURE : EXIT_SUCCESS;
}

int run_flash_mode(const CliOptions& opts, const sidewinder::DeviceProvenance& dev) {
    if (opts.head_dim != 64 && opts.head_dim != 128) {
        std::fprintf(stderr, "[sidewinder] Error: --head-dim must be 64 or 128 (got %d)\n", opts.head_dim);
        return EXIT_FAILURE;
    }

    const size_t total_elems = static_cast<size_t>(opts.batch)
                             * static_cast<size_t>(opts.heads)
                             * static_cast<size_t>(opts.seq_len)
                             * static_cast<size_t>(opts.head_dim);
    const size_t tensor_bytes = total_elems * sizeof(float);

    std::vector<float> h_Q(total_elems);
    std::vector<float> h_K(total_elems);
    std::vector<float> h_V(total_elems);
    std::vector<float> h_O(total_elems, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < total_elems; ++i) {
        h_Q[i] = dist(rng);
        h_K[i] = dist(rng);
        h_V[i] = dist(rng);
    }

    float* d_Q = nullptr;
    float* d_K = nullptr;
    float* d_V = nullptr;
    float* d_O = nullptr;
    SW_CUDA_CHECK(cudaMalloc(&d_Q, tensor_bytes));
    SW_CUDA_CHECK(cudaMalloc(&d_K, tensor_bytes));
    SW_CUDA_CHECK(cudaMalloc(&d_V, tensor_bytes));
    SW_CUDA_CHECK(cudaMalloc(&d_O, tensor_bytes));
    SW_CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), tensor_bytes, cudaMemcpyHostToDevice));
    SW_CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), tensor_bytes, cudaMemcpyHostToDevice));
    SW_CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), tensor_bytes, cudaMemcpyHostToDevice));

    sidewinder::FlashAttnParams params{};
    params.q_ptr = d_Q;
    params.k_ptr = d_K;
    params.v_ptr = d_V;
    params.o_ptr = d_O;
    params.batch_size = opts.batch;
    params.num_heads  = opts.heads;
    params.seq_len    = opts.seq_len;
    params.head_dim   = opts.head_dim;
    params.softmax_scale = 1.0f / std::sqrt(static_cast<float>(opts.head_dim));
    params.is_causal  = opts.causal;

    const auto lats = time_kernel_rounds(
        [&]() { return sidewinder::launch_flash_attn_fwd(params); },
        d_O, tensor_bytes, opts.warmup, opts.iters
    );
    SW_CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, tensor_bytes, cudaMemcpyDeviceToHost));

    sidewinder::ValidationMetrics val{};
    if (opts.check) {
        std::vector<float> h_O_ref(total_elems, 0.0f);
        sidewinder::flash_attn_reference_cpu_fp32(
            h_Q.data(), h_K.data(), h_V.data(), h_O_ref.data(),
            opts.batch, opts.heads, opts.seq_len, opts.head_dim, opts.causal
        );
        val = sidewinder::compare_against_reference_fp32(
            h_O.data(), h_O_ref.data(), total_elems, 1.0e-4, 1.0e-4
        );
        std::printf(" [FlashFwd] Check: %s (max_abs=%.3e, max_rel=%.3e, rmse=%.3e)\n",
                    val.passed ? "PASS" : "FAIL", val.max_abs_err, val.max_rel_err, val.rmse);
    }

    const double lat_min = lats.front();
    const double lat_p50 = lats[lats.size() / 2];
    const double lat_p99 = lats[std::min<size_t>(lats.size() - 1, (lats.size() * 99) / 100)];
    const double flops = sidewinder::compute_flash_fwd_flops(
        opts.batch, opts.heads, opts.seq_len, opts.head_dim, opts.causal
    );
    const double bytes = sidewinder::compute_flash_compulsory_hbm_bytes(
        opts.batch, opts.heads, opts.seq_len, opts.head_dim
    );
    const double p50_sec = lat_p50 * 1.0e-3;
    const double gflops = (p50_sec > 0.0) ? (flops / p50_sec) / 1.0e9 : 0.0;
    const double gbps   = (p50_sec > 0.0) ? (bytes / p50_sec) / 1.0e9 : 0.0;
    const double pct_fp32 = (dev.peak_fp32_tflops > 0.0)
        ? (100.0 * (gflops / 1.0e3) / dev.peak_fp32_tflops) : 0.0;
    const double pct_hbm = (dev.peak_hbm_bw_gbps > 0.0)
        ? (100.0 * gbps / dev.peak_hbm_bw_gbps) : 0.0;
    const double ai = (bytes > 0.0) ? (flops / bytes) : 0.0;

    std::printf(" [FlashFwd] B=%d H=%d N=%d d=%d causal=%s | p50=%.4f ms | %.1f GFLOPS (%.1f%% peak) | %.1f GB/s (%.1f%% peak) | AI=%.1f\n",
                opts.batch, opts.heads, opts.seq_len, opts.head_dim, opts.causal ? "true" : "false",
                lat_p50, gflops, pct_fp32, gbps, pct_hbm, ai);

    if (!opts.output_csv.empty()) {
        sidewinder::FlashBenchmarkRecord rec{};
        rec.batch = opts.batch;
        rec.heads = opts.heads;
        rec.seq_len = opts.seq_len;
        rec.head_dim = opts.head_dim;
        rec.br = (opts.head_dim == 64) ? sidewinder::DefaultFlashConfigD64::kBr : sidewinder::DefaultFlashConfigD128::kBr;
        rec.bc = (opts.head_dim == 64) ? sidewinder::DefaultFlashConfigD64::kBc : sidewinder::DefaultFlashConfigD128::kBc;
        rec.is_causal = opts.causal;
        rec.latency_min_ms = lat_min;
        rec.latency_p50_ms = lat_p50;
        rec.latency_p99_ms = lat_p99;
        rec.achieved_gflops = gflops;
        rec.pct_peak_fp32 = pct_fp32;
        rec.achieved_hbm_gbps = gbps;
        rec.pct_peak_hbm_bw = pct_hbm;
        rec.arithmetic_intensity = ai;
        rec.max_abs_err = val.max_abs_err;
        rec.max_rel_err = val.max_rel_err;
        sidewinder::append_flash_csv(opts.output_csv, dev, rec);
    }

    SW_CUDA_CHECK(cudaFree(d_Q));
    SW_CUDA_CHECK(cudaFree(d_K));
    SW_CUDA_CHECK(cudaFree(d_V));
    SW_CUDA_CHECK(cudaFree(d_O));
    return (opts.check && !val.passed) ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    const CliOptions opts = parse_cli(argc, argv);
    const sidewinder::DeviceProvenance dev = sidewinder::query_device_provenance(0);

    std::printf("================================================================================\n");
    std::printf(" [sidewinder v1.0] Portable FP32 CUDA C++ Benchmark & Verification Driver\n");
    std::printf(" GPU: %s (sm_%d%d, %d SMs) | Peak: %.2f TFLOPS FP32, %.1f GB/s HBM\n",
                dev.gpu_name.c_str(), dev.sm_major, dev.sm_minor, dev.sm_count,
                dev.peak_fp32_tflops, dev.peak_hbm_bw_gbps);
    std::printf("================================================================================\n");

    if (opts.mode == "sgemm") {
        return run_sgemm_mode(opts, dev);
    } else if (opts.mode == "flash") {
        return run_flash_mode(opts, dev);
    }

    std::fprintf(stderr, "Unknown --mode '%s' (expected 'sgemm' or 'flash')\n", opts.mode.c_str());
    return EXIT_FAILURE;
}
