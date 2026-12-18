#include <sidewinder/flash_fwd.cuh>
#include <sidewinder/sgemm.cuh>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <vector>

namespace sidewinder {

// =============================================================================
// Off-Hot-Path Exact FP32 CPU Reference for SGEMM
// Computes: C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N]
// =============================================================================
void sgemm_reference_cpu_fp32(
    const float* a_host,
    const float* b_host,
    float* c_ref_host,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha,
    float beta
) {
    for (int32_t row = 0; row < m; ++row) {
        for (int32_t col = 0; col < n; ++col) {
            double acc = 0.0;
            const float* a_row = a_host + static_cast<size_t>(row) * k;
            for (int32_t kk = 0; kk < k; ++kk) {
                acc += static_cast<double>(a_row[kk]) *
                       static_cast<double>(b_host[static_cast<size_t>(kk) * n + col]);
            }
            const size_t c_idx = static_cast<size_t>(row) * n + col;
            const double prev = (beta != 0.0f) ? static_cast<double>(beta) * c_ref_host[c_idx] : 0.0;
            c_ref_host[c_idx] = static_cast<float>(static_cast<double>(alpha) * acc + prev);
        }
    }
}

// =============================================================================
// Off-Hot-Path Exact FP32 CPU Reference for Scaled Dot-Product Attention
// Computes: O[b, h, i, :] = softmax_j( (Q[b, h, i, :] . K[b, h, j, :]) / sqrt(d) ) @ V[b, h, j, :]
// =============================================================================
void flash_attn_reference_cpu_fp32(
    const float* q_host,
    const float* k_host,
    const float* v_host,
    float* o_ref_fp32,
    int32_t batch_size,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    bool is_causal
) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<size_t>(seq_len), 0.0f);

    for (int32_t b = 0; b < batch_size; ++b) {
        for (int32_t h = 0; h < num_heads; ++h) {
            const int64_t bh_base =
                (static_cast<int64_t>(b) * num_heads + h) *
                static_cast<int64_t>(seq_len) * head_dim;

            const float* q_bh = q_host + bh_base;
            const float* k_bh = k_host + bh_base;
            const float* v_bh = v_host + bh_base;
            float* o_bh       = o_ref_fp32 + bh_base;

            for (int32_t i = 0; i < seq_len; ++i) {
                const float* q_row = q_bh + static_cast<int64_t>(i) * head_dim;
                float row_max = -FLT_MAX;

                const int32_t max_j = is_causal ? (i + 1) : seq_len;
                for (int32_t j = 0; j < max_j; ++j) {
                    const float* k_row = k_bh + static_cast<int64_t>(j) * head_dim;
                    double dot = 0.0;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
                    }
                    const float s = static_cast<float>(dot) * scale;
                    scores[static_cast<size_t>(j)] = s;
                    if (s > row_max) {
                        row_max = s;
                    }
                }

                double row_sum = 0.0;
                for (int32_t j = 0; j < max_j; ++j) {
                    const double p = std::exp(static_cast<double>(scores[static_cast<size_t>(j)] - row_max));
                    scores[static_cast<size_t>(j)] = static_cast<float>(p);
                    row_sum += p;
                }

                const double inv_sum = (row_sum > 0.0) ? (1.0 / row_sum) : 0.0;
                float* o_row = o_bh + static_cast<int64_t>(i) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) {
                    o_row[d] = 0.0f;
                }

                for (int32_t j = 0; j < max_j; ++j) {
                    const double p_norm = static_cast<double>(scores[static_cast<size_t>(j)]) * inv_sum;
                    const float* v_row = v_bh + static_cast<int64_t>(j) * head_dim;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        o_row[d] += static_cast<float>(p_norm * static_cast<double>(v_row[d]));
                    }
                }
            }
        }
    }
}

ValidationMetrics compare_against_reference_fp32(
    const float* got_host,
    const float* ref_host,
    size_t total_elements,
    double abs_tol,
    double rel_tol
) {
    ValidationMetrics m{};
    if (total_elements == 0) {
        m.passed = true;
        return m;
    }

    double sum_abs = 0.0;
    double sum_sq  = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;

    for (size_t idx = 0; idx < total_elements; ++idx) {
        const double got = static_cast<double>(got_host[idx]);
        const double ref = static_cast<double>(ref_host[idx]);
        if (std::isnan(got) || std::isinf(got)) {
            m.max_abs_err = std::numeric_limits<double>::infinity();
            m.max_rel_err = std::numeric_limits<double>::infinity();
            m.passed = false;
            return m;
        }
        const double abs_err = std::abs(got - ref);
        const double rel_err = abs_err / std::max(std::abs(ref), 1.0e-6);
        if (abs_err > max_abs) max_abs = abs_err;
        if (rel_err > max_rel) max_rel = rel_err;
        sum_abs += abs_err;
        sum_sq  += abs_err * abs_err;
    }

    m.max_abs_err  = max_abs;
    m.max_rel_err  = max_rel;
    m.mean_abs_err = sum_abs / static_cast<double>(total_elements);
    m.rmse         = std::sqrt(sum_sq / static_cast<double>(total_elements));
    m.passed       = (m.max_abs_err <= abs_tol) || (m.max_rel_err <= rel_tol);
    return m;
}

} // namespace sidewinder
