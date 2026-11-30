#include "attention.h"
#include "embeddings.h"
#include "model_config.h"
#include "experiment_config.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
bool all_finite(const Tensor<T>& t) {
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!numeric_utils::is_finite(t[i])) {
            return false;
        }
    }
    return true;
}

struct ErrorStats {
    double max_abs_err = 0.0;
    double rmse = 0.0;
};

template <typename T>
ErrorStats compare_tensors(
    const Tensor<T>& approx,
    const Tensor<Reference_Type>& ref
) {
    ErrorStats stats;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < approx.size(); ++i) {
        const double diff =
            std::abs(numeric_utils::to_double_for_logging(approx[i]) - ref[i]);
        if (diff > stats.max_abs_err) {
            stats.max_abs_err = diff;
        }
        sum_sq += diff * diff;
    }
    stats.rmse = std::sqrt(sum_sq / static_cast<double>(approx.size()));
    return stats;
}

template <typename T>
struct AttentionTestResult {
    bool passed = true;
    AttentionCache<T> cache;
};

template <typename T>
AttentionTestResult<T> run_attention_tests(
    const std::string& label,
    double prob_sum_tol
) {
    AttentionTestResult<T> res;
    std::cout << "\n--- Testing MultiHeadAttention: " << label << " ---\n";

    constexpr std::size_t seq_len = 8;
    constexpr std::size_t d_model = model_config::D_MODEL; // 256
    constexpr std::size_t n_heads = model_config::N_HEADS; // 4

    // Build deterministic embedding input [seq_len, d_model]
    Embeddings<T> emb(
        model_config::VOCAB_SIZE,
        d_model,
        model_config::MAX_SEQ_LEN,
        experiment_config::RANDOM_SEED
    );
    std::vector<std::size_t> tokens_a = {10, 25, 3, 400, 12, 88, 7, 999};
    std::vector<std::size_t> tokens_b = {10, 25, 3, 400, 500, 600, 700, 800}; // Modified from pos 4 onward

    Tensor<T> x_a = emb.forward(tokens_a);
    Tensor<T> x_b = emb.forward(tokens_b);

    MultiHeadAttention<T> mha(
        d_model,
        n_heads,
        experiment_config::RANDOM_SEED + 100,
        model_config::INIT_STDDEV
    );

    Tensor<T> out_a = mha.forward_with_cache(x_a, res.cache);
    Tensor<T> out_b = mha.forward(x_b);

    // 1. Shape & Finiteness
    if (out_a.rank() != 2 || out_a.dimension(0) != seq_len || out_a.dimension(1) != d_model) {
        std::cout << "  [FAIL] Unexpected output shape\n";
        res.passed = false;
        return res;
    }
    if (!all_finite(out_a) || !all_finite(res.cache.scaled_scores) ||
        !all_finite(res.cache.attention_probs)) {
        std::cout << "  [FAIL] Non-finite values detected in attention\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Output shape (" << seq_len << " x " << d_model
              << ") & all intermediates finite\n";

    // 2. Causal Masking Check A: Future attention probabilities must be strictly 0
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t head_stride = h * seq_len * seq_len;
        for (std::size_t i = 0; i < seq_len; ++i) {
            double row_sum = 0.0;
            for (std::size_t j = 0; j < seq_len; ++j) {
                const T prob = res.cache.attention_probs[head_stride + i * seq_len + j];
                if (j > i) {
                    if (!(prob == T(0))) {
                        std::cout << "  [FAIL] Non-zero future attention weight at head="
                                  << h << ", i=" << i << ", j=" << j << "\n";
                        res.passed = false;
                        return res;
                    }
                } else {
                    if (prob < T(0)) {
                        std::cout << "  [FAIL] Negative attention probability\n";
                        res.passed = false;
                        return res;
                    }
                    row_sum += numeric_utils::to_double_for_logging(prob);
                }
            }
            if (std::abs(row_sum - 1.0) > prob_sum_tol) {
                std::cout << "  [FAIL] Attention probability row sum=" << row_sum
                          << " at head=" << h << ", i=" << i << "\n";
                res.passed = false;
                return res;
            }
        }
    }
    std::cout << "  [PASS] Upper-triangular causal mask is strictly 0 & rows sum to 1\n";

    // 3. Causal Masking Check B: Modifying tokens at pos >= 4 must NOT alter outputs at pos 0..3
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t d = 0; d < d_model; ++d) {
            if (!(out_a[i * d_model + d] == out_b[i * d_model + d])) {
                std::cout << "  [FAIL] Future token leakage at pos=" << i << ", dim=" << d << "\n";
                res.passed = false;
                return res;
            }
        }
    }
    std::cout << "  [PASS] Strict autoregressive invariance verified (pos 0..3 bit-identical)\n";

    return res;
}

} // namespace

int main() {
    std::cout << "========================================================\n";
    std::cout << "Phase 3B: Multi-Head Causal Self-Attention Verification\n";
    std::cout << "Config: d_model=" << model_config::D_MODEL
              << ", n_heads=" << model_config::N_HEADS
              << ", d_head=" << model_config::D_HEAD << "\n";
    std::cout << "========================================================\n";

    auto ref_res = run_attention_tests<Reference_Type>("Double (Reference)", 1e-9);
    auto fp16_res = run_attention_tests<FP16_Type>("FP16 (sw::universal::half)", 2e-2);
    auto posit16_res = run_attention_tests<Posit16_Type>("Posit16 (posit<16,1>)", 2e-2);

    if (!ref_res.passed || !fp16_res.passed || !posit16_res.passed) {
        std::cerr << "\nAttention verification FAILED.\n";
        return 1;
    }

    struct ComparisonRow {
        std::string stage;
        ErrorStats fp16;
        ErrorStats posit16;
    };

    std::vector<ComparisonRow> rows = {
        {"Q_proj",          compare_tensors(fp16_res.cache.q, ref_res.cache.q),
                            compare_tensors(posit16_res.cache.q, ref_res.cache.q)},
        {"K_proj",          compare_tensors(fp16_res.cache.k, ref_res.cache.k),
                            compare_tensors(posit16_res.cache.k, ref_res.cache.k)},
        {"V_proj",          compare_tensors(fp16_res.cache.v, ref_res.cache.v),
                            compare_tensors(posit16_res.cache.v, ref_res.cache.v)},
        {"Scaled_Scores",   compare_tensors(fp16_res.cache.scaled_scores, ref_res.cache.scaled_scores),
                            compare_tensors(posit16_res.cache.scaled_scores, ref_res.cache.scaled_scores)},
        {"Attention_Probs", compare_tensors(fp16_res.cache.attention_probs, ref_res.cache.attention_probs),
                            compare_tensors(posit16_res.cache.attention_probs, ref_res.cache.attention_probs)},
        {"Context",         compare_tensors(fp16_res.cache.context, ref_res.cache.context),
                            compare_tensors(posit16_res.cache.context, ref_res.cache.context)},
        {"Output_Proj",     compare_tensors(fp16_res.cache.output, ref_res.cache.output),
                            compare_tensors(posit16_res.cache.output, ref_res.cache.output)}
    };

    std::cout << "\n====================================================================\n";
    std::cout << "Deviation vs Double Reference (Full Config d_model=256, n_heads=4)\n";
    std::cout << "====================================================================\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Stage           | FP16 MaxErr  | FP16 RMSE    | Posit16 MaxErr | Posit16 RMSE\n";
    std::cout << "----------------|--------------|--------------|----------------|-------------\n";
    for (const auto& r : rows) {
        std::cout << std::left << std::setw(16) << r.stage << "| "
                  << std::setw(13) << r.fp16.max_abs_err << "| "
                  << std::setw(13) << r.fp16.rmse << "| "
                  << std::setw(15) << r.posit16.max_abs_err << "| "
                  << r.posit16.rmse << "\n";
    }

    // Export CSV for easy external analysis
    std::ofstream csv("report/phase3b_attention_comparison.csv");
    if (csv.is_open()) {
        csv << "stage,fp16_max_abs_err,fp16_rmse,posit16_max_abs_err,posit16_rmse\n";
        csv << std::scientific << std::setprecision(8);
        for (const auto& r : rows) {
            csv << r.stage << ","
                << r.fp16.max_abs_err << "," << r.fp16.rmse << ","
                << r.posit16.max_abs_err << "," << r.posit16.rmse << "\n";
        }
        csv.close();
        std::cout << "\nSaved comparison CSV to: report/phase3b_attention_comparison.csv\n";
    }

    std::cout << "\nALL PHASE 3B MULTI-HEAD CAUSAL ATTENTION TESTS PASSED.\n";
    return 0;
}
