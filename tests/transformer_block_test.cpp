#include "embeddings.h"
#include "feed_forward.h"
#include "transformer_block.h"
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
struct BlockTestResult {
    bool passed = true;
    FeedForwardCache<T> ffn_standalone_cache;
    TransformerBlockCache<T> block_cache;
};

template <typename T>
BlockTestResult<T> run_block_tests(const std::string& label, double tol) {
    BlockTestResult<T> res;
    std::cout << "\n--- Testing FeedForward & TransformerBlock: " << label << " ---\n";

    // 1. GELU mathematical & extreme-input behavior
    const T g0 = gelu_scalar(T(0.0));
    const T gp = gelu_scalar(T(2.0));
    const T gn = gelu_scalar(T(-2.0));
    const T g_hi = gelu_scalar(T(50.0));
    const T g_lo = gelu_scalar(T(-50.0));

    if (!(g0 == T(0.0)) ||
        !numeric_utils::is_finite(gp) ||
        !numeric_utils::is_finite(gn) ||
        !numeric_utils::is_finite(g_hi) ||
        !numeric_utils::is_finite(g_lo)) {
        std::cout << "  [FAIL] GELU returned non-finite or non-zero at 0\n";
        res.passed = false;
        return res;
    }
    if (std::abs(numeric_utils::to_double_for_logging(gp) - 1.95459769) > tol ||
        std::abs(numeric_utils::to_double_for_logging(g_hi) - 50.0) > tol ||
        std::abs(numeric_utils::to_double_for_logging(g_lo) - 0.0) > tol) {
        std::cout << "  [FAIL] GELU values out of tolerance\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] GELU(0)=0, GELU(2)="
              << numeric_utils::to_double_for_logging(gp)
              << ", GELU(50)=" << numeric_utils::to_double_for_logging(g_hi)
              << ", GELU(-50)=" << numeric_utils::to_double_for_logging(g_lo) << "\n";

    // 2. Embeddings input [seq_len=8, d_model=256]
    constexpr std::size_t seq_len = 8;
    constexpr std::size_t d_model = model_config::D_MODEL;
    constexpr std::size_t n_heads = model_config::N_HEADS;
    constexpr std::size_t d_ff = model_config::D_FF;

    Embeddings<T> emb(
        model_config::VOCAB_SIZE,
        d_model,
        model_config::MAX_SEQ_LEN,
        experiment_config::RANDOM_SEED
    );

    std::vector<std::size_t> tokens_a = {10, 25, 3, 400, 12, 88, 7, 999};
    std::vector<std::size_t> tokens_b = {10, 25, 3, 400, 500, 600, 700, 800};

    Tensor<T> x_a = emb.forward(tokens_a);
    Tensor<T> x_b = emb.forward(tokens_b);

    // 3. Standalone FeedForward test
    FeedForward<T> ffn(
        d_model,
        d_ff,
        experiment_config::RANDOM_SEED + 200,
        model_config::INIT_STDDEV
    );
    Tensor<T> ffn_out = ffn.forward_with_cache(x_a, res.ffn_standalone_cache);
    if (ffn_out.dimension(0) != seq_len || ffn_out.dimension(1) != d_model ||
        !all_finite(ffn_out) || !all_finite(res.ffn_standalone_cache.gelu_out)) {
        std::cout << "  [FAIL] FeedForward shape or finiteness check failed\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] FeedForward forward (" << seq_len << "x" << d_ff
              << " -> " << seq_len << "x" << d_model << ") finite\n";

    // 4. Full GPT-2-style Pre-LN TransformerBlock test
    TransformerBlock<T> block(
        d_model,
        n_heads,
        d_ff,
        experiment_config::RANDOM_SEED + 300,
        model_config::INIT_STDDEV,
        model_config::LAYER_NORM_EPS
    );

    Tensor<T> block_out_a = block.forward_with_cache(x_a, res.block_cache);
    Tensor<T> block_out_b = block.forward(x_b);

    if (block_out_a.dimension(0) != seq_len || block_out_a.dimension(1) != d_model ||
        !all_finite(block_out_a) || !all_finite(res.block_cache.ln1_out) ||
        res.block_cache.attn_cache.attention_dropout.active ||
        res.block_cache.attn_residual_dropout.active ||
        res.block_cache.ffn_residual_dropout.active) {
        std::cout << "  [FAIL] TransformerBlock shape or finiteness check failed\n";
        res.passed = false;
        return res;
    }
    Tensor<T> normalized_input = block.ln1().forward(x_a);
    Tensor<T> expected_attn = block.attention().forward(normalized_input);
    Tensor<T> expected_residual1 = x_a + expected_attn;
    Tensor<T> normalized_residual = block.ln2().forward(expected_residual1);
    Tensor<T> expected_ffn = block.feed_forward().forward(normalized_residual);
    Tensor<T> expected_output = expected_residual1 + expected_ffn;
    for (std::size_t i = 0; i < block_out_a.size(); ++i) {
        if (!(block_out_a[i] == expected_output[i])) {
            std::cout << "  [FAIL] TransformerBlock does not follow Pre-LN order\n";
            res.passed = false;
            return res;
        }
    }
    std::cout << "  [PASS] TransformerBlock follows Pre-LN order and is finite\n";

    // 5. Causal invariance across the entire block (pos 0..3 must be bit-identical)
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t d = 0; d < d_model; ++d) {
            if (!(block_out_a[i * d_model + d] == block_out_b[i * d_model + d])) {
                std::cout << "  [FAIL] Causal leakage across TransformerBlock at pos="
                          << i << ", dim=" << d << "\n";
                res.passed = false;
                return res;
            }
        }
    }
    std::cout << "  [PASS] Strict autoregressive invariance across full TransformerBlock\n";

    TransformerBlock<T> training_block(
        d_model,
        n_heads,
        d_ff,
        experiment_config::RANDOM_SEED + 400,
        model_config::INIT_STDDEV,
        model_config::LAYER_NORM_EPS,
        model_config::DROPOUT_RATE
    );
    TransformerBlockCache<T> training_cache;
    const Tensor<T> training_out =
        training_block.forward_with_cache(x_a, training_cache, true);
    TransformerBlockGrads<T> training_grads(d_model, d_ff);
    const Tensor<T> input_grad = training_block.backward(
        training_cache,
        Tensor<T>({seq_len, d_model}, T(1)),
        training_grads
    );
    const auto has_kept_and_dropped_values = [](const DropoutCache<T>& dropout) {
        bool has_kept = false;
        bool has_dropped = false;
        for (const std::uint8_t keep : dropout.keep) {
            has_kept = has_kept || keep != 0;
            has_dropped = has_dropped || keep == 0;
        }
        return has_kept && has_dropped;
    };
    if (!all_finite(training_out) || !all_finite(input_grad) ||
        !training_cache.attn_cache.attention_dropout.active ||
        !training_cache.attn_residual_dropout.active ||
        !training_cache.ffn_residual_dropout.active ||
        !has_kept_and_dropped_values(
            training_cache.attn_cache.attention_dropout
        ) ||
        !has_kept_and_dropped_values(
            training_cache.attn_residual_dropout
        ) ||
        !has_kept_and_dropped_values(
            training_cache.ffn_residual_dropout
        )) {
        std::cout << "  [FAIL] Training dropout forward/backward check failed\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Training dropout is active and backward is finite\n";

    return res;
}

} // namespace

int main() {
    std::cout << "========================================================\n";
    std::cout << "Phase 3C: FeedForward (GELU) & Pre-LN TransformerBlock\n";
    std::cout << "Config: d_model=" << model_config::D_MODEL
              << ", n_heads=" << model_config::N_HEADS
              << ", d_ff=" << model_config::D_FF << "\n";
    std::cout << "========================================================\n";

    auto ref_res = run_block_tests<Reference_Type>("Double (Reference)", 1e-6);
    auto fp16_res = run_block_tests<FP16_Type>("FP16 (sw::universal::half)", 5e-2);
    auto posit16_res = run_block_tests<Posit16_Type>("Posit16 (posit<16,1>)", 5e-2);

    if (!ref_res.passed || !fp16_res.passed || !posit16_res.passed) {
        std::cerr << "\nPhase 3C verification FAILED.\n";
        return 1;
    }

    struct ComparisonRow {
        std::string stage;
        ErrorStats fp16;
        ErrorStats posit16;
    };

    std::vector<ComparisonRow> rows = {
        {"FFN_FC1",          compare_tensors(fp16_res.ffn_standalone_cache.fc1_out, ref_res.ffn_standalone_cache.fc1_out),
                             compare_tensors(posit16_res.ffn_standalone_cache.fc1_out, ref_res.ffn_standalone_cache.fc1_out)},
        {"FFN_GELU",         compare_tensors(fp16_res.ffn_standalone_cache.gelu_out, ref_res.ffn_standalone_cache.gelu_out),
                             compare_tensors(posit16_res.ffn_standalone_cache.gelu_out, ref_res.ffn_standalone_cache.gelu_out)},
        {"FFN_FC2_Out",      compare_tensors(fp16_res.ffn_standalone_cache.output, ref_res.ffn_standalone_cache.output),
                             compare_tensors(posit16_res.ffn_standalone_cache.output, ref_res.ffn_standalone_cache.output)},
        {"Block_Attn_Out",   compare_tensors(fp16_res.block_cache.attn_cache.output, ref_res.block_cache.attn_cache.output),
                             compare_tensors(posit16_res.block_cache.attn_cache.output, ref_res.block_cache.attn_cache.output)},
        {"Block_PreLN1",     compare_tensors(fp16_res.block_cache.ln1_out, ref_res.block_cache.ln1_out),
                             compare_tensors(posit16_res.block_cache.ln1_out, ref_res.block_cache.ln1_out)},
        {"Block_FFN_Out",    compare_tensors(fp16_res.block_cache.ffn_cache.output, ref_res.block_cache.ffn_cache.output),
                             compare_tensors(posit16_res.block_cache.ffn_cache.output, ref_res.block_cache.ffn_cache.output)},
        {"Block_PreLN2",     compare_tensors(fp16_res.block_cache.ln2_out, ref_res.block_cache.ln2_out),
                             compare_tensors(posit16_res.block_cache.ln2_out, ref_res.block_cache.ln2_out)}
    };

    std::cout << "\n====================================================================\n";
    std::cout << "Deviation vs Double Reference (Full Config d_model=256, d_ff=1024)\n";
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

    std::ofstream csv("report/phase3c_block_comparison.csv");
    if (csv.is_open()) {
        csv << "stage,fp16_max_abs_err,fp16_rmse,posit16_max_abs_err,posit16_rmse\n";
        csv << std::scientific << std::setprecision(8);
        for (const auto& r : rows) {
            csv << r.stage << ","
                << r.fp16.max_abs_err << "," << r.fp16.rmse << ","
                << r.posit16.max_abs_err << "," << r.posit16.rmse << "\n";
        }
        csv.close();
        std::cout << "\nSaved comparison CSV to: report/phase3c_block_comparison.csv\n";
    }

    std::cout << "\nALL PHASE 3C FEEDFORWARD & TRANSFORMER BLOCK TESTS PASSED.\n";
    return 0;
}
