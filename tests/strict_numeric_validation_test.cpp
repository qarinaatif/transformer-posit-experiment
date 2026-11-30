#include "numeric_types.h"
#include "model_config.h"
#include "experiment_config.h"
#include "tensor.h"
#include "softmax.h"
#include "token_embedding.h"
#include "positional_embedding.h"
#include "embeddings.h"
#include "linear.h"
#include "layer_norm.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

template <typename T>
double max_abs_diff_vs_ref(const Tensor<T>& test_t, const Tensor<Reference_Type>& ref_t) {
    double max_err = 0.0;
    for (std::size_t i = 0; i < test_t.size(); ++i) {
        const double diff = std::abs(numeric_utils::to_double_for_logging(test_t[i]) - ref_t[i]);
        if (diff > max_err) {
            max_err = diff;
        }
    }
    return max_err;
}

template <typename T>
double max_abs_diff_vec(const std::vector<T>& test_v, const std::vector<Reference_Type>& ref_v) {
    double max_err = 0.0;
    for (std::size_t i = 0; i < test_v.size(); ++i) {
        const double diff = std::abs(numeric_utils::to_double_for_logging(test_v[i]) - ref_v[i]);
        if (diff > max_err) {
            max_err = diff;
        }
    }
    return max_err;
}

template <typename T>
bool all_finite_tensor(const Tensor<T>& t) {
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!numeric_utils::is_finite(t[i])) {
            return false;
        }
    }
    return true;
}

template <typename T>
struct SuiteResult {
    bool passed = true;
    Tensor<T> ln_out;
    Tensor<T> linear_out;
    Tensor<T> emb_out;
    std::vector<T> softmax_out;
    Tensor<T> matmul_out;
};

template <typename T>
SuiteResult<T> run_component_suite(const std::string& label, double tol_norm) {
    SuiteResult<T> res;
    std::cout << "\n--- Testing Type: " << label
              << " (nbits=" << sizeof(T) * 8 << ") ---\n";

    // 1. Verify LayerNorm epsilon and AdamW epsilon do not underflow to 0
    const T ln_eps = T(model_config::LAYER_NORM_EPS);
    const T adam_eps = T(experiment_config::ADAM_EPSILON);
    if (!(ln_eps > T(0)) || !(adam_eps > T(0))) {
        std::cout << "  [FAIL] Epsilon underflowed to zero!\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Epsilon representation: LN_eps="
              << numeric_utils::to_double_for_logging(ln_eps)
              << ", Adam_eps="
              << numeric_utils::to_double_for_logging(adam_eps) << "\n";

    // 2. Tensor & Matmul
    Tensor<T> A({2, 3});
    Tensor<T> B({3, 2});
    const double a_vals[6] = {0.5, -1.25, 2.0, 1.5, 0.25, -0.75};
    const double b_vals[6] = {1.0, 0.5, -0.5, 2.0, 1.25, -1.5};
    for (std::size_t i = 0; i < 6; ++i) {
        A[i] = T(a_vals[i]);
        B[i] = T(b_vals[i]);
    }
    res.matmul_out = matmul(A, B);
    if (!all_finite_tensor(res.matmul_out)) {
        std::cout << "  [FAIL] Non-finite values in matmul\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Tensor & Matmul finite\n";

    // 3. Softmax
    std::vector<T> logits = {T(1.5), T(-0.5), T(2.25), T(0.0)};
    res.softmax_out = softmax(logits);
    T prob_sum = T(0);
    for (const T& p : res.softmax_out) {
        if (!numeric_utils::is_finite(p) || !(p >= T(0))) {
            std::cout << "  [FAIL] Invalid softmax probability\n";
            res.passed = false;
            return res;
        }
        prob_sum += p;
    }
    if (std::abs(numeric_utils::to_double_for_logging(prob_sum) - 1.0) > tol_norm) {
        std::cout << "  [FAIL] Softmax sum deviated: "
                  << numeric_utils::to_double_for_logging(prob_sum) << "\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Softmax sum="
              << numeric_utils::to_double_for_logging(prob_sum) << "\n";

    // 4. Embeddings (Token + Positional)
    Embeddings<T> embeddings(
        model_config::VOCAB_SIZE,
        16,
        model_config::MAX_SEQ_LEN,
        experiment_config::RANDOM_SEED
    );
    std::vector<std::size_t> tokens = {0, 42, 123, 9999};
    res.emb_out = embeddings.forward(tokens);
    if (!all_finite_tensor(res.emb_out)) {
        std::cout << "  [FAIL] Non-finite values in Embeddings\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Embeddings forward ("
              << res.emb_out.dimension(0) << "x" << res.emb_out.dimension(1) << ")\n";

    // 5. Linear Layer (GPT-1 INIT_STDDEV = 0.02)
    Linear<T> linear(16, 16, experiment_config::RANDOM_SEED, model_config::INIT_STDDEV);
    res.linear_out = linear.forward(res.emb_out);
    if (!all_finite_tensor(res.linear_out)) {
        std::cout << "  [FAIL] Non-finite values in Linear\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Linear forward ("
              << res.linear_out.dimension(0) << "x" << res.linear_out.dimension(1) << ")\n";

    // 6. LayerNorm on small-scale Linear output (verify exact variance formula: var_in / (var_in + eps))
    LayerNorm<T> ln(16, ln_eps);
    res.ln_out = ln.forward(res.linear_out);
    if (!all_finite_tensor(res.ln_out)) {
        std::cout << "  [FAIL] Non-finite values in LayerNorm\n";
        res.passed = false;
        return res;
    }
    for (std::size_t r = 0; r < res.ln_out.dimension(0); ++r) {
        double in_mean = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            in_mean += numeric_utils::to_double_for_logging(res.linear_out[r * 16 + c]);
        }
        in_mean /= 16.0;
        double in_var = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            const double d = numeric_utils::to_double_for_logging(res.linear_out[r * 16 + c]) - in_mean;
            in_var += d * d;
        }
        in_var /= 16.0;
        const double expected_out_var = in_var / (in_var + model_config::LAYER_NORM_EPS);

        double out_mean = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            out_mean += numeric_utils::to_double_for_logging(res.ln_out[r * 16 + c]);
        }
        out_mean /= 16.0;
        double out_var = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            const double d = numeric_utils::to_double_for_logging(res.ln_out[r * 16 + c]) - out_mean;
            out_var += d * d;
        }
        out_var /= 16.0;
        if (std::abs(out_mean) > tol_norm || std::abs(out_var - expected_out_var) > tol_norm) {
            std::cout << "  [FAIL] LayerNorm stats out of tolerance: mean="
                      << out_mean << ", var=" << out_var
                      << " (expected " << expected_out_var << ")\n";
            res.passed = false;
            return res;
        }
    }
    std::cout << "  [PASS] LayerNorm forward on Linear output (matches var_in / (var_in + eps))\n";

    // 6b. LayerNorm on unit-scale inputs (verify mean ~= 0 and variance ~= 1)
    Tensor<T> unit_in({2, 16});
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 16; ++c) {
            unit_in[r * 16 + c] = T(static_cast<double>(c + r) * 0.5 - 3.5);
        }
    }
    Tensor<T> unit_ln = ln.forward(unit_in);
    for (std::size_t r = 0; r < 2; ++r) {
        double in_mean = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            in_mean += numeric_utils::to_double_for_logging(unit_in[r * 16 + c]);
        }
        in_mean /= 16.0;
        double in_var = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            const double d = numeric_utils::to_double_for_logging(unit_in[r * 16 + c]) - in_mean;
            in_var += d * d;
        }
        in_var /= 16.0;
        const double expected_unit_var = in_var / (in_var + model_config::LAYER_NORM_EPS);

        double out_mean = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            out_mean += numeric_utils::to_double_for_logging(unit_ln[r * 16 + c]);
        }
        out_mean /= 16.0;
        double out_var = 0.0;
        for (std::size_t c = 0; c < 16; ++c) {
            const double d = numeric_utils::to_double_for_logging(unit_ln[r * 16 + c]) - out_mean;
            out_var += d * d;
        }
        out_var /= 16.0;
        if (std::abs(out_mean) > tol_norm || std::abs(out_var - expected_unit_var) > tol_norm) {
            std::cout << "  [FAIL] LayerNorm unit-scale stats out of tolerance: mean="
                      << out_mean << ", var=" << out_var
                      << " (expected " << expected_unit_var << ")\n";
            res.passed = false;
            return res;
        }
    }
    std::cout << "  [PASS] LayerNorm forward on unit-scale inputs (zero mean & unit variance)\n";

    // 7. Elementary math operations needed for upcoming GELU & Cross-Entropy Loss
    using std::log;
    using std::tanh;
    const T l_val = log(T(0.25));
    const T t_val = tanh(T(0.75));
    if (!numeric_utils::is_finite(l_val) || !numeric_utils::is_finite(t_val)) {
        std::cout << "  [FAIL] Elementary log/tanh returned non-finite\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Elementary log(0.25)="
              << numeric_utils::to_double_for_logging(l_val)
              << ", tanh(0.75)="
              << numeric_utils::to_double_for_logging(t_val) << "\n";

    return res;
}

} // namespace

int main() {
    std::cout << "========================================================\n";
    std::cout << "Strict Numerical Compatibility & Deviation Report\n";
    std::cout << "FP16 (IEEE binary16) vs Posit16 (es=1) vs Double (Ref)\n";
    std::cout << "========================================================\n";

    static_assert(model_config::D_MODEL == 256);
    static_assert(model_config::N_HEADS == 4);
    static_assert(model_config::N_LAYERS == 4);
    static_assert(model_config::D_FF == 1024);

    // Bit-width verification (Universal types store exact bit arrays)
    std::cout << "Universal type nbits: FP16=" << FP16_Type::nbits
              << ", Posit16=" << Posit16_Type::nbits << "\n";
    if (FP16_Type::nbits != 16 || Posit16_Type::nbits != 16) {
        std::cerr << "Bit-width mismatch!\n";
        return 1;
    }

    auto ref_res = run_component_suite<Reference_Type>("Double (Reference)", 1e-9);
    auto fp16_res = run_component_suite<FP16_Type>("FP16 (sw::universal::half)", 2e-2);
    auto posit16_res = run_component_suite<Posit16_Type>("Posit16 (posit<16,1>)", 2e-2);

    if (!ref_res.passed || !fp16_res.passed || !posit16_res.passed) {
        std::cerr << "\nOne or more strict numeric checks FAILED.\n";
        return 1;
    }

    std::cout << "\n========================================================\n";
    std::cout << "Max Absolute Deviation vs Double Reference\n";
    std::cout << "========================================================\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Component         | FP16 Max Err | Posit16 Max Err\n";
    std::cout << "------------------|--------------|----------------\n";
    std::cout << "Matmul            | "
              << max_abs_diff_vs_ref(fp16_res.matmul_out, ref_res.matmul_out) << "   | "
              << max_abs_diff_vs_ref(posit16_res.matmul_out, ref_res.matmul_out) << "\n";
    std::cout << "Softmax           | "
              << max_abs_diff_vec(fp16_res.softmax_out, ref_res.softmax_out) << "   | "
              << max_abs_diff_vec(posit16_res.softmax_out, ref_res.softmax_out) << "\n";
    std::cout << "Embeddings        | "
              << max_abs_diff_vs_ref(fp16_res.emb_out, ref_res.emb_out) << "   | "
              << max_abs_diff_vs_ref(posit16_res.emb_out, ref_res.emb_out) << "\n";
    std::cout << "Linear            | "
              << max_abs_diff_vs_ref(fp16_res.linear_out, ref_res.linear_out) << "   | "
              << max_abs_diff_vs_ref(posit16_res.linear_out, ref_res.linear_out) << "\n";
    std::cout << "LayerNorm         | "
              << max_abs_diff_vs_ref(fp16_res.ln_out, ref_res.ln_out) << "   | "
              << max_abs_diff_vs_ref(posit16_res.ln_out, ref_res.ln_out) << "\n";

    std::cout << "\nALL STRICT FP16, POSIT16, AND DOUBLE CHECKS PASSED.\n";
    return 0;
}
