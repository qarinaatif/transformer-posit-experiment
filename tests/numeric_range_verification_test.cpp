#include "numeric_types.h"
#include "model_config.h"
#include "experiment_config.h"
#include "layer_norm.h"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

template <typename T>
void test_layernorm_variance_plus_eps(const std::string& label) {
    std::cout << "\n--- LayerNorm (variance + epsilon) Effectiveness: " << label << " ---\n";
    const T eps = T(model_config::LAYER_NORM_EPS);
    const std::vector<double> variances = {0.0, 1e-7, 1e-6, 1e-5, 1e-3, 1.0};

    using std::sqrt;
    for (double v_d : variances) {
        const T var(v_d);
        const T sum = var + eps;
        const T denom = sqrt(sum);
        const bool epsilon_stored =
            eps > T(0) && numeric_utils::is_finite(eps);
        const bool denominator_positive =
            denom > T(0) && numeric_utils::is_finite(denom);
        std::cout << "  var=" << std::scientific << std::setprecision(2) << v_d
                  << " | var_T=" << std::setprecision(4) << double(var)
                  << " | eps_T=" << double(eps)
                  << " (stored=" << (epsilon_stored ? "YES" : "NO") << ")"
                  << " | var+eps=" << double(sum)
                  << " | sqrt(var+eps)=" << double(denom)
                  << " | denominator_positive="
                  << (denominator_positive ? "YES" : "NO")
                  << "\n";
    }

    // A zero epsilon in a no-subnormal format is reported as an arithmetic outcome.
    try {
        LayerNorm<T> ln(4, eps);
        Tensor<T> const_in({1, 4}, T(2.5));
        const Tensor<T> const_out = ln.forward(const_in);
        bool finite = true;
        for (std::size_t i = 0; i < const_out.size(); ++i) {
            if (!numeric_utils::is_finite(const_out[i])) finite = false;
        }
        std::cout << "  Actual LayerNorm::forward on constant input [2.5,2.5,2.5,2.5] -> out[0]="
                  << double(const_out[0]) << " (finite=" << (finite ? "YES" : "NO") << ")\n";
    } catch (const std::exception& error) {
        std::cout << "  Actual LayerNorm::forward raised: " << error.what() << "\n";
    }
}

template <typename T>
void test_adamw_multistep_moments(const std::string& label) {
    std::cout << "\n--- AdamW Repeated Second-Moment & Bias-Correction Check (50 steps): " << label << " ---\n";
    const T beta1(experiment_config::ADAM_BETA1);
    const T beta2(experiment_config::ADAM_BETA2);
    const T one_minus_b1 = T(1) - beta1;
    const T one_minus_b2 = T(1) - beta2;
    const T eps(experiment_config::ADAM_EPSILON);
    const T lr(experiment_config::LEARNING_RATE);

    using std::sqrt;
    const std::vector<double> grad_scales = {1e-2, 1e-3, 5e-4};

    for (double g_val : grad_scales) {
        const T g(g_val);
        T m = T(0);
        T v = T(0);
        T b1_pow = T(1);
        T b2_pow = T(1);
        std::size_t v_zero_steps = 0;
        std::size_t step_zero_updates = 0;

        for (int step = 1; step <= 50; ++step) {
            b1_pow = b1_pow * beta1;
            b2_pow = b2_pow * beta2;

            m = beta1 * m + one_minus_b1 * g;
            const T v_upd = one_minus_b2 * (g * g);
            v = beta2 * v + v_upd;
            if (v == T(0)) {
                ++v_zero_steps;
            }

            const T m_hat = m / (T(1) - b1_pow);
            const T v_hat = v / (T(1) - b2_pow);
            const T update = lr * (m_hat / (sqrt(v_hat) + eps));
            if (update == T(0)) {
                ++step_zero_updates;
            }
        }

        std::cout << "  g=" << std::scientific << std::setprecision(2) << g_val
                  << " | after 50 steps: b2^50=" << std::setprecision(4) << double(b2_pow)
                  << ", m=" << double(m)
                  << ", v=" << double(v)
                  << ", v_zero_steps=" << v_zero_steps << "/50"
                  << ", zero_updates=" << step_zero_updates << "/50\n";
    }
}

} // namespace

int main() {
    using FP16_Default = FP16_NoSubnormals_Type;
    using FP16_Half = FP16_Type; // sw::universal::half
    using BF16 = BFloat16_Type;
    using Posit16 = Posit16_Type; // sw::universal::posit<16, 1>

    std::cout << "====================================================================\n";
    std::cout << "Five-Format Small-Value and Optimizer Verification\n";
    std::cout << "====================================================================\n\n";

    constexpr FP32_Type fp32_denorm_min =
        std::numeric_limits<FP32_Type>::denorm_min();
    volatile FP32_Type fp32_subnormal_input = fp32_denorm_min;
    volatile FP32_Type fp32_subnormal_sum =
        fp32_subnormal_input + fp32_subnormal_input;
    const bool fp32_preserves_subnormals =
        std::numeric_limits<FP32_Type>::has_denorm == std::denorm_present &&
        fp32_denorm_min > 0.0F &&
        fp32_subnormal_sum == fp32_denorm_min * 2.0F;
    std::cout << "FP32 denormal arithmetic: "
              << (fp32_preserves_subnormals ? "preserved" : "flushed/unsupported")
              << " (denorm_min=" << std::scientific << std::setprecision(6)
              << fp32_denorm_min << ", doubled="
              << static_cast<FP32_Type>(fp32_subnormal_sum) << ")\n";

    std::cout << "1. Template Configuration Inspection:\n";
    std::cout << "  cfloat16 (no subnormals): hasSubnormals=" << FP16_Default::hasSubnormals
              << ", hasMaxExpValues=" << FP16_Default::hasMaxExpValues
              << ", isSaturating=" << FP16_Default::isSaturating << "\n";
    std::cout << "  FP16_Type (half):       hasSubnormals=" << FP16_Half::hasSubnormals
              << ", hasMaxExpValues=" << FP16_Half::hasMaxExpValues
              << ", isSaturating=" << FP16_Half::isSaturating << "\n";
    std::cout << "  Configured beta2=0.99; bfloat16 stores beta2 as "
              << double(BF16(experiment_config::ADAM_BETA2)) << "\n";
    std::cout << "  Configured LayerNorm epsilon=1e-5; no-subnormal cfloat stores it as "
              << double(FP16_Default(model_config::LAYER_NORM_EPS)) << "\n";
    std::cout << "  half min (normal) = " << std::scientific << std::setprecision(6)
              << double(std::numeric_limits<FP16_Half>::min())
              << ", denorm_min = " << double(std::numeric_limits<FP16_Half>::denorm_min())
              << ", max = " << double(std::numeric_limits<FP16_Half>::max()) << "\n";
    std::cout << "  posit<16,1> minpos = " << double(std::numeric_limits<Posit16>::min())
              << ", maxpos = " << double(std::numeric_limits<Posit16>::max()) << "\n\n";

    const std::vector<double> test_vals = {
        1e-4, 1e-5, 1e-6, 1e-7, 5.96e-8, 3.0e-8, 1e-8, 3.725e-9
    };

    std::cout << "2. Conversion of Small Values:\n";
    std::cout << "Input        | cfloat16 (no subn)    | FP16 (half, subn)          | Posit16\n";
    std::cout << "-------------|-----------------------|----------------------------|---------------------------\n";
    for (double x : test_vals) {
        FP16_Default d_val(x);
        FP16_Half h_val(x);
        Posit16 p_val(x);
        std::cout << std::scientific << std::setprecision(3) << std::setw(12) << x << " | "
                  << std::setprecision(4) << std::setw(12) << double(d_val)
                  << " (z=" << d_val.iszero() << ") | "
                  << std::setw(12) << double(h_val)
                  << " (sub=" << h_val.isdenormal() << ",z=" << h_val.iszero() << ") | "
                  << std::setw(12) << double(p_val)
                  << " (z=" << p_val.iszero() << ")\n";
    }

    test_layernorm_variance_plus_eps<FP32_Type>("FP32");
    test_layernorm_variance_plus_eps<FP16_Type>("FP16 (sw::universal::half)");
    test_layernorm_variance_plus_eps<FP16_NoSubnormals_Type>("cfloat16 (no subnormals)");
    test_layernorm_variance_plus_eps<BFloat16_Type>("bfloat16");
    test_layernorm_variance_plus_eps<Posit16_Type>("Posit16 (posit<16,1>)");

    test_layernorm_variance_plus_eps<Reference_Type>("Double (diagnostic reference)");

    test_adamw_multistep_moments<FP32_Type>("FP32");
    test_adamw_multistep_moments<FP16_Type>("FP16 (sw::universal::half)");
    test_adamw_multistep_moments<FP16_NoSubnormals_Type>("cfloat16 (no subnormals)");
    test_adamw_multistep_moments<BFloat16_Type>("bfloat16");
    test_adamw_multistep_moments<Posit16_Type>("Posit16 (posit<16,1>)");
    test_adamw_multistep_moments<Reference_Type>("Double (diagnostic reference)");

    std::cout << "\nALL NUMERIC RANGE & MOMENT VERIFICATIONS COMPLETED.\n";
    return 0;
}
