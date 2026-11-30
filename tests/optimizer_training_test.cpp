#include "gpt_model.h"
#include "loss.h"
#include "optimizer.h"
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
struct MiniTrainCheck {
    bool passed = true;
    std::vector<double> losses;
    std::vector<double> grad_norms;
    std::vector<std::size_t> v_underflows;
};

template <typename T>
MiniTrainCheck<T> run_mini_training(const std::string& label) {
    MiniTrainCheck<T> res;
    std::cout << "\n--- Testing Strict AdamW + Training Steps: " << label << " ---\n";

    // Compact model to verify multi-step AdamW convergence in every experiment type.
    GPTModel<T> model(
        64, 8, 2, 2, 32, 128,
        experiment_config::RANDOM_SEED,
        model_config::INIT_STDDEV,
        model_config::LAYER_NORM_EPS,
        false,
        true
    );
    GPTGrads<T> grads = model.create_grads();
    AdamW<T> optimizer(
        1e-3, // Higher LR on tiny 8-token overfit test to verify fast loss decrease
        experiment_config::ADAM_BETA1,
        experiment_config::ADAM_BETA2,
        experiment_config::ADAM_EPSILON,
        experiment_config::WEIGHT_DECAY,
        experiment_config::GRAD_CLIP_NORM
    );
    optimizer.init_state(model, grads);

    const std::vector<std::size_t> inputs = {1, 5, 12, 7, 20, 3, 18, 9};
    const std::vector<std::size_t> targets = {5, 12, 7, 20, 3, 18, 9, 44};

    for (int step = 1; step <= 8; ++step) {
        GPTCache<T> cache;
        grads.zero_grad();
        const Tensor<T> logits = model.forward_with_cache(inputs, cache);
        const CrossEntropyResult<T> ce = cross_entropy_loss(logits, targets, true);
        model.backward(cache, ce.d_logits, grads, true);

        const OptimizerStepStats st = optimizer.step(model, grads);
        const double loss_d = numeric_utils::to_double_for_logging(ce.loss);

        if (!numeric_utils::is_finite(ce.loss) ||
            st.non_finite_grads > 0 ||
            st.non_finite_params > 0) {
            std::cout << "  [FAIL] Non-finite value at step " << step << "\n";
            res.passed = false;
            return res;
        }

        res.losses.push_back(loss_d);
        res.grad_norms.push_back(st.pre_clip_grad_norm);
        res.v_underflows.push_back(st.v_underflow_zeros);

        std::cout << "  Step " << step
                  << " | loss=" << std::fixed << std::setprecision(4) << loss_d
                  << " | ppl=" << std::setprecision(2) << ce.perplexity_for_reporting()
                  << " | gnorm=" << std::scientific << std::setprecision(3) << st.pre_clip_grad_norm
                  << " | upd_l2=" << st.param_update_l2
                  << " | v_uflow=" << st.v_underflow_zeros << "\n";
    }

    if (!(res.losses.back() < res.losses.front())) {
        std::cout << "  [FAIL] Loss did not decrease over 8 steps ("
                  << res.losses.front() << " -> " << res.losses.back() << ")\n";
        res.passed = false;
        return res;
    }
    std::cout << "  [PASS] Loss decreased cleanly ("
              << std::fixed << std::setprecision(4) << res.losses.front()
              << " -> " << res.losses.back() << ")\n";
    return res;
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "Phase 4B: Strict AdamW Optimizer & Multi-Step Convergence Test\n";
    std::cout << "====================================================================\n";

    auto fp32_res = run_mini_training<FP32_Type>("FP32 (native float)");
    auto fp16_res = run_mini_training<FP16_Type>("IEEE FP16 (Universal half, subnormals)");
    auto fp16_no_subnormals_res =
        run_mini_training<FP16_NoSubnormals_Type>("cfloat16 (no subnormals)");
    auto bfloat16_res = run_mini_training<BFloat16_Type>("bfloat16");
    auto posit16_res = run_mini_training<Posit16_Type>("Posit16 (posit<16,1>)");
    auto ref_res = run_mini_training<Reference_Type>("Double (diagnostic reference)");

    if (!fp32_res.passed || !fp16_res.passed ||
        !fp16_no_subnormals_res.passed || !bfloat16_res.passed ||
        !posit16_res.passed || !ref_res.passed) {
        std::cerr << "\nPhase 4B optimizer/training verification FAILED.\n";
        return 1;
    }

    std::ofstream csv("report/phase4b_optimizer_steps_five_formats.csv");
    if (csv.is_open()) {
        csv << "step,fp32_loss,fp16_subnormal_loss,fp16_no_subnormal_loss,"
            << "bfloat16_loss,posit16_loss,double_diagnostic_loss,"
            << "fp32_gnorm,fp16_subnormal_gnorm,fp16_no_subnormal_gnorm,"
            << "bfloat16_gnorm,posit16_gnorm,double_diagnostic_gnorm,"
            << "fp32_v_underflow,fp16_subnormal_v_underflow,"
            << "fp16_no_subnormal_v_underflow,bfloat16_v_underflow,"
            << "posit16_v_underflow,double_diagnostic_v_underflow\n";
        csv << std::scientific << std::setprecision(8);
        for (std::size_t i = 0; i < fp32_res.losses.size(); ++i) {
            csv << (i + 1) << ","
                << fp32_res.losses[i] << ","
                << fp16_res.losses[i] << ","
                << fp16_no_subnormals_res.losses[i] << ","
                << bfloat16_res.losses[i] << ","
                << posit16_res.losses[i] << ","
                << ref_res.losses[i] << ","
                << fp32_res.grad_norms[i] << ","
                << fp16_res.grad_norms[i] << ","
                << fp16_no_subnormals_res.grad_norms[i] << ","
                << bfloat16_res.grad_norms[i] << ","
                << posit16_res.grad_norms[i] << ","
                << ref_res.grad_norms[i] << ","
                << fp32_res.v_underflows[i] << ","
                << fp16_res.v_underflows[i] << ","
                << fp16_no_subnormals_res.v_underflows[i] << ","
                << bfloat16_res.v_underflows[i] << ","
                << posit16_res.v_underflows[i] << ","
                << ref_res.v_underflows[i] << "\n";
        }
        csv.close();
        std::cout << "\nSaved step-by-step comparison CSV to: "
                  << "report/phase4b_optimizer_steps_five_formats.csv\n";
    }

    std::cout << "\nALL PHASE 4B STRICT ADAMW & TRAINING TESTS PASSED.\n";
    return 0;
}
