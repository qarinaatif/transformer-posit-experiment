#include "gpt_model.h"
#include "loss.h"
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
struct GradStats {
    bool all_finite = true;
    double l2_norm = 0.0;
    double max_abs_err = 0.0;
    double rmse = 0.0;
};

template <typename T>
GradStats<T> analyze_grad_vec(
    const std::vector<T>& grad,
    const std::vector<Reference_Type>& ref_grad
) {
    GradStats<T> st;
    double sum_sq = 0.0;
    double err_sq = 0.0;
    for (std::size_t i = 0; i < grad.size(); ++i) {
        if (!numeric_utils::is_finite(grad[i])) {
            st.all_finite = false;
            return st;
        }
        const double g = numeric_utils::to_double_for_logging(grad[i]);
        sum_sq += g * g;
        const double diff = std::abs(g - ref_grad[i]);
        if (diff > st.max_abs_err) {
            st.max_abs_err = diff;
        }
        err_sq += diff * diff;
    }
    st.l2_norm = std::sqrt(sum_sq);
    st.rmse = std::sqrt(err_sq / static_cast<double>(grad.size()));
    return st;
}

double finite_diff_check(
    GPTModel<double>& model,
    double& param_ref,
    const std::vector<std::size_t>& inputs,
    const std::vector<std::size_t>& targets,
    double h = 1e-6
) {
    const double orig = param_ref;

    param_ref = orig + h;
    const double loss_plus =
        cross_entropy_loss(model.forward(inputs), targets, false).loss;

    param_ref = orig - h;
    const double loss_minus =
        cross_entropy_loss(model.forward(inputs), targets, false).loss;

    param_ref = orig;
    return (loss_plus - loss_minus) / (2.0 * h);
}

bool run_finite_difference_suite() {
    std::cout << "\n--- Step 1: Double Finite-Difference Gradient Check ---\n";

    constexpr std::size_t vocab = 32;
    constexpr std::size_t seq_len = 6;
    constexpr std::size_t n_layers = 2;
    constexpr std::size_t n_heads = 2;
    constexpr std::size_t d_model = 16;
    constexpr std::size_t d_ff = 64;

    GPTModel<double> model(
        vocab, seq_len, n_layers, n_heads, d_model, d_ff,
        42, model_config::INIT_STDDEV, model_config::LAYER_NORM_EPS, false, true
    );

    const std::vector<std::size_t> inputs = {3, 7, 11, 5, 19, 2};
    const std::vector<std::size_t> targets = {7, 11, 5, 19, 2, 25};

    GPTCache<double> cache;
    GPTGrads<double> grads = model.create_grads();
    grads.zero_grad();

    const Tensor<double> logits = model.forward_with_cache(inputs, cache);
    const CrossEntropyResult<double> ce = cross_entropy_loss(logits, targets, true);
    model.backward(cache, ce.d_logits, grads, true);

    // Check parameter count matches for_each_param_group
    std::size_t visited_params = 0;
    model.for_each_param_group(grads, [&](std::vector<double>& p, std::vector<double>& g, bool) {
        if (p.size() == g.size()) {
            visited_params += p.size();
        }
    });
    if (visited_params != model.parameter_count()) {
        std::cout << "  [FAIL] for_each_param_group count mismatch: "
                  << visited_params << " vs " << model.parameter_count() << "\n";
        return false;
    }
    std::cout << "  [PASS] Parameter group visitor covers all " << visited_params << " params\n";

    struct Probe {
        std::string name;
        double* param;
        double analytical;
    };

    std::vector<Probe> probes = {
        {"TokenEmb(input+tied)[3,0]",
            &model.embeddings().token_embedding().weights()[3 * d_model + 0],
            grads.embeddings.d_token_weights[3 * d_model + 0]},
        {"TokenEmb(target_only_tied)[25,4]",
            &model.embeddings().token_embedding().weights()[25 * d_model + 4],
            grads.embeddings.d_token_weights[25 * d_model + 4]},
        {"PosEmb[2,5]",
            &model.embeddings().positional_embedding().weights()[2 * d_model + 5],
            grads.embeddings.d_pos_weights[2 * d_model + 5]},
        {"Blk0.Attn.Q_w[1,3]",
            &model.blocks()[0].attention().q_proj().weights()[1 * d_model + 3],
            grads.blocks[0].attn.q.d_weights[1 * d_model + 3]},
        {"Blk0.Attn.K_w[4,7]",
            &model.blocks()[0].attention().k_proj().weights()[4 * d_model + 7],
            grads.blocks[0].attn.k.d_weights[4 * d_model + 7]},
        {"Blk0.Attn.V_w[2,9]",
            &model.blocks()[0].attention().v_proj().weights()[2 * d_model + 9],
            grads.blocks[0].attn.v.d_weights[2 * d_model + 9]},
        {"Blk0.Attn.Out_w[5,1]",
            &model.blocks()[0].attention().out_proj().weights()[5 * d_model + 1],
            grads.blocks[0].attn.out.d_weights[5 * d_model + 1]},
        {"Blk0.Attn.Out_b[2]",
            &model.blocks()[0].attention().out_proj().bias()[2],
            grads.blocks[0].attn.out.d_bias[2]},
        {"Blk0.LN1.gamma[6]",
            &model.blocks()[0].ln1().gamma()[6],
            grads.blocks[0].ln1.d_gamma[6]},
        {"Blk0.LN1.beta[6]",
            &model.blocks()[0].ln1().beta()[6],
            grads.blocks[0].ln1.d_beta[6]},
        {"Blk0.FFN.FC1_w[3,12]",
            &model.blocks()[0].feed_forward().fc1().weights()[3 * d_ff + 12],
            grads.blocks[0].ffn.fc1.d_weights[3 * d_ff + 12]},
        {"Blk0.FFN.FC2_w[12,3]",
            &model.blocks()[0].feed_forward().fc2().weights()[12 * d_model + 3],
            grads.blocks[0].ffn.fc2.d_weights[12 * d_model + 3]},
        {"Blk1.LN2.gamma[10]",
            &model.blocks()[1].ln2().gamma()[10],
            grads.blocks[1].ln2.d_gamma[10]},
        {"Blk1.LN2.beta[10]",
            &model.blocks()[1].ln2().beta()[10],
            grads.blocks[1].ln2.d_beta[10]},
        {"Blk1.FFN.FC1_b[7]",
            &model.blocks()[1].feed_forward().fc1().bias()[7],
            grads.blocks[1].ffn.fc1.d_bias[7]},
        {"Blk1.Attn.V_b[4]",
            &model.blocks()[1].attention().v_proj().bias()[4],
            grads.blocks[1].attn.v.d_bias[4]}
    };

    double max_rel_err = 0.0;
    double max_abs_err = 0.0;
    for (const auto& pr : probes) {
        const double num = finite_diff_check(model, *pr.param, inputs, targets);
        const double abs_err = std::abs(pr.analytical - num);
        const double denom = std::max(1e-8, std::abs(pr.analytical) + std::abs(num));
        const double rel_err = abs_err / denom;
        max_rel_err = std::max(max_rel_err, rel_err);
        max_abs_err = std::max(max_abs_err, abs_err);

        std::cout << "  Probe " << std::left << std::setw(32) << pr.name
                  << " | ana=" << std::scientific << std::setprecision(4) << std::setw(11) << pr.analytical
                  << " | num=" << std::setw(11) << num
                  << " | abs=" << std::setw(10) << abs_err
                  << " | rel=" << rel_err << "\n";

        if (rel_err > 1e-5 && abs_err > 1e-7) {
            std::cout << "  [FAIL] " << pr.name << " mismatch!\n";
            return false;
        }
    }

    std::cout << "  [PASS] All 16 finite-difference probes matched (max abs_err = "
              << std::scientific << max_abs_err
              << ", max rel_err = " << max_rel_err << ")\n";
    return true;
}

template <typename T>
struct GradComparisonRun {
    bool passed = true;
    GPTModel<T> model;
    GPTGrads<T> grads;

    GradComparisonRun()
        : model(64, 8, 2, 2, 32, 128, 42,
                model_config::INIT_STDDEV, model_config::LAYER_NORM_EPS,
                false, true),
          grads(model.create_grads()) {}
};

template <typename T>
bool run_backward_for_type(
    const std::string& label,
    GradComparisonRun<T>& run,
    const std::vector<std::size_t>& inputs,
    const std::vector<std::size_t>& targets
) {
    GPTCache<T> cache;
    run.grads.zero_grad();
    const Tensor<T> logits = run.model.forward_with_cache(inputs, cache);
    const CrossEntropyResult<T> ce = cross_entropy_loss(logits, targets, true);
    run.model.backward(cache, ce.d_logits, run.grads, true);

    const bool loss_finite = numeric_utils::is_finite(ce.loss);
    bool gradients_finite = true;
    std::size_t non_finite_count = 0;
    run.model.for_each_param_group(
        run.grads,
        [&](std::vector<T>&, std::vector<T>& g, bool) {
            for (const T& val : g) {
                if (!numeric_utils::is_finite(val)) {
                    gradients_finite = false;
                    ++non_finite_count;
                }
            }
        }
    );

    if (!loss_finite || !gradients_finite) {
        std::cout << "  [FAIL] " << label
                  << " | finite_loss=" << (loss_finite ? "YES" : "NO")
                  << " | non_finite_gradients=" << non_finite_count << "\n";
        return false;
    }

    std::cout << "  [PASS] " << label << " backward completed cleanly (Loss="
              << std::fixed << std::setprecision(4)
              << numeric_utils::to_double_for_logging(ce.loss)
              << ", 0 non-finite gradients)\n";
    return true;
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "Phase 4A: Analytical Backpropagation & Strict Gradient Verification\n";
    std::cout << "====================================================================\n";

    if (!run_finite_difference_suite()) {
        std::cerr << "\nFinite-difference check FAILED.\n";
        return 1;
    }

    std::cout << "\n--- Step 2: Strict Multi-Type Backward & Gradient Deviation ---\n";
    const std::vector<std::size_t> inputs = {1, 15, 22, 8, 41, 19, 3, 50};
    const std::vector<std::size_t> targets = {15, 22, 8, 41, 19, 3, 50, 12};

    GradComparisonRun<FP32_Type> fp32_run;
    GradComparisonRun<FP16_NoSubnormals_Type> fp16_no_subnormals_run;
    GradComparisonRun<BFloat16_Type> bfloat16_run;
    GradComparisonRun<Reference_Type> ref_run;
    GradComparisonRun<FP16_Type> fp16_run;
    GradComparisonRun<Posit16_Type> posit16_run;

    const bool fp32_ok =
        run_backward_for_type("FP32 (native float)", fp32_run, inputs, targets);
    const bool fp16_no_subnormals_ok = run_backward_for_type(
        "cfloat16 (no subnormals)", fp16_no_subnormals_run, inputs, targets
    );
    const bool bfloat16_ok =
        run_backward_for_type("bfloat16", bfloat16_run, inputs, targets);
    const bool ref_ok = run_backward_for_type(
        "Double (diagnostic reference)", ref_run, inputs, targets
    );
    const bool fp16_ok =
        run_backward_for_type("FP16 (sw::universal::half)", fp16_run, inputs, targets);
    const bool posit16_ok =
        run_backward_for_type("Posit16 (posit<16,1>)", posit16_run, inputs, targets);

    if (!fp32_ok || !fp16_no_subnormals_ok || !bfloat16_ok ||
        !ref_ok || !fp16_ok || !posit16_ok) {
        return 1;
    }

    struct GroupRow {
        std::string name;
        GradStats<FP16_Type> fp16;
        GradStats<Posit16_Type> posit16;
        double ref_l2 = 0.0;
    };

    std::vector<GroupRow> rows;
    auto record = [&](const std::string& name,
                      const std::vector<Reference_Type>& r_g,
                      const std::vector<FP16_Type>& f_g,
                      const std::vector<Posit16_Type>& p_g) {
        GroupRow row;
        row.name = name;
        row.fp16 = analyze_grad_vec(f_g, r_g);
        row.posit16 = analyze_grad_vec(p_g, r_g);
        double sq = 0.0;
        for (double v : r_g) sq += v * v;
        row.ref_l2 = std::sqrt(sq);
        rows.push_back(row);
    };

    record("TokenEmb_W",
           ref_run.grads.embeddings.d_token_weights.data(),
           fp16_run.grads.embeddings.d_token_weights.data(),
           posit16_run.grads.embeddings.d_token_weights.data());
    record("PosEmb_W",
           ref_run.grads.embeddings.d_pos_weights.data(),
           fp16_run.grads.embeddings.d_pos_weights.data(),
           posit16_run.grads.embeddings.d_pos_weights.data());
    record("Blk0_Attn_Q_W",
           ref_run.grads.blocks[0].attn.q.d_weights.data(),
           fp16_run.grads.blocks[0].attn.q.d_weights.data(),
           posit16_run.grads.blocks[0].attn.q.d_weights.data());
    record("Blk0_Attn_Out_W",
           ref_run.grads.blocks[0].attn.out.d_weights.data(),
           fp16_run.grads.blocks[0].attn.out.d_weights.data(),
           posit16_run.grads.blocks[0].attn.out.d_weights.data());
    record("Blk0_LN1_gamma",
           ref_run.grads.blocks[0].ln1.d_gamma,
           fp16_run.grads.blocks[0].ln1.d_gamma,
           posit16_run.grads.blocks[0].ln1.d_gamma);
    record("Blk0_FFN_FC1_W",
           ref_run.grads.blocks[0].ffn.fc1.d_weights.data(),
           fp16_run.grads.blocks[0].ffn.fc1.d_weights.data(),
           posit16_run.grads.blocks[0].ffn.fc1.d_weights.data());
    record("Blk1_Attn_Out_W",
           ref_run.grads.blocks[1].attn.out.d_weights.data(),
           fp16_run.grads.blocks[1].attn.out.d_weights.data(),
           posit16_run.grads.blocks[1].attn.out.d_weights.data());
    record("Blk1_LN2_gamma",
           ref_run.grads.blocks[1].ln2.d_gamma,
           fp16_run.grads.blocks[1].ln2.d_gamma,
           posit16_run.grads.blocks[1].ln2.d_gamma);
    record("Blk1_FFN_FC2_W",
           ref_run.grads.blocks[1].ffn.fc2.d_weights.data(),
           fp16_run.grads.blocks[1].ffn.fc2.d_weights.data(),
           posit16_run.grads.blocks[1].ffn.fc2.d_weights.data());

    std::cout << "\n===============================================================================\n";
    std::cout << "Gradient Deviation vs Double Reference\n";
    std::cout << "===============================================================================\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Group           | Ref L2     | FP16 MaxErr | FP16 RMSE   | Posit16 MaxErr | Posit16 RMSE\n";
    std::cout << "----------------|------------|-------------|-------------|----------------|-------------\n";
    for (const auto& r : rows) {
        std::cout << std::left << std::setw(16) << r.name << "| "
                  << std::setw(11) << r.ref_l2 << "| "
                  << std::setw(12) << r.fp16.max_abs_err << "| "
                  << std::setw(12) << r.fp16.rmse << "| "
                  << std::setw(15) << r.posit16.max_abs_err << "| "
                  << r.posit16.rmse << "\n";
    }

    std::ofstream csv("report/phase4a_gradient_comparison.csv");
    if (csv.is_open()) {
        csv << "group,ref_l2,fp16_l2,fp16_max_abs_err,fp16_rmse,posit16_l2,posit16_max_abs_err,posit16_rmse\n";
        csv << std::scientific << std::setprecision(8);
        for (const auto& r : rows) {
            csv << r.name << "," << r.ref_l2 << ","
                << r.fp16.l2_norm << "," << r.fp16.max_abs_err << "," << r.fp16.rmse << ","
                << r.posit16.l2_norm << "," << r.posit16.max_abs_err << "," << r.posit16.rmse << "\n";
        }
        csv.close();
        std::cout << "\nSaved gradient CSV to: report/phase4a_gradient_comparison.csv\n";
    }

    std::cout << "\nALL PHASE 4A BACKPROPAGATION TESTS PASSED.\n";
    return 0;
}
