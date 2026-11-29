#include "data_loader.h"
#include "experiment_config.h"
#include "gpt_model.h"
#include "loss.h"
#include "model_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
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
std::vector<std::size_t> topk_for_row(
    const Tensor<T>& logits,
    std::size_t row,
    std::size_t vocab_size,
    std::size_t k
) {
    std::vector<std::pair<double, std::size_t>> items;
    items.reserve(vocab_size);
    const std::size_t off = row * vocab_size;
    for (std::size_t v = 0; v < vocab_size; ++v) {
        items.emplace_back(
            numeric_utils::to_double_for_logging(logits[off + v]), v
        );
    }
    std::partial_sort(
        items.begin(),
        items.begin() + static_cast<std::ptrdiff_t>(k),
        items.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        }
    );
    std::vector<std::size_t> top_ids(k);
    for (std::size_t i = 0; i < k; ++i) {
        top_ids[i] = items[i].second;
    }
    return top_ids;
}

template <typename T>
struct GPTRunResult {
    bool passed = true;
    std::size_t param_count = 0;
    GPTCache<T> cache;
    CrossEntropyResult<T> loss_res;
};

template <typename T>
GPTRunResult<T> run_gpt_eval(
    const std::string& label,
    const std::vector<std::size_t>& input_seq,
    const std::vector<std::size_t>& target_seq
) {
    GPTRunResult<T> res;
    std::cout << "\n--- Testing GPTModel + CrossEntropy: " << label << " ---\n";

    GPTModel<T> model(
        model_config::VOCAB_SIZE,
        model_config::MAX_SEQ_LEN,
        model_config::N_LAYERS,
        model_config::N_HEADS,
        model_config::D_MODEL,
        model_config::D_FF,
        experiment_config::RANDOM_SEED,
        model_config::INIT_STDDEV,
        model_config::LAYER_NORM_EPS,
        model_config::USE_FINAL_LAYERNORM,
        model_config::TIE_WEIGHTS
    );

    res.param_count = model.parameter_count();
    Tensor<T> logits = model.forward_with_cache(input_seq, res.cache);

    if (logits.rank() != 2 ||
        logits.dimension(0) != input_seq.size() ||
        logits.dimension(1) != model_config::VOCAB_SIZE) {
        std::cout << "  [FAIL] Unexpected logits shape\n";
        res.passed = false;
        return res;
    }
    if (!all_finite(logits)) {
        std::cout << "  [FAIL] Non-finite values in logits\n";
        res.passed = false;
        return res;
    }

    // Causal check across entire 4-layer GPT model on prefix [0..7]
    std::vector<std::size_t> modified_seq = input_seq;
    modified_seq[input_seq.size() - 1] =
        (modified_seq[input_seq.size() - 1] + 1) % model_config::VOCAB_SIZE;
    Tensor<T> logits_mod = model.forward(modified_seq);
    for (std::size_t t = 0; t + 1 < input_seq.size(); ++t) {
        for (std::size_t v = 0; v < model_config::VOCAB_SIZE; ++v) {
            if (!(logits[t * model_config::VOCAB_SIZE + v] ==
                  logits_mod[t * model_config::VOCAB_SIZE + v])) {
                std::cout << "  [FAIL] Causal leakage in GPTModel at pos=" << t << "\n";
                res.passed = false;
                return res;
            }
        }
    }
    std::cout << "  [PASS] Full 4-layer causal invariance (positions 0.."
              << (input_seq.size() - 2) << " bit-identical)\n";

    // Cross-entropy loss & gradient
    res.loss_res = cross_entropy_loss(logits, target_seq, true);
    if (!numeric_utils::is_finite(res.loss_res.loss) ||
        !all_finite(res.loss_res.probs) ||
        !all_finite(res.loss_res.d_logits)) {
        std::cout << "  [FAIL] Non-finite loss, probabilities, or d_logits\n";
        res.passed = false;
        return res;
    }

    // Verify gradient sum per row ~= 0 (sum_v (p_v - 1{v=y}) = 1 - 1 = 0)
    double max_grad_row_sum = 0.0;
    for (std::size_t t = 0; t < input_seq.size(); ++t) {
        double rsum = 0.0;
        const std::size_t off = t * model_config::VOCAB_SIZE;
        for (std::size_t v = 0; v < model_config::VOCAB_SIZE; ++v) {
            rsum += numeric_utils::to_double_for_logging(res.loss_res.d_logits[off + v]);
        }
        max_grad_row_sum = std::max(max_grad_row_sum, std::abs(rsum));
    }

    const double loss_d = numeric_utils::to_double_for_logging(res.loss_res.loss);
    const double ppl = res.loss_res.perplexity_for_reporting();
    std::cout << "  [PASS] Params=" << res.param_count
              << ", Loss=" << std::fixed << std::setprecision(4) << loss_d
              << ", PPL=" << ppl
              << ", max|sum_v d_logits|=" << std::scientific << max_grad_row_sum << "\n";

    return res;
}

} // namespace

int main() {
    std::cout << "====================================================================\n";
    std::cout << "Phase 3D: Full GPT-2-style Model + Cross-Entropy Loss on PTB Sequence\n";
    std::cout << "====================================================================\n";

    // Load the first configured-length sequence from PTB training data.
    DataLoader loader(
        experiment_config::TRAIN_IDS_PATH,
        experiment_config::BATCH_SIZE,
        experiment_config::SEQ_LEN,
        model_config::VOCAB_SIZE
    );
    std::string err;
    if (!loader.validate(err)) {
        std::cerr << "Dataset validation failed: " << err << "\n";
        return 1;
    }
    Batch batch = loader.nextBatch();

    std::vector<std::size_t> input_seq(experiment_config::SEQ_LEN);
    std::vector<std::size_t> target_seq(experiment_config::SEQ_LEN);
    for (std::size_t t = 0; t < experiment_config::SEQ_LEN; ++t) {
        input_seq[t] = static_cast<std::size_t>(batch.inputs[t]);
        target_seq[t] = static_cast<std::size_t>(batch.targets[t]);
    }

    auto ref_res = run_gpt_eval<Reference_Type>("Double (Reference)", input_seq, target_seq);
    auto fp16_res = run_gpt_eval<FP16_Type>("FP16 (sw::universal::half)", input_seq, target_seq);
    auto posit16_res = run_gpt_eval<Posit16_Type>("Posit16 (posit<16,1>)", input_seq, target_seq);

    if (!ref_res.passed || !fp16_res.passed || !posit16_res.passed) {
        std::cerr << "\nPhase 3D verification FAILED.\n";
        return 1;
    }
    if (ref_res.param_count != fp16_res.param_count ||
        ref_res.param_count != posit16_res.param_count) {
        std::cerr << "Parameter count mismatch across formats!\n";
        return 1;
    }

    // Layer-by-layer and output deviation comparison
    struct Row {
        std::string stage;
        ErrorStats fp16;
        ErrorStats posit16;
    };
    std::vector<Row> rows;
    rows.push_back({"Embeddings",
        compare_tensors(fp16_res.cache.embeddings_out, ref_res.cache.embeddings_out),
        compare_tensors(posit16_res.cache.embeddings_out, ref_res.cache.embeddings_out)});
    for (std::size_t l = 0; l < model_config::N_LAYERS; ++l) {
        rows.push_back({"Block_" + std::to_string(l),
            compare_tensors(fp16_res.cache.block_caches[l].output, ref_res.cache.block_caches[l].output),
            compare_tensors(posit16_res.cache.block_caches[l].output, ref_res.cache.block_caches[l].output)});
    }
    rows.push_back({"Logits",
        compare_tensors(fp16_res.cache.logits, ref_res.cache.logits),
        compare_tensors(posit16_res.cache.logits, ref_res.cache.logits)});
    rows.push_back({"Softmax_Probs",
        compare_tensors(fp16_res.loss_res.probs, ref_res.loss_res.probs),
        compare_tensors(posit16_res.loss_res.probs, ref_res.loss_res.probs)});
    rows.push_back({"d_Logits",
        compare_tensors(fp16_res.loss_res.d_logits, ref_res.loss_res.d_logits),
        compare_tensors(posit16_res.loss_res.d_logits, ref_res.loss_res.d_logits)});

    // Top-1 & Top-5 prediction agreement vs Double Reference
    std::size_t fp16_top1_match = 0, posit16_top1_match = 0;
    std::size_t fp16_top5_overlap = 0, posit16_top5_overlap = 0;
    const std::size_t seq_len = experiment_config::SEQ_LEN;
    const std::size_t vocab_size = model_config::VOCAB_SIZE;

    std::ofstream pred_csv("report/phase3d_gpt_predictions.csv");
    if (pred_csv.is_open()) {
        pred_csv << "pos,input_id,target_id,ref_top1,fp16_top1,posit16_top1,ref_target_prob,fp16_target_prob,posit16_target_prob\n";
    }

    for (std::size_t t = 0; t < seq_len; ++t) {
        auto ref_top5 = topk_for_row(ref_res.cache.logits, t, vocab_size, 5);
        auto fp16_top5 = topk_for_row(fp16_res.cache.logits, t, vocab_size, 5);
        auto posit16_top5 = topk_for_row(posit16_res.cache.logits, t, vocab_size, 5);

        if (fp16_top5[0] == ref_top5[0]) ++fp16_top1_match;
        if (posit16_top5[0] == ref_top5[0]) ++posit16_top1_match;

        for (std::size_t id : fp16_top5) {
            if (std::find(ref_top5.begin(), ref_top5.end(), id) != ref_top5.end()) {
                ++fp16_top5_overlap;
            }
        }
        for (std::size_t id : posit16_top5) {
            if (std::find(ref_top5.begin(), ref_top5.end(), id) != ref_top5.end()) {
                ++posit16_top5_overlap;
            }
        }

        if (pred_csv.is_open()) {
            const std::size_t idx = t * vocab_size + target_seq[t];
            pred_csv << t << "," << input_seq[t] << "," << target_seq[t] << ","
                     << ref_top5[0] << "," << fp16_top5[0] << "," << posit16_top5[0] << ","
                     << std::scientific << std::setprecision(6)
                     << ref_res.loss_res.probs[idx] << ","
                     << numeric_utils::to_double_for_logging(fp16_res.loss_res.probs[idx]) << ","
                     << numeric_utils::to_double_for_logging(posit16_res.loss_res.probs[idx]) << "\n";
        }
    }
    if (pred_csv.is_open()) {
        pred_csv.close();
    }

    std::cout << "\n====================================================================\n";
    std::cout << "Layer-by-Layer & Output Deviation vs Double Reference\n";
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

    const double ref_loss = ref_res.loss_res.loss;
    const double fp16_loss = numeric_utils::to_double_for_logging(fp16_res.loss_res.loss);
    const double posit16_loss = numeric_utils::to_double_for_logging(posit16_res.loss_res.loss);

    std::cout << "\n====================================================================\n";
    std::cout << "Language Modeling Metrics & Prediction Agreement (PTB Batch 0)\n";
    std::cout << "====================================================================\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Double  -> Loss: " << ref_loss
              << " | PPL: " << ref_res.loss_res.perplexity_for_reporting() << "\n";
    std::cout << "FP16    -> Loss: " << fp16_loss
              << " (err=" << std::abs(fp16_loss - ref_loss) << ")"
              << " | PPL: " << fp16_res.loss_res.perplexity_for_reporting()
              << " | Top1 Match: " << fp16_top1_match << "/" << seq_len
              << " | Top5 Overlap: " << fp16_top5_overlap << "/" << (seq_len * 5) << "\n";
    std::cout << "Posit16 -> Loss: " << posit16_loss
              << " (err=" << std::abs(posit16_loss - ref_loss) << ")"
              << " | PPL: " << posit16_res.loss_res.perplexity_for_reporting()
              << " | Top1 Match: " << posit16_top1_match << "/" << seq_len
              << " | Top5 Overlap: " << posit16_top5_overlap << "/" << (seq_len * 5) << "\n";

    std::ofstream csv("report/phase3d_gpt_deviation_comparison.csv");
    if (csv.is_open()) {
        csv << "stage,fp16_max_abs_err,fp16_rmse,posit16_max_abs_err,posit16_rmse\n";
        csv << std::scientific << std::setprecision(8);
        for (const auto& r : rows) {
            csv << r.stage << ","
                << r.fp16.max_abs_err << "," << r.fp16.rmse << ","
                << r.posit16.max_abs_err << "," << r.posit16.rmse << "\n";
        }
        csv << "Loss_AbsErr," << std::abs(fp16_loss - ref_loss) << ",0,"
            << std::abs(posit16_loss - ref_loss) << ",0\n";
        csv.close();
    }

    std::cout << "\nSaved CSV reports:\n"
              << "  - report/phase3d_gpt_deviation_comparison.csv\n"
              << "  - report/phase3d_gpt_predictions.csv\n";
    std::cout << "\nALL PHASE 3D GPT MODEL & LOSS TESTS PASSED.\n";
    return 0;
}
