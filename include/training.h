#pragma once

#include "data_loader.h"
#include "experiment_config.h"
#include "gpt_model.h"
#include "loss.h"
#include "model_config.h"
#include "numeric_types.h"
#include "optimizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct TrainRunConfig {
    std::string format_name;
    std::string output_dir;
    std::size_t num_epochs = experiment_config::NUM_EPOCHS;
    std::size_t batch_size = experiment_config::BATCH_SIZE;
    std::size_t seq_len = experiment_config::SEQ_LEN;
    std::size_t max_train_batches = experiment_config::DEBUG_MAX_TRAIN_BATCHES;
    std::size_t max_eval_batches = experiment_config::DEBUG_MAX_EVAL_BATCHES;
    std::size_t log_interval = 1;
};

struct EvalMetrics {
    double mean_loss = 0.0;
    double perplexity = 0.0;
    double top1_accuracy = 0.0; // Supplemental metric only (never replaces PPL)
    std::size_t tokens_evaluated = 0;
    std::size_t non_finite_losses = 0;
};

struct TrainRunSummary {
    std::string format_name;
    std::string output_dir;
    std::size_t total_steps = 0;
    double final_train_loss = 0.0;
    double final_train_ppl = 0.0;
    EvalMetrics valid_metrics;
    EvalMetrics test_metrics;
    std::size_t total_non_finite_grads = 0;
    std::size_t total_non_finite_params = 0;
    std::size_t total_v_underflow_zeros = 0;
    double total_elapsed_sec = 0.0;
};

template <typename T>
EvalMetrics evaluate_model(
    const GPTModel<T>& model,
    DataLoader& loader,
    std::size_t max_batches
) {
    EvalMetrics metrics;
    loader.reset();

    std::size_t batches_done = 0;
    std::size_t correct_top1 = 0;
    std::vector<T> batch_losses;

    while (loader.hasNext() && (max_batches == 0 || batches_done < max_batches)) {
        const Batch batch = loader.nextBatch();
        std::vector<T> seq_losses(batch.batchSize, T(0));

        for (std::size_t b = 0; b < batch.batchSize; ++b) {
            std::vector<std::size_t> seq_in(batch.seqLen);
            std::vector<std::size_t> seq_tgt(batch.seqLen);
            for (std::size_t t = 0; t < batch.seqLen; ++t) {
                seq_in[t] = static_cast<std::size_t>(batch.inputs[b * batch.seqLen + t]);
                seq_tgt[t] = static_cast<std::size_t>(batch.targets[b * batch.seqLen + t]);
            }

            const Tensor<T> logits = model.forward(seq_in);
            const CrossEntropyResult<T> ce = cross_entropy_loss(logits, seq_tgt, false);
            seq_losses[b] = ce.loss;

            if (!numeric_utils::is_finite(ce.loss)) {
                ++metrics.non_finite_losses;
            }

            // Supplemental top-1 token accuracy (for prediction analysis)
            const std::size_t vocab_size = model.vocab_size();
            for (std::size_t t = 0; t < batch.seqLen; ++t) {
                const std::size_t off = t * vocab_size;
                std::size_t best_id = 0;
                T best_val = logits[off];
                for (std::size_t v = 1; v < vocab_size; ++v) {
                    if (logits[off + v] > best_val) {
                        best_val = logits[off + v];
                        best_id = v;
                    }
                }
                if (best_id == seq_tgt[t]) {
                    ++correct_top1;
                }
                ++metrics.tokens_evaluated;
            }
        }

        const T batch_mean =
            loss_detail::pairwise_sum(seq_losses.data(), batch.batchSize) /
            T(batch.batchSize);
        batch_losses.push_back(batch_mean);
        ++batches_done;
    }

    if (!batch_losses.empty()) {
        const T mean_loss_t =
            loss_detail::pairwise_sum(batch_losses.data(), batch_losses.size()) /
            T(batch_losses.size());
        metrics.mean_loss = numeric_utils::to_double_for_logging(mean_loss_t);
        metrics.perplexity = std::exp(metrics.mean_loss);
    }
    if (metrics.tokens_evaluated > 0) {
        metrics.top1_accuracy =
            static_cast<double>(correct_top1) /
            static_cast<double>(metrics.tokens_evaluated);
    }

    return metrics;
}

template <typename T>
TrainRunSummary run_training_experiment(
    const TrainRunConfig& cfg,
    GPTModel<T>& model,
    DataLoader& train_loader,
    DataLoader& valid_loader,
    DataLoader& test_loader
) {
    std::filesystem::create_directories(cfg.output_dir);

    std::ofstream train_csv(cfg.output_dir + "/train_log.csv");
    train_csv << "epoch,batch,global_step,train_loss,train_ppl,"
              << "pre_clip_grad_norm,post_clip_grad_norm,param_update_l2,"
              << "v_underflow_zeros,zero_step_updates,non_finite_grads,"
              << "non_finite_params,batch_sec\n";

    std::ofstream eval_csv(cfg.output_dir + "/eval_log.csv");
    eval_csv << "epoch,global_step,split,loss,ppl,top1_acc,tokens_eval,non_finite_losses\n";

    GPTGrads<T> grads = model.create_grads();
    AdamW<T> optimizer(
        experiment_config::LEARNING_RATE,
        experiment_config::ADAM_BETA1,
        experiment_config::ADAM_BETA2,
        experiment_config::ADAM_EPSILON,
        experiment_config::WEIGHT_DECAY,
        experiment_config::GRAD_CLIP_NORM
    );
    optimizer.init_state(model, grads);

    TrainRunSummary summary;
    summary.format_name = cfg.format_name;
    summary.output_dir = cfg.output_dir;

    const auto run_start = std::chrono::steady_clock::now();
    std::size_t global_step = 0;

    std::cout << "\n====================================================================\n";
    std::cout << "Training Run: " << cfg.format_name
              << " | Params=" << model.parameter_count()
              << " | Epochs=" << cfg.num_epochs
              << " | BatchSize=" << cfg.batch_size
              << " | SeqLen=" << cfg.seq_len
              << " | TrainBatchesPerEpoch=" << train_loader.getNumBatches()
              << " | BatchesPerEpochThisRun="
              << (cfg.max_train_batches == 0
                      ? train_loader.getNumBatches()
                      : std::min(cfg.max_train_batches, train_loader.getNumBatches()))
              << " | MaxEvalBatches="
              << (cfg.max_eval_batches == 0
                      ? std::string("all")
                      : std::to_string(cfg.max_eval_batches))
              << "\n";
    std::cout << "====================================================================\n";
    std::cout << "Logs: " << cfg.output_dir << "\n";

    for (std::size_t epoch = 1; epoch <= cfg.num_epochs; ++epoch) {
        train_loader.reset();
        std::size_t batch_idx = 0;

        while (train_loader.hasNext() &&
               (cfg.max_train_batches == 0 || batch_idx < cfg.max_train_batches)) {
            const auto batch_start = std::chrono::steady_clock::now();
            const Batch batch = train_loader.nextBatch();

            grads.zero_grad();
            std::vector<T> seq_losses(batch.batchSize, T(0));
            const T inv_batch = T(1) / T(batch.batchSize);

            for (std::size_t b = 0; b < batch.batchSize; ++b) {
                std::vector<std::size_t> seq_in(batch.seqLen);
                std::vector<std::size_t> seq_tgt(batch.seqLen);
                for (std::size_t t = 0; t < batch.seqLen; ++t) {
                    seq_in[t] = static_cast<std::size_t>(batch.inputs[b * batch.seqLen + t]);
                    seq_tgt[t] = static_cast<std::size_t>(batch.targets[b * batch.seqLen + t]);
                }

                GPTCache<T> cache;
                const Tensor<T> logits = model.forward_with_cache(
                    seq_in, cache, true
                );
                CrossEntropyResult<T> ce = cross_entropy_loss(logits, seq_tgt, true);
                seq_losses[b] = ce.loss;

                // Average gradient across batch sequences strictly in T
                for (std::size_t i = 0; i < ce.d_logits.size(); ++i) {
                    ce.d_logits[i] = ce.d_logits[i] * inv_batch;
                }
                model.backward(cache, ce.d_logits, grads, true);
            }

            const T batch_loss_t =
                loss_detail::pairwise_sum(seq_losses.data(), batch.batchSize) * inv_batch;
            const double batch_loss_d = numeric_utils::to_double_for_logging(batch_loss_t);
            const double batch_ppl = std::exp(batch_loss_d);

            const OptimizerStepStats st = optimizer.step(model, grads);
            ++global_step;
            ++batch_idx;

            const auto batch_end = std::chrono::steady_clock::now();
            const double batch_sec =
                std::chrono::duration<double>(batch_end - batch_start).count();

            summary.final_train_loss = batch_loss_d;
            summary.final_train_ppl = batch_ppl;
            summary.total_non_finite_grads += st.non_finite_grads;
            summary.total_non_finite_params += st.non_finite_params;
            summary.total_v_underflow_zeros += st.v_underflow_zeros;

            train_csv << epoch << "," << batch_idx << "," << global_step << ","
                      << std::scientific << std::setprecision(8)
                      << batch_loss_d << "," << batch_ppl << ","
                      << st.pre_clip_grad_norm << "," << st.post_clip_grad_norm << ","
                      << st.param_update_l2 << ","
                      << st.v_underflow_zeros << "," << st.zero_step_updates << ","
                      << st.non_finite_grads << "," << st.non_finite_params << ","
                      << std::fixed << std::setprecision(3) << batch_sec << "\n";
            train_csv.flush();

            if (cfg.log_interval == 0 || (batch_idx % cfg.log_interval == 0)) {
                std::cout << "  [Epoch " << epoch << " | Batch " << batch_idx
                          << " | Step " << global_step << "] "
                          << std::fixed << std::setprecision(4)
                          << "loss=" << batch_loss_d
                          << ", ppl=" << std::setprecision(2) << batch_ppl
                          << ", gnorm=" << std::scientific << std::setprecision(3) << st.pre_clip_grad_norm
                          << ", upd_l2=" << st.param_update_l2
                          << ", v_uflow=" << st.v_underflow_zeros
                          << ", time=" << std::fixed << std::setprecision(1) << batch_sec << "s\n";
            }
        }

        // Validation at end of epoch
        const EvalMetrics val = evaluate_model(model, valid_loader, cfg.max_eval_batches);
        summary.valid_metrics = val;
        eval_csv << epoch << "," << global_step << ",valid,"
                 << std::scientific << std::setprecision(8)
                 << val.mean_loss << "," << val.perplexity << ","
                 << val.top1_accuracy << "," << val.tokens_evaluated << ","
                 << val.non_finite_losses << "\n";
        eval_csv.flush();

        std::cout << "  >> Validation (Epoch " << epoch << "): "
                  << std::fixed << std::setprecision(4)
                  << "loss=" << val.mean_loss
                  << ", ppl=" << std::setprecision(2) << val.perplexity
                  << ", top1_acc=" << std::setprecision(4) << val.top1_accuracy << "\n";
    }

    // Final test evaluation
    const EvalMetrics test_m = evaluate_model(model, test_loader, cfg.max_eval_batches);
    summary.test_metrics = test_m;
    summary.total_steps = global_step;
    eval_csv << cfg.num_epochs << "," << global_step << ",test,"
             << std::scientific << std::setprecision(8)
             << test_m.mean_loss << "," << test_m.perplexity << ","
             << test_m.top1_accuracy << "," << test_m.tokens_evaluated << ","
             << test_m.non_finite_losses << "\n";
    eval_csv.flush();

    const auto run_end = std::chrono::steady_clock::now();
    summary.total_elapsed_sec =
        std::chrono::duration<double>(run_end - run_start).count();

    std::cout << "  >> Test Evaluation: "
              << std::fixed << std::setprecision(4)
              << "loss=" << test_m.mean_loss
              << ", ppl=" << std::setprecision(2) << test_m.perplexity
              << ", elapsed=" << std::setprecision(1) << summary.total_elapsed_sec << "s\n";

    return summary;
}
