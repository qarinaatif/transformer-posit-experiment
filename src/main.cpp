#include "data_loader.h"
#include "experiment_config.h"
#include "gpt_model.h"
#include "model_config.h"
#include "numeric_types.h"
#include "training.h"

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string make_run_id() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()
        ) % 1000;
    const std::time_t time_value = std::chrono::system_clock::to_time_t(now);
    const std::tm* local_time = std::localtime(&time_value);
    if (local_time == nullptr) {
        throw std::runtime_error("Could not create the local run timestamp.");
    }

    std::ostringstream run_id;
    run_id << std::put_time(local_time, "%Y%m%d_%H%M%S")
           << "_" << std::setw(3) << std::setfill('0') << milliseconds.count();
    return run_id.str();
}

template <typename T>
TrainRunSummary execute_format(
    const std::string& format_name,
    const std::string& output_dir,
    const std::string& run_id,
    std::size_t epochs,
    std::size_t max_train_batches,
    std::size_t max_eval_batches,
    std::size_t batch_size,
    std::size_t seq_len
) {
    const T stored_ln_epsilon = T(model_config::LAYER_NORM_EPS);
    if (!(stored_ln_epsilon > T(0))) {
        std::cerr << "NUMERICAL WARNING [" << format_name
                  << "]: LayerNorm epsilon " << model_config::LAYER_NORM_EPS
                  << " underflows to zero in this format.\n";
    }

    DataLoader train_loader(
        experiment_config::TRAIN_IDS_PATH,
        batch_size,
        seq_len,
        model_config::VOCAB_SIZE
    );
    DataLoader valid_loader(
        experiment_config::VALID_IDS_PATH,
        batch_size,
        seq_len,
        model_config::VOCAB_SIZE
    );
    DataLoader test_loader(
        experiment_config::TEST_IDS_PATH,
        batch_size,
        seq_len,
        model_config::VOCAB_SIZE
    );

    std::string err;
    if (!train_loader.validate(err) ||
        !valid_loader.validate(err) ||
        !test_loader.validate(err)) {
        throw std::runtime_error("Dataset validation failed: " + err);
    }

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

    TrainRunConfig cfg;
    cfg.format_name = format_name;
    cfg.output_dir = output_dir + "/" + run_id;
    cfg.num_epochs = epochs;
    cfg.batch_size = batch_size;
    cfg.seq_len = seq_len;
    cfg.max_train_batches = max_train_batches;
    cfg.max_eval_batches = max_eval_batches;
    cfg.log_interval = experiment_config::LOG_INTERVAL;

    return run_training_experiment(
        cfg, model, train_loader, valid_loader, test_loader
    );
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string run_id = make_run_id();
    std::string format = "posit16";
    std::size_t epochs = experiment_config::NUM_EPOCHS;
    std::size_t max_train_batches = experiment_config::DEBUG_MAX_TRAIN_BATCHES;
    std::size_t max_eval_batches = experiment_config::DEBUG_MAX_EVAL_BATCHES;
    std::size_t batch_size = experiment_config::BATCH_SIZE;
    std::size_t seq_len = experiment_config::SEQ_LEN;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--format" && i + 1 < argc) {
            format = argv[++i];
        } else if (arg == "--epochs" && i + 1 < argc) {
            epochs = std::stoull(argv[++i]);
        } else if (arg == "--max-train-batches" && i + 1 < argc) {
            max_train_batches = std::stoull(argv[++i]);
        } else if (arg == "--max-eval-batches" && i + 1 < argc) {
            max_eval_batches = std::stoull(argv[++i]);
        } else if (arg == "--batch-size" && i + 1 < argc) {
            batch_size = std::stoull(argv[++i]);
        } else if (arg == "--full") {
            max_train_batches = experiment_config::FULL_MAX_TRAIN_BATCHES;
            max_eval_batches = 0;
        }
    }

    std::cout << "====================================================================\n";
    std::cout << "Run ID: " << run_id << "\n";
    std::cout << "GPT-2-style arithmetic experiments: FP32, IEEE FP16, "
              << "cfloat16(no subnormals), bfloat16, Posit16\n";
    std::cout << "Architecture: layers=" << model_config::N_LAYERS
              << ", heads=" << model_config::N_HEADS
              << ", d_model=" << model_config::D_MODEL
              << ", d_ff=" << model_config::D_FF
              << ", seq_len=" << seq_len
              << ", batch_size=" << batch_size << "\n";
    std::cout << "====================================================================\n";

    std::vector<TrainRunSummary> summaries;

    if (format == "double") {
        summaries.push_back(execute_format<Reference_Type>(
            "Double", experiment_config::DOUBLE_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }
    if (format == "all" || format == "fp32") {
        summaries.push_back(execute_format<FP32_Type>(
            "FP32", experiment_config::FP32_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }
    if (format == "all" || format == "fp16") {
        summaries.push_back(execute_format<FP16_Type>(
            "IEEE FP16 with subnormals", experiment_config::FP16_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }
    if (format == "all" || format == "fp16-no-subnormals") {
        summaries.push_back(execute_format<FP16_NoSubnormals_Type>(
            "cfloat16 without subnormals",
            experiment_config::FP16_NO_SUBNORMALS_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }
    if (format == "all" || format == "bfloat16") {
        summaries.push_back(execute_format<BFloat16_Type>(
            "bfloat16", experiment_config::BFLOAT16_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }
    if (format == "all" || format == "posit16") {
        summaries.push_back(execute_format<Posit16_Type>(
            "Posit16", experiment_config::POSIT16_OUTPUT_DIR, run_id,
            epochs, max_train_batches, max_eval_batches, batch_size, seq_len
        ));
    }

    if (!summaries.empty()) {
        std::filesystem::create_directories("report");
        const std::string summary_path =
            "report/gpt2_preln_dropout01_training_runs.csv";
        const bool write_header =
            !std::filesystem::exists(summary_path) ||
            std::filesystem::file_size(summary_path) == 0;
        std::ofstream cmp(summary_path, std::ios::app);
        if (!cmp.is_open()) {
            throw std::runtime_error(
                "Could not open training summary file: " + summary_path
            );
        }
        if (write_header) {
            cmp << "run_id,format,output_dir,steps,final_train_loss,final_train_ppl,"
                << "valid_loss,valid_ppl,test_loss,test_ppl,"
                << "non_finite_grads,non_finite_params,v_underflow_zeros,elapsed_sec\n";
        }
        cmp << std::scientific << std::setprecision(8);
        for (const auto& s : summaries) {
            cmp << run_id << "," << s.format_name << ","
                << s.output_dir << "," << s.total_steps << ","
                << s.final_train_loss << "," << s.final_train_ppl << ","
                << s.valid_metrics.mean_loss << "," << s.valid_metrics.perplexity << ","
                << s.test_metrics.mean_loss << "," << s.test_metrics.perplexity << ","
                << s.total_non_finite_grads << "," << s.total_non_finite_params << ","
                << s.total_v_underflow_zeros << "," << std::fixed << std::setprecision(2)
                << s.total_elapsed_sec << "\n";
        }
        cmp.close();
        std::cout << "\nAppended run summary to: " << summary_path << "\n";
    }

    return 0;
}
