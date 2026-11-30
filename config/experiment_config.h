#ifndef EXPERIMENT_CONFIG_H
#define EXPERIMENT_CONFIG_H

#include <cstddef>

// ============================================================================
// Experiment & Training Configuration
// Shared configured hyperparameters for all five primary formats.
// Double is an optional diagnostic reference, not a primary experiment.
// ============================================================================

namespace experiment_config {

// Dataset paths (Phase 2 Penn Treebank processed files)
inline constexpr const char* TRAIN_IDS_PATH = "data/processed/train_ids.txt";
inline constexpr const char* VALID_IDS_PATH = "data/processed/valid_ids.txt";
inline constexpr const char* TEST_IDS_PATH  = "data/processed/test_ids.txt";
inline constexpr const char* VOCAB_PATH     = "data/processed/vocab.txt";

// Experiment output directories
inline constexpr const char* FP32_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/fp32";
inline constexpr const char* FP16_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/fp16_subnormals";
inline constexpr const char* FP16_NO_SUBNORMALS_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/cfloat16_no_subnormals";
inline constexpr const char* BFLOAT16_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/bfloat16";
inline constexpr const char* POSIT16_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/posit16";
inline constexpr const char* DOUBLE_OUTPUT_DIR =
    "experiments/gpt2_preln_dropout01/double_diagnostic";

// Batching & sequence settings from the planned experiment
inline constexpr std::size_t BATCH_SIZE = 16;
inline constexpr std::size_t SEQ_LEN    = 128;

// Reproducibility
inline constexpr unsigned int RANDOM_SEED = 42;

// Training schedule
inline constexpr std::size_t NUM_EPOCHS              = 5;  // Initial pilot target; run only after shorter checks pass
inline constexpr std::size_t DEBUG_MAX_TRAIN_BATCHES = 5;  // Short-run cap; not a full epoch
inline constexpr std::size_t DEBUG_MAX_EVAL_BATCHES  = 2;  // Short-run evaluation cap
inline constexpr std::size_t FULL_MAX_TRAIN_BATCHES  = 0;   // 0 = process complete training dataset
inline constexpr std::size_t LOG_INTERVAL            = 1;   // Print timing for every batch

// AdamW optimizer hyperparameters (all arithmetic performed strictly in T)
// The configured epsilon is nonzero in all five primary formats; its represented
// value differs by format, and it underflows to zero in cfloat16 without subnormals.
inline constexpr double LEARNING_RATE  = 3e-4;
inline constexpr double ADAM_BETA1     = 0.9;
inline constexpr double ADAM_BETA2     = 0.99; // Remains below 1 when represented in bfloat16
inline constexpr double ADAM_EPSILON   = 1e-4;
inline constexpr double WEIGHT_DECAY   = 0.01;
inline constexpr double GRAD_CLIP_NORM = 1.0;

} // namespace experiment_config

#endif
