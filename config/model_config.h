#ifndef MODEL_CONFIG_H
#define MODEL_CONFIG_H

#include <cstddef>

// ============================================================================
// Model Architecture Configuration
// Published Reference:
//   GPT-2-style decoder-only autoregressive Transformer:
//   - Pre-LayerNorm residual blocks with a final LayerNorm
//   - Learnable token embeddings + learnable positional embeddings
//   - Multi-head causal self-attention
//   - Position-wise feed-forward network with GELU activation (d_ff = 4 * d_model)
//   - Learned positional embeddings and tied token/output weights
// ============================================================================

namespace model_config {

// Vocabulary & sequence limits
inline constexpr std::size_t VOCAB_SIZE   = 10000;
inline constexpr std::size_t MAX_SEQ_LEN  = 128;

// Transformer dimensions from the planned PTB experiment
inline constexpr std::size_t N_LAYERS     = 4;
inline constexpr std::size_t N_HEADS      = 4;
inline constexpr std::size_t D_MODEL      = 256;
inline constexpr std::size_t D_HEAD       = D_MODEL / N_HEADS; // 64
inline constexpr std::size_t D_FF         = 4 * D_MODEL;       // 1024

// Regularization & normalization
inline constexpr double LAYER_NORM_EPS    = 1e-5; // Expected to underflow in cfloat16 without subnormals
inline constexpr double DROPOUT_RATE      = 0.1;  // Embeddings, attention probabilities, and residual branches

// Initialization standard deviation
inline constexpr double INIT_STDDEV       = 0.02;

// Output projection policy
inline constexpr bool USE_FINAL_LAYERNORM = true;
inline constexpr bool TIE_WEIGHTS         = true;  // Share TokenEmbedding weights with LM head

static_assert(D_MODEL % N_HEADS == 0, "D_MODEL must be divisible by N_HEADS");
static_assert(D_HEAD == 64, "Expected head dimension of 64");

} // namespace model_config

#endif
