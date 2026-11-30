#pragma once

#include "embeddings.h"
#include "layer_norm.h"
#include "linear.h"
#include "model_config.h"
#include "numeric_types.h"
#include "tensor.h"
#include "transformer_block.h"

#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

template <typename T>
struct GPTCache {
    std::vector<std::size_t> token_ids;
    Tensor<T> embeddings_out;                       // [seq_len, d_model]
    DropoutCache<T> embedding_dropout;
    std::vector<TransformerBlockCache<T>> block_caches;
    LayerNormCache<T> final_ln_cache;
    Tensor<T> pre_logits_hidden;                    // [seq_len, d_model]
    Tensor<T> logits;                               // [seq_len, vocab_size]
};

template <typename T>
struct GPTGrads {
    EmbeddingsGrads<T> embeddings;
    std::vector<TransformerBlockGrads<T>> blocks;
    std::optional<LayerNormGrads<T>> final_ln;
    std::optional<LinearGrads<T>> lm_head;

    GPTGrads() = default;
    GPTGrads(
        std::size_t vocab_size,
        std::size_t max_seq_len,
        std::size_t n_layers,
        std::size_t d_model,
        std::size_t d_ff,
        bool use_final_ln,
        bool tie_weights
    )
        : embeddings(vocab_size, max_seq_len, d_model) {
        blocks.reserve(n_layers);
        for (std::size_t l = 0; l < n_layers; ++l) {
            blocks.emplace_back(d_model, d_ff);
        }
        if (use_final_ln) {
            final_ln.emplace(d_model);
        }
        if (!tie_weights) {
            lm_head.emplace(d_model, vocab_size);
        }
    }

    void zero_grad() {
        embeddings.zero_grad();
        for (auto& blk : blocks) {
            blk.zero_grad();
        }
        if (final_ln.has_value()) {
            final_ln->zero_grad();
        }
        if (lm_head.has_value()) {
            lm_head->zero_grad();
        }
    }
};

// GPT-2-style decoder-only autoregressive Transformer:
//   - TokenEmbedding + Learnable PositionalEmbedding
//   - N_LAYERS Pre-LN TransformerBlocks
//   - Final LayerNorm before the language-model output projection
//   - Weight-tied output LM projection sharing TokenEmbedding weights
// All model storage, forward, and backward arithmetic execute strictly in T.
template <typename T>
class GPTModel {
private:
    std::size_t vocab_size_;
    std::size_t max_seq_len_;
    std::size_t n_layers_;
    std::size_t n_heads_;
    std::size_t d_model_;
    std::size_t d_ff_;
    bool use_final_ln_;
    bool tie_weights_;
    double dropout_rate_;
    mutable std::mt19937 embedding_dropout_rng_;

    Embeddings<T> embeddings_;
    std::vector<TransformerBlock<T>> blocks_;
    std::optional<LayerNorm<T>> final_ln_;
    std::optional<Linear<T>> lm_head_;

public:
    GPTModel(
        std::size_t vocab_size = model_config::VOCAB_SIZE,
        std::size_t max_seq_len = model_config::MAX_SEQ_LEN,
        std::size_t n_layers = model_config::N_LAYERS,
        std::size_t n_heads = model_config::N_HEADS,
        std::size_t d_model = model_config::D_MODEL,
        std::size_t d_ff = model_config::D_FF,
        unsigned int seed = 42,
        double init_stddev = model_config::INIT_STDDEV,
        double ln_eps = model_config::LAYER_NORM_EPS,
        bool use_final_ln = model_config::USE_FINAL_LAYERNORM,
        bool tie_weights = model_config::TIE_WEIGHTS,
        double dropout_rate = model_config::DROPOUT_RATE
    )
        : vocab_size_(vocab_size),
          max_seq_len_(max_seq_len),
          n_layers_(n_layers),
          n_heads_(n_heads),
          d_model_(d_model),
          d_ff_(d_ff),
          use_final_ln_(use_final_ln),
          tie_weights_(tie_weights),
          dropout_rate_(dropout_rate),
          embedding_dropout_rng_(seed + 1),
          embeddings_(vocab_size, d_model, max_seq_len, seed) {

        if (n_layers == 0) {
            throw std::invalid_argument("n_layers must be positive");
        }
        validate_dropout_rate(dropout_rate_);

        blocks_.reserve(n_layers);
        for (std::size_t layer = 0; layer < n_layers; ++layer) {
            const unsigned int block_seed =
                seed + 100u + static_cast<unsigned int>(layer) * 100u;
            blocks_.emplace_back(
                d_model, n_heads, d_ff, block_seed, init_stddev, ln_eps,
                dropout_rate_
            );
        }

        if (use_final_ln_) {
            final_ln_.emplace(d_model, T(ln_eps));
        }

        if (!tie_weights_) {
            lm_head_.emplace(
                d_model,
                vocab_size,
                seed + 100u + static_cast<unsigned int>(n_layers) * 100u,
                init_stddev
            );
        }
    }

    GPTGrads<T> create_grads() const {
        return GPTGrads<T>(
            vocab_size_,
            max_seq_len_,
            n_layers_,
            d_model_,
            d_ff_,
            use_final_ln_,
            tie_weights_
        );
    }

    Tensor<T> forward_with_cache(
        const std::vector<std::size_t>& token_ids,
        GPTCache<T>& cache,
        bool training = false
    ) const {

        if (token_ids.empty()) {
            throw std::invalid_argument("Token sequence cannot be empty");
        }
        if (token_ids.size() > max_seq_len_) {
            throw std::out_of_range("Token sequence exceeds max_seq_len");
        }

        cache.token_ids = token_ids;
        cache.embeddings_out = embeddings_.forward(token_ids);
        Tensor<T> hidden = dropout_forward(
            cache.embeddings_out,
            dropout_rate_,
            training,
            embedding_dropout_rng_,
            cache.embedding_dropout
        );

        cache.block_caches.resize(n_layers_);

        for (std::size_t layer = 0; layer < n_layers_; ++layer) {
            hidden = blocks_[layer].forward_with_cache(
                hidden, cache.block_caches[layer], training
            );
        }

        if (use_final_ln_ && final_ln_.has_value()) {
            hidden = final_ln_->forward_with_cache(hidden, cache.final_ln_cache);
        }

        cache.pre_logits_hidden = hidden;

        const std::size_t seq_len = token_ids.size();
        if (tie_weights_) {
            const Tensor<T>& tok_weights =
                embeddings_.token_embedding().weights();
            const T* hidden_ptr = hidden.data().data();
            const T* tok_ptr = tok_weights.data().data();
            cache.logits = Tensor<T>({seq_len, vocab_size_}, T(0));
            T* logits_ptr = cache.logits.data().data();

            for (std::size_t t = 0; t < seq_len; ++t) {
                const std::size_t h_off = t * d_model_;
                const std::size_t l_off = t * vocab_size_;
                for (std::size_t v = 0; v < vocab_size_; ++v) {
                    const std::size_t w_off = v * d_model_;
                    T sum = T(0);
                    for (std::size_t d = 0; d < d_model_; ++d) {
                        sum += hidden_ptr[h_off + d] * tok_ptr[w_off + d];
                    }
                    logits_ptr[l_off + v] = sum;
                }
            }
        } else {
            cache.logits = lm_head_->forward(hidden);
        }

        return cache.logits;
    }

    Tensor<T> forward(const std::vector<std::size_t>& token_ids) const {
        GPTCache<T> cache;
        return forward_with_cache(token_ids, cache);
    }

    Tensor<T> forward_with_cache(
        const std::vector<int>& token_ids,
        GPTCache<T>& cache,
        bool training = false
    ) const {
        std::vector<std::size_t> converted(token_ids.size());
        for (std::size_t i = 0; i < token_ids.size(); ++i) {
            if (token_ids[i] < 0) {
                throw std::out_of_range("Negative token ID in input sequence");
            }
            converted[i] = static_cast<std::size_t>(token_ids[i]);
        }
        return forward_with_cache(converted, cache, training);
    }

    void backward(
        const GPTCache<T>& cache,
        const Tensor<T>& d_logits,
        GPTGrads<T>& grads,
        bool accumulate = true
    ) const {
        const std::size_t seq_len = cache.token_ids.size();
        if (d_logits.rank() != 2 ||
            d_logits.dimension(0) != seq_len ||
            d_logits.dimension(1) != vocab_size_) {
            throw std::invalid_argument("GPTModel backward d_logits shape mismatch");
        }

        if (!accumulate) {
            grads.zero_grad();
        }

        Tensor<T> d_hidden({seq_len, d_model_}, T(0));

        if (tie_weights_) {
            const Tensor<T>& tok_weights =
                embeddings_.token_embedding().weights();
            const Tensor<T>& hidden = cache.pre_logits_hidden;
            Tensor<T>& d_tok = grads.embeddings.d_token_weights;

            const T* d_logits_ptr = d_logits.data().data();
            const T* tok_ptr = tok_weights.data().data();
            const T* hidden_ptr = hidden.data().data();
            T* d_hidden_ptr = d_hidden.data().data();
            T* d_tok_ptr = d_tok.data().data();

            // d_hidden[t, d] = sum_v d_logits[t, v] * W_tok[v, d]
            // d_tok[v, d]   += sum_t d_logits[t, v] * hidden[t, d]
            for (std::size_t t = 0; t < seq_len; ++t) {
                const std::size_t l_off = t * vocab_size_;
                const std::size_t h_off = t * d_model_;
                for (std::size_t v = 0; v < vocab_size_; ++v) {
                    const T dl = d_logits_ptr[l_off + v];
                    const std::size_t w_off = v * d_model_;
                    for (std::size_t d = 0; d < d_model_; ++d) {
                        d_hidden_ptr[h_off + d] += dl * tok_ptr[w_off + d];
                        d_tok_ptr[w_off + d] += dl * hidden_ptr[h_off + d];
                    }
                }
            }
        } else {
            d_hidden = lm_head_->backward(
                cache.pre_logits_hidden,
                d_logits,
                grads.lm_head->d_weights,
                grads.lm_head->d_bias,
                true
            );
        }

        if (use_final_ln_ && final_ln_.has_value()) {
            d_hidden = final_ln_->backward(
                cache.final_ln_cache,
                d_hidden,
                *grads.final_ln,
                true
            );
        }

        for (std::size_t l = n_layers_; l > 0; --l) {
            const std::size_t idx = l - 1;
            d_hidden = blocks_[idx].backward(
                cache.block_caches[idx],
                d_hidden,
                grads.blocks[idx],
                true
            );
        }

        d_hidden = dropout_backward(d_hidden, cache.embedding_dropout);
        embeddings_.backward(
            cache.token_ids,
            d_hidden,
            grads.embeddings.d_token_weights,
            grads.embeddings.d_pos_weights,
            true
        );
    }

    // Visit every (param_vector, grad_vector, is_weight_decay_eligible) deterministically.
    // Used by gradient clipping and AdamW so no parameter can be missed.
    template <typename Callback>
    void for_each_param_group(GPTGrads<T>& grads, Callback&& fn) {
        fn(embeddings_.token_embedding().weights().data(),
           grads.embeddings.d_token_weights.data(),
           true);
        fn(embeddings_.positional_embedding().weights().data(),
           grads.embeddings.d_pos_weights.data(),
           true);

        for (std::size_t l = 0; l < n_layers_; ++l) {
            auto& blk = blocks_[l];
            auto& bg = grads.blocks[l];

            auto& attn = blk.attention();
            fn(attn.q_proj().weights().data(), bg.attn.q.d_weights.data(), true);
            fn(attn.q_proj().bias(), bg.attn.q.d_bias, false);
            fn(attn.k_proj().weights().data(), bg.attn.k.d_weights.data(), true);
            fn(attn.k_proj().bias(), bg.attn.k.d_bias, false);
            fn(attn.v_proj().weights().data(), bg.attn.v.d_weights.data(), true);
            fn(attn.v_proj().bias(), bg.attn.v.d_bias, false);
            fn(attn.out_proj().weights().data(), bg.attn.out.d_weights.data(), true);
            fn(attn.out_proj().bias(), bg.attn.out.d_bias, false);

            fn(blk.ln1().gamma(), bg.ln1.d_gamma, false);
            fn(blk.ln1().beta(), bg.ln1.d_beta, false);

            auto& ffn = blk.feed_forward();
            fn(ffn.fc1().weights().data(), bg.ffn.fc1.d_weights.data(), true);
            fn(ffn.fc1().bias(), bg.ffn.fc1.d_bias, false);
            fn(ffn.fc2().weights().data(), bg.ffn.fc2.d_weights.data(), true);
            fn(ffn.fc2().bias(), bg.ffn.fc2.d_bias, false);

            fn(blk.ln2().gamma(), bg.ln2.d_gamma, false);
            fn(blk.ln2().beta(), bg.ln2.d_beta, false);
        }

        if (use_final_ln_ && final_ln_.has_value()) {
            fn(final_ln_->gamma(), grads.final_ln->d_gamma, false);
            fn(final_ln_->beta(), grads.final_ln->d_beta, false);
        }
        if (!tie_weights_ && lm_head_.has_value()) {
            fn(lm_head_->weights().data(), grads.lm_head->d_weights.data(), true);
            fn(lm_head_->bias(), grads.lm_head->d_bias, false);
        }
    }

    std::size_t parameter_count() const {
        std::size_t total = 0;
        total += embeddings_.token_embedding().weights().size();
        total += embeddings_.positional_embedding().weights().size();

        for (const auto& blk : blocks_) {
            const auto& attn = blk.attention();
            total += attn.q_proj().weights().size() + attn.q_proj().bias().size();
            total += attn.k_proj().weights().size() + attn.k_proj().bias().size();
            total += attn.v_proj().weights().size() + attn.v_proj().bias().size();
            total += attn.out_proj().weights().size() + attn.out_proj().bias().size();

            total += blk.ln1().gamma().size() + blk.ln1().beta().size();

            const auto& ffn = blk.feed_forward();
            total += ffn.fc1().weights().size() + ffn.fc1().bias().size();
            total += ffn.fc2().weights().size() + ffn.fc2().bias().size();

            total += blk.ln2().gamma().size() + blk.ln2().beta().size();
        }

        if (use_final_ln_ && final_ln_.has_value()) {
            total += final_ln_->gamma().size() + final_ln_->beta().size();
        }
        if (!tie_weights_ && lm_head_.has_value()) {
            total += lm_head_->weights().size() + lm_head_->bias().size();
        }
        return total;
    }

    Embeddings<T>& embeddings() { return embeddings_; }
    const Embeddings<T>& embeddings() const { return embeddings_; }

    std::vector<TransformerBlock<T>>& blocks() { return blocks_; }
    const std::vector<TransformerBlock<T>>& blocks() const { return blocks_; }

    std::optional<LayerNorm<T>>& final_ln() { return final_ln_; }
    const std::optional<LayerNorm<T>>& final_ln() const { return final_ln_; }

    std::optional<Linear<T>>& lm_head() { return lm_head_; }
    const std::optional<Linear<T>>& lm_head() const { return lm_head_; }

    std::size_t vocab_size() const { return vocab_size_; }
    std::size_t max_seq_len() const { return max_seq_len_; }
    std::size_t n_layers() const { return n_layers_; }
    std::size_t n_heads() const { return n_heads_; }
    std::size_t d_model() const { return d_model_; }
    std::size_t d_ff() const { return d_ff_; }
    bool tie_weights() const { return tie_weights_; }
};
