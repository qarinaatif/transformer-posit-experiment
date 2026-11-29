#pragma once

#include "attention.h"
#include "dropout.h"
#include "feed_forward.h"
#include "layer_norm.h"
#include "model_config.h"
#include "numeric_types.h"
#include "tensor.h"

#include <cstddef>
#include <random>
#include <stdexcept>

template <typename T>
struct TransformerBlockCache {
    Tensor<T> input;                // [seq_len, d_model]
    AttentionCache<T> attn_cache;
    DropoutCache<T> attn_residual_dropout;
    Tensor<T> residual1;            // input + dropped attention output
    LayerNormCache<T> ln1_cache;
    Tensor<T> ln1_out;              // LN1(input), supplied to attention
    FeedForwardCache<T> ffn_cache;
    DropoutCache<T> ffn_residual_dropout;
    Tensor<T> ln2_out;              // LN2(residual1), supplied to feed-forward
    Tensor<T> residual2;            // residual1 + dropped feed-forward output
    LayerNormCache<T> ln2_cache;
    Tensor<T> output;               // residual2
};

template <typename T>
struct TransformerBlockGrads {
    AttentionGrads<T> attn;
    LayerNormGrads<T> ln1;
    FeedForwardGrads<T> ffn;
    LayerNormGrads<T> ln2;

    TransformerBlockGrads() = default;
    TransformerBlockGrads(std::size_t d_model, std::size_t d_ff)
        : attn(d_model),
          ln1(d_model),
          ffn(d_model, d_ff),
          ln2(d_model) {}

    void zero_grad() {
        attn.zero_grad();
        ln1.zero_grad();
        ffn.zero_grad();
        ln2.zero_grad();
    }
};

// GPT-2-style Pre-LayerNorm block:
//   h1 = x + Dropout(CausalSelfAttention(LayerNorm1(x)))
//   h2 = h1 + Dropout(FeedForward(LayerNorm2(h1)))
// All arithmetic is performed strictly in T.
template <typename T>
class TransformerBlock {
private:
    std::size_t d_model_;
    std::size_t n_heads_;
    std::size_t d_ff_;

    MultiHeadAttention<T> attn_;
    LayerNorm<T> ln1_;
    FeedForward<T> ffn_;
    LayerNorm<T> ln2_;
    double dropout_rate_;
    mutable std::mt19937 attn_residual_rng_;
    mutable std::mt19937 ffn_residual_rng_;

public:
    TransformerBlock(
        std::size_t d_model = model_config::D_MODEL,
        std::size_t n_heads = model_config::N_HEADS,
        std::size_t d_ff = model_config::D_FF,
        unsigned int seed = 42,
        double init_stddev = model_config::INIT_STDDEV,
        double ln_eps = model_config::LAYER_NORM_EPS,
        double dropout_rate = model_config::DROPOUT_RATE
    )
        : d_model_(d_model),
          n_heads_(n_heads),
          d_ff_(d_ff),
          attn_(d_model, n_heads, seed, init_stddev, dropout_rate),
          ln1_(d_model, T(ln_eps)),
          ffn_(d_model, d_ff, seed + 10, init_stddev),
          ln2_(d_model, T(ln_eps)),
          dropout_rate_(dropout_rate),
          attn_residual_rng_(seed + 20),
          ffn_residual_rng_(seed + 21) {
        validate_dropout_rate(dropout_rate_);
    }

    Tensor<T> forward_with_cache(
        const Tensor<T>& input,
        TransformerBlockCache<T>& cache,
        bool training = false
    ) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "TransformerBlock expects a 2D tensor [seq_len, d_model]"
            );
        }

        if (input.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "TransformerBlock input feature dimension mismatch"
            );
        }

        cache.input = input;

        // Pre-normalize each sublayer input; residual paths stay unnormalized.
        cache.ln1_out = ln1_.forward_with_cache(input, cache.ln1_cache);
        const Tensor<T> attn_out =
            attn_.forward_with_cache(cache.ln1_out, cache.attn_cache, training);
        const Tensor<T> dropped_attn_out = dropout_forward(
            attn_out,
            dropout_rate_,
            training,
            attn_residual_rng_,
            cache.attn_residual_dropout
        );
        cache.residual1 = input + dropped_attn_out;

        cache.ln2_out = ln2_.forward_with_cache(cache.residual1, cache.ln2_cache);
        const Tensor<T> ffn_out =
            ffn_.forward_with_cache(cache.ln2_out, cache.ffn_cache);
        const Tensor<T> dropped_ffn_out = dropout_forward(
            ffn_out,
            dropout_rate_,
            training,
            ffn_residual_rng_,
            cache.ffn_residual_dropout
        );
        cache.residual2 = cache.residual1 + dropped_ffn_out;
        cache.output = cache.residual2;

        return cache.output;
    }

    Tensor<T> forward(const Tensor<T>& input) const {
        TransformerBlockCache<T> cache;
        return forward_with_cache(input, cache);
    }

    Tensor<T> backward(
        const TransformerBlockCache<T>& cache,
        const Tensor<T>& d_output,
        TransformerBlockGrads<T>& grads,
        bool accumulate = true
    ) const {

        if (!accumulate) {
            grads.zero_grad();
        }

        // Each residual path contributes directly, while the other branch
        // propagates through dropout, its sublayer, and its pre-normalization.
        const Tensor<T> d_ffn_out = dropout_backward(
            d_output, cache.ffn_residual_dropout
        );
        const Tensor<T> d_ln2_out = ffn_.backward(
            cache.ffn_cache, d_ffn_out, grads.ffn, true
        );
        const Tensor<T> d_res1_from_ffn = ln2_.backward(
            cache.ln2_cache, d_ln2_out, grads.ln2, true
        );
        const Tensor<T> d_res1 = d_output + d_res1_from_ffn;

        const Tensor<T> d_attn_out = dropout_backward(
            d_res1, cache.attn_residual_dropout
        );
        const Tensor<T> d_ln1_out = attn_.backward(
            cache.attn_cache, d_attn_out, grads.attn, true
        );
        const Tensor<T> d_x_from_attn = ln1_.backward(
            cache.ln1_cache, d_ln1_out, grads.ln1, true
        );

        return d_res1 + d_x_from_attn;
    }

    MultiHeadAttention<T>& attention() { return attn_; }
    const MultiHeadAttention<T>& attention() const { return attn_; }

    LayerNorm<T>& ln1() { return ln1_; }
    const LayerNorm<T>& ln1() const { return ln1_; }

    FeedForward<T>& feed_forward() { return ffn_; }
    const FeedForward<T>& feed_forward() const { return ffn_; }

    LayerNorm<T>& ln2() { return ln2_; }
    const LayerNorm<T>& ln2() const { return ln2_; }

    std::size_t d_model() const { return d_model_; }
    std::size_t n_heads() const { return n_heads_; }
    std::size_t d_ff() const { return d_ff_; }
};
