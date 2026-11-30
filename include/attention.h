#pragma once

#include "dropout.h"
#include "linear.h"
#include "model_config.h"
#include "numeric_types.h"
#include "softmax.h"
#include "tensor.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

template <typename T>
struct AttentionCache {
    Tensor<T> input;           // [seq_len, d_model]
    Tensor<T> q;               // [seq_len, d_model]
    Tensor<T> k;               // [seq_len, d_model]
    Tensor<T> v;               // [seq_len, d_model]
    Tensor<T> scaled_scores;   // [n_heads, seq_len, seq_len]
    Tensor<T> attention_probs; // [n_heads, seq_len, seq_len]
    Tensor<T> dropped_attention_probs; // [n_heads, seq_len, seq_len]
    DropoutCache<T> attention_dropout;
    Tensor<T> context;         // [seq_len, d_model]
    Tensor<T> output;          // [seq_len, d_model]
};

template <typename T>
struct AttentionGrads {
    LinearGrads<T> q;
    LinearGrads<T> k;
    LinearGrads<T> v;
    LinearGrads<T> out;

    AttentionGrads() = default;
    explicit AttentionGrads(std::size_t d_model)
        : q(d_model, d_model),
          k(d_model, d_model),
          v(d_model, d_model),
          out(d_model, d_model) {}

    void zero_grad() {
        q.zero_grad();
        k.zero_grad();
        v.zero_grad();
        out.zero_grad();
    }
};

template <typename T>
class MultiHeadAttention {
private:
    std::size_t d_model_;
    std::size_t n_heads_;
    std::size_t d_head_;

    Linear<T> q_proj_;
    Linear<T> k_proj_;
    Linear<T> v_proj_;
    Linear<T> out_proj_;
    double dropout_rate_;
    mutable std::mt19937 dropout_rng_;

public:
    MultiHeadAttention(
        std::size_t d_model = model_config::D_MODEL,
        std::size_t n_heads = model_config::N_HEADS,
        unsigned int seed = 42,
        double init_stddev = model_config::INIT_STDDEV,
        double dropout_rate = model_config::DROPOUT_RATE
    )
        : d_model_(d_model),
          n_heads_(n_heads),
          d_head_(n_heads > 0 ? d_model / n_heads : 0),
          q_proj_(d_model, d_model, seed, init_stddev),
          k_proj_(d_model, d_model, seed + 1, init_stddev),
          v_proj_(d_model, d_model, seed + 2, init_stddev),
          out_proj_(d_model, d_model, seed + 3, init_stddev),
          dropout_rate_(dropout_rate),
          dropout_rng_(seed + 4) {

        if (d_model == 0 || n_heads == 0) {
            throw std::invalid_argument(
                "d_model and n_heads must be positive"
            );
        }

        if (d_model % n_heads != 0) {
            throw std::invalid_argument(
                "d_model must be divisible by n_heads"
            );
        }
        validate_dropout_rate(dropout_rate_);
    }

    // Input shape:  [seq_len, d_model]
    // Output shape: [seq_len, d_model]
    // Strictly performs all model arithmetic in T (no hidden double accumulators).
    Tensor<T> forward_with_cache(
        const Tensor<T>& input,
        AttentionCache<T>& cache,
        bool training = false
    ) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "MultiHeadAttention expects a 2D tensor [seq_len, d_model]"
            );
        }

        const std::size_t seq_len = input.dimension(0);
        if (input.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "MultiHeadAttention input feature dimension mismatch"
            );
        }

        cache.input = input;
        cache.q = q_proj_.forward(input);
        cache.k = k_proj_.forward(input);
        cache.v = v_proj_.forward(input);

        cache.scaled_scores = Tensor<T>({n_heads_, seq_len, seq_len}, T(0));
        cache.attention_probs = Tensor<T>({n_heads_, seq_len, seq_len}, T(0));
        cache.context = Tensor<T>({seq_len, d_model_}, T(0));

        // Scaling factor 1 / sqrt(d_head) computed strictly in T.
        using std::sqrt;
        const T inv_sqrt_d_head = T(1) / sqrt(T(d_head_));

        for (std::size_t h = 0; h < n_heads_; ++h) {
            const std::size_t col_offset = h * d_head_;
            const std::size_t head_stride = h * seq_len * seq_len;

            for (std::size_t i = 0; i < seq_len; ++i) {
                std::vector<T> row_scores(i + 1);

                for (std::size_t j = 0; j <= i; ++j) {
                    T dot = T(0);
                    for (std::size_t d = 0; d < d_head_; ++d) {
                        dot += cache.q[i * d_model_ + col_offset + d] *
                               cache.k[j * d_model_ + col_offset + d];
                    }

                    const T scaled = dot * inv_sqrt_d_head;
                    row_scores[j] = scaled;
                    cache.scaled_scores[head_stride + i * seq_len + j] = scaled;
                }

                const std::vector<T> probs = softmax(row_scores);

                for (std::size_t j = 0; j <= i; ++j) {
                    cache.attention_probs[head_stride + i * seq_len + j] = probs[j];
                }
            }
        }

        cache.dropped_attention_probs = dropout_forward(
            cache.attention_probs,
            dropout_rate_,
            training,
            dropout_rng_,
            cache.attention_dropout
        );

        for (std::size_t h = 0; h < n_heads_; ++h) {
            const std::size_t col_offset = h * d_head_;
            const std::size_t head_stride = h * seq_len * seq_len;
            for (std::size_t i = 0; i < seq_len; ++i) {
                for (std::size_t d = 0; d < d_head_; ++d) {
                    T weighted_v = T(0);
                    for (std::size_t j = 0; j <= i; ++j) {
                        weighted_v += cache.dropped_attention_probs[
                                          head_stride + i * seq_len + j] *
                                      cache.v[j * d_model_ + col_offset + d];
                    }
                    cache.context[i * d_model_ + col_offset + d] = weighted_v;
                }
            }
        }

        cache.output = out_proj_.forward(cache.context);
        return cache.output;
    }

    Tensor<T> forward(const Tensor<T>& input) const {
        AttentionCache<T> cache;
        return forward_with_cache(input, cache);
    }

    Tensor<T> backward(
        const AttentionCache<T>& cache,
        const Tensor<T>& d_output,
        AttentionGrads<T>& grads,
        bool accumulate = true
    ) const {

        const std::size_t seq_len = cache.input.dimension(0);
        if (d_output.rank() != 2 ||
            d_output.dimension(0) != seq_len ||
            d_output.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "MultiHeadAttention backward dimension mismatch"
            );
        }

        if (!accumulate) {
            grads.zero_grad();
        }

        const Tensor<T> d_context = out_proj_.backward(
            cache.context,
            d_output,
            grads.out.d_weights,
            grads.out.d_bias,
            true
        );

        Tensor<T> d_q({seq_len, d_model_}, T(0));
        Tensor<T> d_k({seq_len, d_model_}, T(0));
        Tensor<T> d_v({seq_len, d_model_}, T(0));

        using std::sqrt;
        const T inv_sqrt_d_head = T(1) / sqrt(T(d_head_));

        for (std::size_t h = 0; h < n_heads_; ++h) {
            const std::size_t col_offset = h * d_head_;
            const std::size_t head_stride = h * seq_len * seq_len;

            for (std::size_t i = 0; i < seq_len; ++i) {
                std::vector<T> d_probs(i + 1, T(0));
                T dot_p_dp = T(0);

                for (std::size_t j = 0; j <= i; ++j) {
                    const T prob = cache.attention_probs[head_stride + i * seq_len + j];
                    T dp = T(0);
                    for (std::size_t d = 0; d < d_head_; ++d) {
                        const T dc = d_context[i * d_model_ + col_offset + d];
                        dp += dc * cache.v[j * d_model_ + col_offset + d];
                        d_v[j * d_model_ + col_offset + d] +=
                            cache.dropped_attention_probs[
                                head_stride + i * seq_len + j] * dc;
                    }
                    const std::size_t probability_index =
                        head_stride + i * seq_len + j;
                    if (cache.attention_dropout.active) {
                        dp = cache.attention_dropout.keep[probability_index] != 0
                            ? dp * cache.attention_dropout.scale
                            : T(0);
                    }
                    d_probs[j] = dp;
                    dot_p_dp += prob * dp;
                }

                // Softmax Jacobian-vector product + scaling strictly in T
                for (std::size_t j = 0; j <= i; ++j) {
                    const T prob = cache.attention_probs[head_stride + i * seq_len + j];
                    const T d_score = prob * (d_probs[j] - dot_p_dp) * inv_sqrt_d_head;

                    for (std::size_t d = 0; d < d_head_; ++d) {
                        d_q[i * d_model_ + col_offset + d] +=
                            d_score * cache.k[j * d_model_ + col_offset + d];
                        d_k[j * d_model_ + col_offset + d] +=
                            d_score * cache.q[i * d_model_ + col_offset + d];
                    }
                }
            }
        }

        const Tensor<T> d_x_q = q_proj_.backward(
            cache.input, d_q, grads.q.d_weights, grads.q.d_bias, true
        );
        const Tensor<T> d_x_k = k_proj_.backward(
            cache.input, d_k, grads.k.d_weights, grads.k.d_bias, true
        );
        const Tensor<T> d_x_v = v_proj_.backward(
            cache.input, d_v, grads.v.d_weights, grads.v.d_bias, true
        );

        return d_x_q + d_x_k + d_x_v;
    }

    Linear<T>& q_proj() { return q_proj_; }
    const Linear<T>& q_proj() const { return q_proj_; }

    Linear<T>& k_proj() { return k_proj_; }
    const Linear<T>& k_proj() const { return k_proj_; }

    Linear<T>& v_proj() { return v_proj_; }
    const Linear<T>& v_proj() const { return v_proj_; }

    Linear<T>& out_proj() { return out_proj_; }
    const Linear<T>& out_proj() const { return out_proj_; }

    std::size_t d_model() const { return d_model_; }
    std::size_t n_heads() const { return n_heads_; }
    std::size_t d_head() const { return d_head_; }
};
