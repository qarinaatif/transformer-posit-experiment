#pragma once

#include "linear.h"
#include "model_config.h"
#include "numeric_types.h"
#include "tensor.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

template <typename T>
inline T gelu_scalar(const T& x) {
    // Hendrycks & Gimpel (2016) / GPT-1 (Radford et al., 2018) tanh approximation:
    // GELU(x) = 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    // Guard extreme |x| >= 12 where tanh saturates to +-1 to prevent x^3 overflow in FP16.
    if (x >= T(12.0)) {
        return x;
    }
    if (x <= T(-12.0)) {
        return T(0.0);
    }

    const T half = T(0.5);
    const T one = T(1.0);
    const T sqrt_2_over_pi = T(0.7978845608028654);
    const T coeff = T(0.044715);

    const T x3 = x * x * x;
    const T inner = sqrt_2_over_pi * (x + coeff * x3);

    using std::tanh;
    const T tanh_val = tanh(inner);

    return half * x * (one + tanh_val);
}

template <typename T>
inline T gelu_backward_scalar(const T& x) {
    // Exact derivative of the tanh GELU approximation strictly in T.
    // Guard extreme |x| >= 12 to avoid 0 * inf -> NaN in FP16.
    if (x >= T(12.0)) {
        return T(1.0);
    }
    if (x <= T(-12.0)) {
        return T(0.0);
    }

    const T half = T(0.5);
    const T one = T(1.0);
    const T three = T(3.0);
    const T sqrt_2_over_pi = T(0.7978845608028654);
    const T coeff = T(0.044715);

    const T x2 = x * x;
    const T x3 = x2 * x;
    const T inner = sqrt_2_over_pi * (x + coeff * x3);

    using std::tanh;
    const T t = tanh(inner);
    const T sech2 = one - t * t;
    if (sech2 == T(0.0)) {
        return half * (one + t);
    }

    const T du_dx = sqrt_2_over_pi * (one + three * coeff * x2);
    return half * (one + t) + half * x * sech2 * du_dx;
}

template <typename T>
struct FeedForwardCache {
    Tensor<T> input;    // [seq_len, d_model]
    Tensor<T> fc1_out;  // [seq_len, d_ff]
    Tensor<T> gelu_out; // [seq_len, d_ff]
    Tensor<T> output;   // [seq_len, d_model]
};

template <typename T>
struct FeedForwardGrads {
    LinearGrads<T> fc1;
    LinearGrads<T> fc2;

    FeedForwardGrads() = default;
    FeedForwardGrads(std::size_t d_model, std::size_t d_ff)
        : fc1(d_model, d_ff),
          fc2(d_ff, d_model) {}

    void zero_grad() {
        fc1.zero_grad();
        fc2.zero_grad();
    }
};

template <typename T>
class FeedForward {
private:
    std::size_t d_model_;
    std::size_t d_ff_;

    Linear<T> fc1_;
    Linear<T> fc2_;

public:
    FeedForward(
        std::size_t d_model = model_config::D_MODEL,
        std::size_t d_ff = model_config::D_FF,
        unsigned int seed = 42,
        double init_stddev = model_config::INIT_STDDEV
    )
        : d_model_(d_model),
          d_ff_(d_ff),
          fc1_(d_model, d_ff, seed, init_stddev),
          fc2_(d_ff, d_model, seed + 1, init_stddev) {

        if (d_model == 0 || d_ff == 0) {
            throw std::invalid_argument(
                "FeedForward dimensions must be positive"
            );
        }
    }

    Tensor<T> forward_with_cache(
        const Tensor<T>& input,
        FeedForwardCache<T>& cache
    ) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "FeedForward expects a 2D tensor [seq_len, d_model]"
            );
        }

        if (input.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "FeedForward input feature dimension mismatch"
            );
        }

        cache.input = input;
        cache.fc1_out = fc1_.forward(input);

        cache.gelu_out = Tensor<T>(cache.fc1_out.shape());
        for (std::size_t i = 0; i < cache.fc1_out.size(); ++i) {
            cache.gelu_out[i] = gelu_scalar(cache.fc1_out[i]);
        }

        cache.output = fc2_.forward(cache.gelu_out);
        return cache.output;
    }

    Tensor<T> forward(const Tensor<T>& input) const {
        FeedForwardCache<T> cache;
        return forward_with_cache(input, cache);
    }

    Tensor<T> backward(
        const FeedForwardCache<T>& cache,
        const Tensor<T>& d_output,
        FeedForwardGrads<T>& grads,
        bool accumulate = true
    ) const {

        const std::size_t seq_len = cache.input.dimension(0);
        if (d_output.rank() != 2 ||
            d_output.dimension(0) != seq_len ||
            d_output.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "FeedForward backward dimension mismatch"
            );
        }

        if (!accumulate) {
            grads.zero_grad();
        }

        const Tensor<T> d_gelu = fc2_.backward(
            cache.gelu_out,
            d_output,
            grads.fc2.d_weights,
            grads.fc2.d_bias,
            true
        );

        Tensor<T> d_fc1(cache.fc1_out.shape());
        for (std::size_t i = 0; i < d_gelu.size(); ++i) {
            d_fc1[i] = d_gelu[i] * gelu_backward_scalar(cache.fc1_out[i]);
        }

        return fc1_.backward(
            cache.input,
            d_fc1,
            grads.fc1.d_weights,
            grads.fc1.d_bias,
            true
        );
    }

    Linear<T>& fc1() { return fc1_; }
    const Linear<T>& fc1() const { return fc1_; }

    Linear<T>& fc2() { return fc2_; }
    const Linear<T>& fc2() const { return fc2_; }

    std::size_t d_model() const { return d_model_; }
    std::size_t d_ff() const { return d_ff_; }
};
