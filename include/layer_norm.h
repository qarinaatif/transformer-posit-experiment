#pragma once

#include "tensor.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <vector>

template <typename T>
struct LayerNormCache {
    Tensor<T> input;       // [seq_len, features]
    std::vector<T> inv_std; // [seq_len]
    Tensor<T> x_hat;       // [seq_len, features]
};

template <typename T>
struct LayerNormGrads {
    std::vector<T> d_gamma;
    std::vector<T> d_beta;

    LayerNormGrads() = default;
    explicit LayerNormGrads(std::size_t normalized_shape)
        : d_gamma(normalized_shape, T(0)),
          d_beta(normalized_shape, T(0)) {}

    void zero_grad() {
        std::fill(d_gamma.begin(), d_gamma.end(), T(0));
        std::fill(d_beta.begin(), d_beta.end(), T(0));
    }
};

template <typename T>
class LayerNorm {
private:
    std::size_t normalized_shape_;

    std::vector<T> gamma_;
    std::vector<T> beta_;

    T epsilon_;

public:
    explicit LayerNorm(
        std::size_t normalized_shape,
        T epsilon = T(1e-5)
    )
        : normalized_shape_(normalized_shape),
          gamma_(normalized_shape, T(1)),
          beta_(normalized_shape, T(0)),
          epsilon_(T(epsilon)) {

        if (normalized_shape == 0) {
            throw std::invalid_argument(
                "LayerNorm dimension must be positive"
            );
        }

        if (!(epsilon_ >= T(0))) {
            throw std::invalid_argument(
                "LayerNorm epsilon must be non-negative in T"
            );
        }
    }

    // Input and output shape: [sequence length, features]
    // All numerical calculations use T.
    Tensor<T> forward_with_cache(
        const Tensor<T>& input,
        LayerNormCache<T>& cache
    ) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "LayerNorm expects a 2D input tensor"
            );
        }

        if (input.dimension(1) != normalized_shape_) {
            throw std::invalid_argument(
                "LayerNorm feature dimension mismatch"
            );
        }

        const std::size_t sequence_length = input.dimension(0);

        cache.input = input;
        cache.inv_std.resize(sequence_length);
        cache.x_hat = Tensor<T>({sequence_length, normalized_shape_});

        Tensor<T> output({
            sequence_length,
            normalized_shape_
        });

        const T feature_count = T(normalized_shape_);

        for (std::size_t row = 0; row < sequence_length; ++row) {

            // Calculate mean using T arithmetic.
            T mean = T(0);

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                mean += input[row * normalized_shape_ + j];
            }

            mean /= feature_count;

            // Calculate variance using T arithmetic.
            T variance = T(0);

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const T difference =
                    input[row * normalized_shape_ + j] - mean;

                variance += difference * difference;
            }

            variance /= feature_count;

            // Square root using the math overload for T.
            using std::sqrt;
            const T denominator = sqrt(variance + epsilon_);
            const T inv_std = T(1) / denominator;
            cache.inv_std[row] = inv_std;

            // Normalize and apply scale and shift using T.
            for (std::size_t j = 0; j < normalized_shape_; ++j) {

                const T value =
                    input[row * normalized_shape_ + j];

                const T normalized =
                    (value - mean) * inv_std;

                cache.x_hat[row * normalized_shape_ + j] = normalized;

                output[row * normalized_shape_ + j] =
                    normalized * gamma_[j] + beta_[j];
            }
        }

        return output;
    }

    Tensor<T> forward(const Tensor<T>& input) const {
        LayerNormCache<T> cache;
        return forward_with_cache(input, cache);
    }

    Tensor<T> backward(
        const LayerNormCache<T>& cache,
        const Tensor<T>& d_output,
        LayerNormGrads<T>& grads,
        bool accumulate = true
    ) const {

        if (d_output.rank() != 2 ||
            d_output.dimension(0) != cache.input.dimension(0) ||
            d_output.dimension(1) != normalized_shape_) {
            throw std::invalid_argument(
                "LayerNorm backward dimension mismatch"
            );
        }

        if (grads.d_gamma.size() != normalized_shape_) {
            grads.d_gamma.assign(normalized_shape_, T(0));
        } else if (!accumulate) {
            std::fill(grads.d_gamma.begin(), grads.d_gamma.end(), T(0));
        }

        if (grads.d_beta.size() != normalized_shape_) {
            grads.d_beta.assign(normalized_shape_, T(0));
        } else if (!accumulate) {
            std::fill(grads.d_beta.begin(), grads.d_beta.end(), T(0));
        }

        const std::size_t seq_len = d_output.dimension(0);
        const T feature_count = T(normalized_shape_);
        Tensor<T> d_input({seq_len, normalized_shape_}, T(0));
        std::vector<T> dx_hat(normalized_shape_);

        for (std::size_t row = 0; row < seq_len; ++row) {
            const std::size_t off = row * normalized_shape_;

            T sum_dx_hat = T(0);
            T sum_dx_hat_xhat = T(0);

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const T dy = d_output[off + j];
                const T xh = cache.x_hat[off + j];

                grads.d_beta[j] += dy;
                grads.d_gamma[j] += dy * xh;

                const T dxh = dy * gamma_[j];
                dx_hat[j] = dxh;
                sum_dx_hat += dxh;
                sum_dx_hat_xhat += dxh * xh;
            }

            const T mean_dx_hat = sum_dx_hat / feature_count;
            const T mean_dx_hat_xhat = sum_dx_hat_xhat / feature_count;
            const T inv_std = cache.inv_std[row];

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                d_input[off + j] =
                    (dx_hat[j] - mean_dx_hat - cache.x_hat[off + j] * mean_dx_hat_xhat) *
                    inv_std;
            }
        }

        return d_input;
    }

    std::vector<T>& gamma() {
        return gamma_;
    }

    const std::vector<T>& gamma() const {
        return gamma_;
    }

    std::vector<T>& beta() {
        return beta_;
    }

    const std::vector<T>& beta() const {
        return beta_;
    }

    std::size_t normalized_shape() const {
        return normalized_shape_;
    }
};
