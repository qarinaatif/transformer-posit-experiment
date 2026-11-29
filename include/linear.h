
#pragma once

#include "tensor.h"

#include <cstddef>
#include <vector>
#include <random>
#include <cmath>
#include <stdexcept>

template <typename T>
class Linear {
private:
    std::size_t in_features_;
    std::size_t out_features_;

    // Shape: [input features, output features]
    Tensor<T> weights_;

    // Shape: [output features]
    std::vector<T> bias_;

public:
    Linear(
        std::size_t in_features,
        std::size_t out_features,
        unsigned int seed = 42,
        double init_stddev = -1.0
    )
        : in_features_(in_features),
          out_features_(out_features),
          weights_({in_features, out_features}),
          bias_(out_features, T(0)) {

        if (in_features == 0 || out_features == 0) {
            throw std::invalid_argument(
                "Linear layer dimensions must be positive"
            );
        }

        // Use explicit stddev when provided (e.g., 0.02 for GPT-1);
        // otherwise default to Xavier-style normal initialization.
        const double stddev = (init_stddev > 0.0)
            ? init_stddev
            : std::sqrt(2.0 / static_cast<double>(
                  in_features + out_features
              ));

        std::mt19937 generator(seed);
        std::normal_distribution<double> distribution(0.0, stddev);

        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_[i] = T(distribution(generator));
        }
    }

    // Input shape: [sequence length, input features]
    // Output shape: [sequence length, output features]
    Tensor<T> forward(const Tensor<T>& input) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "Linear layer expects a 2D input tensor"
            );
        }

        if (input.dimension(1) != in_features_) {
            throw std::invalid_argument(
                "Linear layer input feature mismatch"
            );
        }

        const std::size_t sequence_length = input.dimension(0);

        Tensor<T> output({
            sequence_length,
            out_features_
        });

        for (std::size_t i = 0; i < sequence_length; ++i) {
            for (std::size_t j = 0; j < out_features_; ++j) {

                T sum = bias_[j];

                for (std::size_t k = 0; k < in_features_; ++k) {
                    sum += input[i * in_features_ + k] *
                           weights_[k * out_features_ + j];
                }

                output[i * out_features_ + j] = sum;
            }
        }

        return output;
    }

    Tensor<T>& weights() {
        return weights_;
    }

    const Tensor<T>& weights() const {
        return weights_;
    }

    std::vector<T>& bias() {
        return bias_;
    }

    const std::vector<T>& bias() const {
        return bias_;
    }

    std::size_t in_features() const {
        return in_features_;
    }

    std::size_t out_features() const {
        return out_features_;
    }

    Tensor<T> backward(
        const Tensor<T>& input,
        const Tensor<T>& d_output,
        Tensor<T>& d_weights,
        std::vector<T>& d_bias,
        bool accumulate = true
    ) const {

        if (input.rank() != 2 || d_output.rank() != 2) {
            throw std::invalid_argument(
                "Linear backward expects 2D input and d_output tensors"
            );
        }

        const std::size_t seq_len = input.dimension(0);
        if (input.dimension(1) != in_features_ ||
            d_output.dimension(0) != seq_len ||
            d_output.dimension(1) != out_features_) {
            throw std::invalid_argument(
                "Linear backward dimension mismatch"
            );
        }

        if (d_weights.shape() != weights_.shape()) {
            d_weights = Tensor<T>(weights_.shape(), T(0));
        } else if (!accumulate) {
            d_weights.fill(T(0));
        }

        if (d_bias.size() != out_features_) {
            d_bias.assign(out_features_, T(0));
        } else if (!accumulate) {
            std::fill(d_bias.begin(), d_bias.end(), T(0));
        }

        // d_bias[j] += sum_i d_output[i, j]
        for (std::size_t i = 0; i < seq_len; ++i) {
            for (std::size_t j = 0; j < out_features_; ++j) {
                d_bias[j] += d_output[i * out_features_ + j];
            }
        }

        // d_weights[k, j] += sum_i input[i, k] * d_output[i, j]
        for (std::size_t k = 0; k < in_features_; ++k) {
            for (std::size_t j = 0; j < out_features_; ++j) {
                T sum = T(0);
                for (std::size_t i = 0; i < seq_len; ++i) {
                    sum += input[i * in_features_ + k] *
                           d_output[i * out_features_ + j];
                }
                d_weights[k * out_features_ + j] += sum;
            }
        }

        // d_input[i, k] = sum_j d_output[i, j] * weights_[k, j]
        Tensor<T> d_input({seq_len, in_features_}, T(0));
        for (std::size_t i = 0; i < seq_len; ++i) {
            for (std::size_t k = 0; k < in_features_; ++k) {
                T sum = T(0);
                for (std::size_t j = 0; j < out_features_; ++j) {
                    sum += d_output[i * out_features_ + j] *
                           weights_[k * out_features_ + j];
                }
                d_input[i * in_features_ + k] = sum;
            }
        }

        return d_input;
    }
};

template <typename T>
struct LinearGrads {
    Tensor<T> d_weights;
    std::vector<T> d_bias;

    LinearGrads() = default;
    LinearGrads(std::size_t in_features, std::size_t out_features)
        : d_weights({in_features, out_features}, T(0)),
          d_bias(out_features, T(0)) {}

    void zero_grad() {
        if (d_weights.size() > 0) {
            d_weights.fill(T(0));
        }
        std::fill(d_bias.begin(), d_bias.end(), T(0));
    }
};
