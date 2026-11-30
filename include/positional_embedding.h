
#pragma once

#include "tensor.h"

#include <cstddef>
#include <vector>
#include <random>
#include <stdexcept>

template <typename T>
class PositionalEmbedding {
private:
    std::size_t max_seq_len_;
    std::size_t d_model_;

    // Shape: [maximum sequence length, embedding dimension]
    Tensor<T> weights_;

public:
    PositionalEmbedding(
        std::size_t max_seq_len,
        std::size_t d_model,
        unsigned int seed = 43
    )
        : max_seq_len_(max_seq_len),
          d_model_(d_model),
          weights_({max_seq_len, d_model}) {

        if (max_seq_len == 0 || d_model == 0) {
            throw std::invalid_argument(
                "Positional embedding dimensions must be positive"
            );
        }

        std::mt19937 generator(seed);
        std::normal_distribution<double> distribution(0.0, 0.02);

        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_[i] = T(distribution(generator));
        }
    }

    Tensor<T> forward(std::size_t sequence_length) const {

        if (sequence_length == 0) {
            throw std::invalid_argument(
                "Sequence length cannot be zero"
            );
        }

        if (sequence_length > max_seq_len_) {
            throw std::out_of_range(
                "Sequence exceeds maximum sequence length"
            );
        }

        Tensor<T> output({sequence_length, d_model_});

        for (std::size_t pos = 0; pos < sequence_length; ++pos) {
            for (std::size_t j = 0; j < d_model_; ++j) {

                output[pos * d_model_ + j] =
                    weights_[pos * d_model_ + j];
            }
        }

        return output;
    }

    // Mutable access will allow the optimizer to update weights later.
    Tensor<T>& weights() {
        return weights_;
    }

    const Tensor<T>& weights() const {
        return weights_;
    }

    std::size_t max_seq_len() const {
        return max_seq_len_;
    }

    std::size_t d_model() const {
        return d_model_;
    }

    void backward(
        std::size_t sequence_length,
        const Tensor<T>& d_output,
        Tensor<T>& d_weights,
        bool accumulate = true
    ) const {
        if (sequence_length > max_seq_len_) {
            throw std::out_of_range(
                "Sequence exceeds maximum sequence length"
            );
        }
        if (d_output.rank() != 2 ||
            d_output.dimension(0) != sequence_length ||
            d_output.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "PositionalEmbedding backward dimension mismatch"
            );
        }

        if (d_weights.shape() != weights_.shape()) {
            d_weights = Tensor<T>(weights_.shape(), T(0));
        } else if (!accumulate) {
            d_weights.fill(T(0));
        }

        for (std::size_t pos = 0; pos < sequence_length; ++pos) {
            for (std::size_t j = 0; j < d_model_; ++j) {
                d_weights[pos * d_model_ + j] +=
                    d_output[pos * d_model_ + j];
            }
        }
    }
};
