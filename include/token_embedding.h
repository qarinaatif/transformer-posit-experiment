
#pragma once

#include "tensor.h"

#include <cstddef>
#include <vector>
#include <random>
#include <stdexcept>

template <typename T>
class TokenEmbedding {
private:
    std::size_t vocab_size_;
    std::size_t d_model_;

    // Shape: [vocabulary size, embedding dimension]
    Tensor<T> weights_;

public:
    TokenEmbedding(
        std::size_t vocab_size,
        std::size_t d_model,
        unsigned int seed = 42
    )
        : vocab_size_(vocab_size),
          d_model_(d_model),
          weights_({vocab_size, d_model}) {

        if (vocab_size == 0 || d_model == 0) {
            throw std::invalid_argument(
                "Embedding dimensions must be positive"
            );
        }

        std::mt19937 generator(seed);
        std::normal_distribution<double> distribution(0.0, 0.02);

        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_[i] = T(distribution(generator));
        }
    }

    Tensor<T> forward(
        const std::vector<std::size_t>& token_ids
    ) const {

        if (token_ids.empty()) {
            throw std::invalid_argument(
                "Token sequence cannot be empty"
            );
        }

        Tensor<T> output({token_ids.size(), d_model_});

        for (std::size_t pos = 0; pos < token_ids.size(); ++pos) {

            const std::size_t token_id = token_ids[pos];

            if (token_id >= vocab_size_) {
                throw std::out_of_range(
                    "Token ID exceeds vocabulary size"
                );
            }

            for (std::size_t j = 0; j < d_model_; ++j) {
                output[pos * d_model_ + j] =
                    weights_[token_id * d_model_ + j];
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

    std::size_t vocab_size() const {
        return vocab_size_;
    }

    std::size_t d_model() const {
        return d_model_;
    }

    void backward(
        const std::vector<std::size_t>& token_ids,
        const Tensor<T>& d_output,
        Tensor<T>& d_weights,
        bool accumulate = true
    ) const {
        if (d_output.rank() != 2 ||
            d_output.dimension(0) != token_ids.size() ||
            d_output.dimension(1) != d_model_) {
            throw std::invalid_argument(
                "TokenEmbedding backward dimension mismatch"
            );
        }

        if (d_weights.shape() != weights_.shape()) {
            d_weights = Tensor<T>(weights_.shape(), T(0));
        } else if (!accumulate) {
            d_weights.fill(T(0));
        }

        for (std::size_t pos = 0; pos < token_ids.size(); ++pos) {
            const std::size_t token_id = token_ids[pos];
            if (token_id >= vocab_size_) {
                throw std::out_of_range("Token ID exceeds vocabulary size");
            }
            for (std::size_t j = 0; j < d_model_; ++j) {
                d_weights[token_id * d_model_ + j] +=
                    d_output[pos * d_model_ + j];
            }
        }
    }
};
