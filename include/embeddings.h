
#pragma once

#include "token_embedding.h"
#include "positional_embedding.h"

#include <cstddef>
#include <vector>
#include <stdexcept>

template <typename T>
class Embeddings {
private:
    TokenEmbedding<T> token_embedding_;
    PositionalEmbedding<T> positional_embedding_;

public:
    Embeddings(
        std::size_t vocab_size,
        std::size_t d_model,
        std::size_t max_seq_len,
        unsigned int seed = 42
    )
        : token_embedding_(vocab_size, d_model, seed),
          positional_embedding_(max_seq_len, d_model, seed + 1) {}

    Tensor<T> forward(
        const std::vector<std::size_t>& token_ids
    ) const {

        if (token_ids.empty()) {
            throw std::invalid_argument(
                "Token sequence cannot be empty"
            );
        }

        Tensor<T> token_vectors =
            token_embedding_.forward(token_ids);

        Tensor<T> position_vectors =
            positional_embedding_.forward(token_ids.size());

        Tensor<T> output({
            token_ids.size(),
            token_embedding_.d_model()
        });

        for (std::size_t i = 0; i < output.size(); ++i) {
            output[i] = token_vectors[i] + position_vectors[i];
        }

        return output;
    }

    TokenEmbedding<T>& token_embedding() {
        return token_embedding_;
    }

    const TokenEmbedding<T>& token_embedding() const {
        return token_embedding_;
    }

    PositionalEmbedding<T>& positional_embedding() {
        return positional_embedding_;
    }

    const PositionalEmbedding<T>& positional_embedding() const {
        return positional_embedding_;
    }

    void backward(
        const std::vector<std::size_t>& token_ids,
        const Tensor<T>& d_output,
        Tensor<T>& d_token_weights,
        Tensor<T>& d_pos_weights,
        bool accumulate = true
    ) const {
        token_embedding_.backward(
            token_ids, d_output, d_token_weights, accumulate
        );
        positional_embedding_.backward(
            token_ids.size(), d_output, d_pos_weights, accumulate
        );
    }
};

template <typename T>
struct EmbeddingsGrads {
    Tensor<T> d_token_weights;
    Tensor<T> d_pos_weights;

    EmbeddingsGrads() = default;
    EmbeddingsGrads(
        std::size_t vocab_size,
        std::size_t max_seq_len,
        std::size_t d_model
    )
        : d_token_weights({vocab_size, d_model}, T(0)),
          d_pos_weights({max_seq_len, d_model}, T(0)) {}

    void zero_grad() {
        if (d_token_weights.size() > 0) d_token_weights.fill(T(0));
        if (d_pos_weights.size() > 0) d_pos_weights.fill(T(0));
    }
};
