#pragma once

#include "numeric_types.h"
#include "tensor.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace loss_detail {

// Strict T pairwise (binary-tree) summation.
// Reduces swamping/absorption across large vocabularies (e.g., 10,000 tokens)
// without introducing any higher-precision or double accumulator.
template <typename T>
inline T pairwise_sum(const T* data, std::size_t count) {
    if (count == 0) {
        return T(0);
    }
    if (count == 1) {
        return data[0];
    }
    if (count == 2) {
        return data[0] + data[1];
    }
    const std::size_t mid = count / 2;
    return pairwise_sum(data, mid) + pairwise_sum(data + mid, count - mid);
}

} // namespace loss_detail

template <typename T>
struct CrossEntropyResult {
    T loss = T(0);
    Tensor<T> probs;    // [seq_len, vocab_size]
    Tensor<T> d_logits; // [seq_len, vocab_size]

    // Perplexity is computed in double strictly for reporting/evaluation
    // outside model computation: PPL = exp(CrossEntropy).
    double perplexity_for_reporting() const {
        return std::exp(numeric_utils::to_double_for_logging(loss));
    }
};

// Computes autoregressive next-token cross-entropy loss and gradient dL/dlogits
// strictly in type T.
// Uses log-sum-exp formulation + pairwise summation in T:
//   nll[t] = log(pairwise_sum_v exp(logits[t, v] - max_t)) - (logits[t, target_t] - max_t)
template <typename T>
CrossEntropyResult<T> cross_entropy_loss(
    const Tensor<T>& logits,
    const std::vector<std::size_t>& targets,
    bool compute_grad = true
) {
    if (logits.rank() != 2) {
        throw std::invalid_argument(
            "Cross-entropy expects 2D logits [seq_len, vocab_size]"
        );
    }

    const std::size_t seq_len = logits.dimension(0);
    const std::size_t vocab_size = logits.dimension(1);

    if (targets.size() != seq_len) {
        throw std::invalid_argument(
            "Target sequence length must match logits sequence length"
        );
    }

    CrossEntropyResult<T> result;
    result.probs = Tensor<T>({seq_len, vocab_size}, T(0));
    if (compute_grad) {
        result.d_logits = Tensor<T>({seq_len, vocab_size}, T(0));
    }

    std::vector<T> token_losses(seq_len, T(0));
    const T inv_seq_len = T(1) / T(seq_len);

    using std::exp;
    using std::log;

    for (std::size_t t = 0; t < seq_len; ++t) {
        const std::size_t target_id = targets[t];
        if (target_id >= vocab_size) {
            throw std::out_of_range("Target token ID exceeds vocabulary size");
        }

        const std::size_t row_off = t * vocab_size;

        // 1. Find row maximum strictly in T
        T max_logit = logits[row_off];
        for (std::size_t v = 1; v < vocab_size; ++v) {
            if (logits[row_off + v] > max_logit) {
                max_logit = logits[row_off + v];
            }
        }

        // 2. Compute shifted exponentials strictly in T
        for (std::size_t v = 0; v < vocab_size; ++v) {
            result.probs[row_off + v] = exp(logits[row_off + v] - max_logit);
        }

        // 3. Pairwise summation of exponentials strictly in T
        const T sum_exp =
            loss_detail::pairwise_sum(&result.probs[row_off], vocab_size);

        if (!(sum_exp > T(0))) {
            throw std::runtime_error(
                "Cross-entropy softmax sum is not positive"
            );
        }

        // 4. Log-sum-exp NLL strictly in T
        const T shifted_target = logits[row_off + target_id] - max_logit;
        token_losses[t] = log(sum_exp) - shifted_target;

        // 5. Normalize probabilities and optionally compute dL/dlogits strictly in T
        const T inv_sum = T(1) / sum_exp;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            const T p = result.probs[row_off + v] * inv_sum;
            result.probs[row_off + v] = p;
            if (compute_grad) {
                const T grad = (v == target_id) ? (p - T(1)) : p;
                result.d_logits[row_off + v] = grad * inv_seq_len;
            }
        }
    }

    result.loss =
        loss_detail::pairwise_sum(token_losses.data(), seq_len) * inv_seq_len;
    return result;
}

template <typename T>
CrossEntropyResult<T> cross_entropy_loss(
    const Tensor<T>& logits,
    const std::vector<int>& targets,
    bool compute_grad = true
) {
    std::vector<std::size_t> converted(targets.size());
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (targets[i] < 0) {
            throw std::out_of_range("Negative target token ID");
        }
        converted[i] = static_cast<std::size_t>(targets[i]);
    }
    return cross_entropy_loss(logits, converted, compute_grad);
}
