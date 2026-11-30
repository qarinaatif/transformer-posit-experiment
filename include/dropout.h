#pragma once

#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

template <typename T>
struct DropoutCache {
    std::vector<std::uint8_t> keep;
    T scale = T(1);
    bool active = false;
};

inline void validate_dropout_rate(double rate) {
    if (rate < 0.0 || rate >= 1.0) {
        throw std::invalid_argument("Dropout rate must be in [0, 1).");
    }
}

template <typename T, typename RandomEngine>
Tensor<T> dropout_forward(
    const Tensor<T>& input,
    double rate,
    bool training,
    RandomEngine& random_engine,
    DropoutCache<T>& cache
) {
    validate_dropout_rate(rate);
    cache.active = training && rate > 0.0;
    cache.keep.clear();

    if (!cache.active) {
        cache.scale = T(1);
        return input;
    }

    cache.keep.resize(input.size());
    cache.scale = T(1) / (T(1) - T(rate));
    std::bernoulli_distribution keep_value(1.0 - rate);
    Tensor<T> output(input.shape(), T(0));

    for (std::size_t i = 0; i < input.size(); ++i) {
        cache.keep[i] = static_cast<std::uint8_t>(keep_value(random_engine));
        if (cache.keep[i] != 0) {
            output[i] = input[i] * cache.scale;
        }
    }
    return output;
}

template <typename T>
Tensor<T> dropout_backward(
    const Tensor<T>& output_gradient,
    const DropoutCache<T>& cache
) {
    if (!cache.active) {
        return output_gradient;
    }
    if (cache.keep.size() != output_gradient.size()) {
        throw std::invalid_argument("Dropout backward shape does not match its forward pass.");
    }

    Tensor<T> input_gradient(output_gradient.shape(), T(0));
    for (std::size_t i = 0; i < output_gradient.size(); ++i) {
        if (cache.keep[i] != 0) {
            input_gradient[i] = output_gradient[i] * cache.scale;
        }
    }
    return input_gradient;
}
