
#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

template <typename T>
std::vector<T> softmax(const std::vector<T>& input) {

    if (input.empty()) {
        throw std::invalid_argument(
            "Softmax input cannot be empty"
        );
    }

    // Find maximum in the original numerical type.
    T max_value = input[0];

    for (std::size_t i = 1; i < input.size(); ++i) {
        if (input[i] > max_value) {
            max_value = input[i];
        }
    }

    // Calculate exponentials using T arithmetic.
    std::vector<T> exponentials(input.size());

    T sum = T(0);

    using std::exp;

    for (std::size_t i = 0; i < input.size(); ++i) {

        const T shifted_value = input[i] - max_value;

        exponentials[i] = exp(shifted_value);

        sum += exponentials[i];
    }

    if (!(sum > T(0))) {
        throw std::runtime_error(
            "Softmax normalization sum is not positive"
        );
    }

    // Normalize using T arithmetic.
    std::vector<T> result(input.size());

    for (std::size_t i = 0; i < input.size(); ++i) {
        result[i] = exponentials[i] / sum;
    }

    return result;
}
