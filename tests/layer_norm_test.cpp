
#include "layer_norm.h"

#include <iostream>
#include <cmath>

int main() {

    std::cout << "===== Layer Normalization Tests =====\n";

    LayerNorm<double> layer_norm(4);

    Tensor<double> input({2, 4});

    double values[] = {
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0
    };

    for (std::size_t i = 0; i < 8; ++i) {
        input[i] = values[i];
    }

    Tensor<double> output = layer_norm.forward(input);

    std::cout << "Output shape: "
              << output.dimension(0) << " x "
              << output.dimension(1) << "\n";

    if (output.dimension(0) != 2 ||
        output.dimension(1) != 4) {
        std::cout << "Output dimensions: FAILED\n";
        return 1;
    }

    std::cout << "Output dimensions: PASSED\n";

    // Each row should have approximately zero mean.
    bool zero_mean = true;

    for (std::size_t row = 0; row < 2; ++row) {

        double mean = 0.0;

        for (std::size_t j = 0; j < 4; ++j) {
            mean += output[row * 4 + j];
        }

        mean /= 4.0;

        if (std::abs(mean) > 1e-8) {
            zero_mean = false;
            break;
        }
    }

    if (!zero_mean) {
        std::cout << "Zero mean: FAILED\n";
        return 1;
    }

    std::cout << "Zero mean: PASSED\n";

    // Each row should have approximately unit variance.
    bool unit_variance = true;

    for (std::size_t row = 0; row < 2; ++row) {

        double variance = 0.0;

        for (std::size_t j = 0; j < 4; ++j) {
            const double value = output[row * 4 + j];
            variance += value * value;
        }

        variance /= 4.0;

        if (std::abs(variance - 1.0) > 1e-4) {
            unit_variance = false;
            break;
        }
    }

    if (!unit_variance) {
        std::cout << "Unit variance: FAILED\n";
        return 1;
    }

    std::cout << "Unit variance: PASSED\n";

    bool finite = true;

    for (std::size_t i = 0; i < output.size(); ++i) {
        if (!std::isfinite(output[i])) {
            finite = false;
            break;
        }
    }

    if (!finite) {
        std::cout << "Finite output values: FAILED\n";
        return 1;
    }

    std::cout << "Finite output values: PASSED\n";

    std::cout << "All layer normalization tests completed.\n";

    return 0;
}
