
#include "linear.h"

#include <iostream>
#include <cmath>

int main() {

    std::cout << "===== Linear Layer Tests =====\n";

    Linear<double> linear(4, 3, 42);

    Tensor<double> input({2, 4});

    // Two input token vectors.
    double values[] = {
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0
    };

    for (std::size_t i = 0; i < 8; ++i) {
        input[i] = values[i];
    }

    Tensor<double> output = linear.forward(input);

    std::cout << "Output shape: "
              << output.dimension(0) << " x "
              << output.dimension(1) << "\n";

    if (output.dimension(0) != 2 ||
        output.dimension(1) != 3) {
        std::cout << "Output dimensions: FAILED\n";
        return 1;
    }

    std::cout << "Output dimensions: PASSED\n";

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

    // Test that the layer rejects an incorrect input width.
    bool invalid_rejected = false;

    try {
        Tensor<double> wrong_input({2, 5});
        linear.forward(wrong_input);
    }
    catch (const std::invalid_argument&) {
        invalid_rejected = true;
    }

    if (!invalid_rejected) {
        std::cout << "Invalid input handling: FAILED\n";
        return 1;
    }

    std::cout << "Invalid input handling: PASSED\n";

    std::cout << "All linear layer tests completed.\n";

    return 0;
}
