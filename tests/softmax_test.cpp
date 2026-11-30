
#include "softmax.h"

#include <iostream>
#include <cmath>

int main() {

    std::cout << "===== Softmax Tests =====\n";

    std::vector<double> input = {
        1.0, 2.0, 3.0
    };

    std::vector<double> result = softmax(input);

    double sum = 0.0;

    std::cout << "\nSoftmax output:\n";

    for (double value : result) {
        std::cout << value << " ";
        sum += value;
    }

    std::cout << "\n\nProbability sum: " << sum << "\n";

    if (std::abs(sum - 1.0) < 1e-9) {
        std::cout << "Normalization: PASSED\n";
    } else {
        std::cout << "Normalization: FAILED\n";
        return 1;
    }

    if (result[0] < result[1] &&
        result[1] < result[2]) {
        std::cout << "Probability ordering: PASSED\n";
    } else {
        std::cout << "Probability ordering: FAILED\n";
        return 1;
    }

    // Test numerical stability with large values.
    std::vector<double> large_input = {
        1000.0, 1001.0, 1002.0
    };

    std::vector<double> large_result =
        softmax(large_input);

    double large_sum = 0.0;

    for (double value : large_result) {
        large_sum += value;
    }

    if (std::isfinite(large_sum) &&
        std::abs(large_sum - 1.0) < 1e-9) {
        std::cout << "Numerical stability: PASSED\n";
    } else {
        std::cout << "Numerical stability: FAILED\n";
        return 1;
    }

    std::cout << "\nAll softmax tests completed.\n";

    return 0;
}
