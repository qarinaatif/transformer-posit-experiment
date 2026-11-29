
#include "embeddings.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    std::cout << "===== Combined Embeddings Tests =====\n";

    Embeddings<double> embeddings(100, 16, 32, 42);

    std::vector<std::size_t> tokens = {5, 12, 27, 8};

    Tensor<double> output = embeddings.forward(tokens);

    std::cout << "Output shape: "
              << output.dimension(0) << " x "
              << output.dimension(1) << "\n";

    if (output.dimension(0) != 4 ||
        output.dimension(1) != 16) {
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
        std::cout << "Finite values: FAILED\n";
        return 1;
    }

    std::cout << "Finite values: PASSED\n";

    std::cout << "All combined embedding tests completed.\n";

    return 0;
}
