
#include "token_embedding.h"

#include <iostream>
#include <vector>
#include <cmath>

int main() {
    std::cout << "===== Token Embedding Tests =====\n";

    TokenEmbedding<double> embedding(100, 16, 42);

    std::vector<std::size_t> tokens = {5, 12, 27, 8};

    Tensor<double> output = embedding.forward(tokens);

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

    bool invalid_rejected = false;

    try {
        embedding.forward({5, 100});
    } catch (const std::out_of_range&) {
        invalid_rejected = true;
    }

    if (!invalid_rejected) {
        std::cout << "Invalid token handling: FAILED\n";
        return 1;
    }

    std::cout << "Invalid token handling: PASSED\n";
    std::cout << "All token embedding tests completed.\n";

    return 0;
}
