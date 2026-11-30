
#include "positional_embedding.h"

#include <iostream>
#include <cmath>

int main() {
    std::cout << "===== Positional Embedding Tests =====\n";

    PositionalEmbedding<double> embedding(32, 16, 43);

    Tensor<double> output = embedding.forward(4);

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
        embedding.forward(33);
    } catch (const std::out_of_range&) {
        invalid_rejected = true;
    }

    if (!invalid_rejected) {
        std::cout << "Sequence limit handling: FAILED\n";
        return 1;
    }

    std::cout << "Sequence limit handling: PASSED\n";
    std::cout << "All positional embedding tests completed.\n";

    return 0;
}
