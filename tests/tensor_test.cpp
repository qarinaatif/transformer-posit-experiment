
#include "tensor.h"

#include <iostream>
#include <cmath>

int main() {

    std::cout << "===== Tensor Operation Tests =====\n";

    // Create matrix A (2 x 3)
    Tensor<double> A({2, 3});

    A[0] = 1.0;
    A[1] = 2.0;
    A[2] = 3.0;
    A[3] = 4.0;
    A[4] = 5.0;
    A[5] = 6.0;

    // Create matrix B (3 x 2)
    Tensor<double> B({3, 2});

    B[0] = 7.0;
    B[1] = 8.0;
    B[2] = 9.0;
    B[3] = 10.0;
    B[4] = 11.0;
    B[5] = 12.0;

    // Test matrix multiplication
    Tensor<double> C = matmul(A, B);

    std::cout << "\nMatrix multiplication result:\n";

    for (std::size_t i = 0; i < C.size(); ++i) {
        std::cout << C[i] << " ";
        if ((i + 1) % 2 == 0) {
            std::cout << "\n";
        }
    }

    // Expected result:
    // 58  64
    // 139 154

    if (std::abs(C[0] - 58.0) < 1e-9 &&
        std::abs(C[1] - 64.0) < 1e-9 &&
        std::abs(C[2] - 139.0) < 1e-9 &&
        std::abs(C[3] - 154.0) < 1e-9) {

        std::cout << "\nMatrix multiplication: PASSED\n";
    } else {
        std::cout << "\nMatrix multiplication: FAILED\n";
        return 1;
    }

    // Test addition
    Tensor<double> D = A + A;

    if (D[0] == 2.0 && D[5] == 12.0) {
        std::cout << "Addition: PASSED\n";
    } else {
        std::cout << "Addition: FAILED\n";
        return 1;
    }

    // Test subtraction
    Tensor<double> E = A - A;

    if (E[0] == 0.0 && E[5] == 0.0) {
        std::cout << "Subtraction: PASSED\n";
    } else {
        std::cout << "Subtraction: FAILED\n";
        return 1;
    }

    // Test scalar multiplication
    Tensor<double> F = A * 2.0;

    if (F[0] == 2.0 && F[5] == 12.0) {
        std::cout << "Scalar multiplication: PASSED\n";
    } else {
        std::cout << "Scalar multiplication: FAILED\n";
        return 1;
    }

    std::cout << "\nAll tensor tests completed.\n";

    return 0;
}
