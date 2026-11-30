#ifndef NUMERIC_TYPES_H
#define NUMERIC_TYPES_H

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <sw/universal/number/bfloat16/bfloat16.hpp>
#include <sw/universal/number/cfloat/cfloat.hpp>
#include <sw/universal/number/posit/posit.hpp>

// IEEE-754 binary32 control using native C++ float arithmetic.
using FP32_Type = float;

// IEEE-754 binary16 (FP16): 16 bits total, 5 exponent bits, subnormals enabled.
// Universal's default cfloat<16, 5> disables subnormals (minpos = 2^-14 ~= 6.10e-5),
// which causes standard epsilon = 1e-5 to underflow to zero. sw::universal::half enables
// subnormals (denorm_min = 2^-24 ~= 5.96e-8), matching IEEE-754 binary16.
using FP16_Type = sw::universal::half;

// Same 16/5/10 field widths, but with subnormal values disabled.
// This is an experimental cfloat variant, not standard IEEE-754 binary16 behavior.
using FP16_NoSubnormals_Type =
    sw::universal::cfloat<16, 5, std::uint16_t, false, false, false>;

// Google Brain Float 16: 16 bits with 8 exponent bits and 7 fraction bits.
using BFloat16_Type = sw::universal::bfloat16;

// Posit16: 16 bits total, es = 1 exponent bit.
using Posit16_Type = sw::universal::posit<16, 1>;

// High-precision reference type (64-bit IEEE-754 double).
using Reference_Type = double;

namespace numeric_utils {

template <typename T>
inline bool is_finite(const T& value) {
    using std::isfinite;
    return isfinite(value);
}

template <typename T>
inline bool is_nan_or_nar(const T& value) {
    using std::isnan;
    return isnan(value);
}

template <typename T>
inline double to_double_for_logging(const T& value) {
    return static_cast<double>(value);
}

} // namespace numeric_utils

#endif
