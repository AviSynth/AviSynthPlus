// Avisynth+
// https://avs-plus.net
//
// This file is part of Avisynth+ which is released under GPL2+ with exception.

// Amplify / AmplifydB / Normalize sample scaling (AArch64 NEON)

#ifndef __Amplify_NEON_H__
#define __Amplify_NEON_H__

#include <cstddef>
#include <cstdint>

// Each scales the first n & ~15 samples and returns their count; the caller does the rest.
// factors[]: 'period' entries, period a multiple of 16; sample i is multiplied by factors[i % period].
// The result is the same as the C path in core/audio.cpp (round_saturate) for every sample.
size_t scale_samples_int16_neon(int16_t* samples, size_t n, const double* factors, size_t period);
size_t scale_samples_int32_neon(int32_t* samples, size_t n, const double* factors, size_t period);
size_t scale_samples_float_neon(float* samples, size_t n, const double* factors, size_t period);

#endif // __Amplify_NEON_H__
