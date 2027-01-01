// TensorForge native reference lookup. Portable C ABI version 1.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#define TF_EXPORT extern "C" __declspec(dllexport)
#else
#define TF_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int kInvalidGeometry = 1;
constexpr int kWorkspaceOrOverflow = 2;
constexpr int kInvalidPayload = 3;
constexpr int kAllocationFailure = 4;
constexpr int kUnexpectedFailure = 5;
constexpr int kUnsafeNumericRange = 6;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "TensorForge requires IEEE binary32");

bool checked_mul(std::size_t a, std::size_t b, std::size_t& result) noexcept {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        return false;
    }
    result = a * b;
    return true;
}

bool checked_add(std::size_t a, std::size_t b, std::size_t& result) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return false;
    }
    result = a + b;
    return true;
}

bool addressable(std::size_t elements, std::size_t width) noexcept {
    std::size_t bytes = 0;
    return checked_mul(elements, width, bytes)
        && bytes <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
}

std::size_t ceildiv(std::size_t x, std::size_t d) noexcept {
    return 1 + (x - 1) / d;  // Both arguments positive after geometry checks.
}

std::uint16_t read_half(const void* source, std::size_t index) noexcept {
    // Byte reads avoid alignment and strict-aliasing assumptions about the
    // runtime's float16 tensor representation.
    std::uint16_t bits;
    const auto* bytes = static_cast<const unsigned char*>(source);
    std::memcpy(&bits, bytes + index * sizeof(bits), sizeof(bits));
    return bits;
}

bool finite_half(std::uint16_t bits) noexcept {
    return (bits & 0x7c00u) != 0x7c00u;
}

float half_to_float(std::uint16_t bits) noexcept {
    std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 31u;
    std::uint32_t fraction = bits & 1023u;
    std::uint32_t result = sign;
    if (exponent != 0) {
        result |= ((exponent + 112u) << 23) | (fraction << 13);
    } else if (fraction != 0) {
        // Normalize a finite half subnormal without a floating calculation.
        exponent = 113u;
        while ((fraction & 1024u) == 0) {
            fraction <<= 1;
            --exponent;
        }
        result |= (exponent << 23) | ((fraction & 1023u) << 13);
    }
    float converted;
    std::memcpy(&converted, &result, sizeof(converted));
    return converted;
}
}  // namespace

TF_EXPORT std::uint32_t tf_lookup_abi_version() noexcept {
    return 1;
}

// Counts represent elements, not bytes. codes points to a selected expert's
// first stage, and stage_stride is in uint8 elements, allowing the selected
// stage views to remain in a contiguous expert bank. No pointers are retained.
// The caller must keep all tensor buffers alive, ensure their actual capacities
// match the declared counts and avoid concurrent mutation during execution.
TF_EXPORT int tf_lookup_fp32(
    const float* x, std::size_t x_count,
    const std::uint8_t* codes, std::size_t code_count, std::size_t stage_stride,
    const void* scales, std::size_t scale_count,
    const void* dictionary, std::size_t dictionary_count,
    float* output, std::size_t output_count,
    std::size_t tokens, std::size_t out, std::size_t inp,
    std::size_t stages, std::size_t alphabet, std::size_t block_size,
    std::size_t scale_group_size, std::size_t workspace_limit) noexcept {
    try {
        if (out == 0 || inp == 0 || stages < 1 || stages > 2
            || alphabet == 0 || alphabet > 256 || block_size == 0
            || scale_group_size == 0 || scale_group_size % block_size != 0) {
            return kInvalidGeometry;
        }
        const auto blocks = ceildiv(inp, block_size);
        const auto groups = ceildiv(inp, scale_group_size);
        const auto blocks_per_group = scale_group_size / block_size;
        std::size_t x_size, output_size, codes_per_stage, code_span, scale_size;
        std::size_t centers_per_stage, center_size, lut_per_stage, lut_size;
        std::size_t scratch_elements, scratch_bytes;
        if (!checked_mul(tokens, inp, x_size) || !checked_mul(tokens, out, output_size)
            || !checked_mul(out, blocks, codes_per_stage)
            || !checked_mul(stages - 1, stage_stride, code_span)
            || !checked_add(code_span, codes_per_stage, code_span)
            || !checked_mul(out, groups, scale_size)
            || !checked_mul(block_size, alphabet, centers_per_stage)
            || !checked_mul(stages, centers_per_stage, center_size)
            || !checked_mul(blocks, alphabet, lut_per_stage)
            || !checked_mul(stages, lut_per_stage, lut_size)
            || !checked_add(center_size, lut_size, scratch_elements)
            || !checked_add(scratch_elements, scale_size, scratch_elements)
            || !checked_mul(scratch_elements, sizeof(float), scratch_bytes)
            || !addressable(x_size, sizeof(float)) || !addressable(output_size, sizeof(float))
            || !addressable(code_span, 1) || !addressable(scale_size, 2)
            || !addressable(center_size, 2) || !addressable(scratch_elements, sizeof(float))) {
            return kWorkspaceOrOverflow;
        }
        if (stage_stride < codes_per_stage || code_count < code_span
            || dictionary_count < center_size || scale_count < scale_size
            || x_count < x_size || output_count < output_size
            || codes == nullptr || dictionary == nullptr || scales == nullptr
            || (x_size != 0 && x == nullptr) || (output_size != 0 && output == nullptr)) {
            return kInvalidGeometry;
        }
        if (tokens == 0) {
            return 0;
        }
        if (scratch_bytes > workspace_limit) {
            return kWorkspaceOrOverflow;
        }

        // Transpose each FP16 [K,D] dictionary and decode scales once. The
        // token LUT is FP32 [stages,blocks,K] and reused for all output rows.
        // These are the only numerical scratch buffers; there is no dense W.
        std::vector<float> centers(center_size);
        std::vector<float> scale_values(scale_size);
        std::vector<float> lut(lut_size);
        double max_center = 0.0;
        double max_scale = 0.0;
        for (std::size_t stage = 0; stage < stages; ++stage) {
            for (std::size_t k = 0; k < alphabet; ++k) {
                for (std::size_t d = 0; d < block_size; ++d) {
                    const auto bits = read_half(dictionary, stage * centers_per_stage + k * block_size + d);
                    if (!finite_half(bits)) {
                        return kInvalidPayload;
                    }
                    const float value = half_to_float(bits);
                    max_center = std::max(max_center, std::abs(static_cast<double>(value)));
                    centers[stage * centers_per_stage + d * alphabet + k] = value;
                }
            }
            if (alphabet < 256) {
                const auto* stage_codes = codes + stage * stage_stride;
                for (std::size_t i = 0; i < codes_per_stage; ++i) {
                    if (stage_codes[i] >= alphabet) {
                        return kInvalidPayload;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < scale_size; ++i) {
            const auto bits = read_half(scales, i);
            if (!finite_half(bits) || bits == 0 || (bits & 0x8000u) != 0) {
                return kInvalidPayload;
            }
            const float value = half_to_float(bits);
            max_scale = std::max(max_scale, static_cast<double>(value));
            scale_values[i] = value;
        }

        // Native LUT scales after group summation. Bound its unscaled sums
        // and the reference's decoded weights and outputs in double with
        // FP32 rounding headroom. Declared numeric fallback handles unsafe
        // ranges rather than silently returning overflowed lookup output.
        const double limit = static_cast<double>(std::numeric_limits<float>::max()) / 2.0;
        const double decoded_bound = max_center * static_cast<double>(stages) * max_scale;
        if (decoded_bound > limit) {
            return kUnsafeNumericRange;
        }
        for (std::size_t token = 0; token < tokens; ++token) {
            const auto* input = x + token * inp;
            double max_input = 0.0;
            for (std::size_t col = 0; col < inp; ++col) {
                const double value = static_cast<double>(input[col]);
                if (!std::isfinite(value)) {
                    return kUnsafeNumericRange;
                }
                max_input = std::max(max_input, std::abs(value));
            }
            const double group_bound = max_input * max_center
                * static_cast<double>(std::min(inp, scale_group_size)) * static_cast<double>(stages);
            const double output_bound = max_input * decoded_bound * static_cast<double>(inp);
            if (group_bound > limit || output_bound > limit) {
                return kUnsafeNumericRange;
            }
            for (std::size_t stage = 0; stage < stages; ++stage) {
                const auto* center_stage = centers.data() + stage * centers_per_stage;
                for (std::size_t block = 0; block < blocks; ++block) {
                    const std::size_t start = block * block_size;
                    const std::size_t width = std::min(block_size, inp - start);
                    auto* table = lut.data() + stage * lut_per_stage + block * alphabet;
                    std::fill_n(table, alphabet, 0.0f);
                    // K is contiguous in both spans, making this loop suitable
                    // for compiler SIMD. The tail skips logical zero padding.
                    for (std::size_t d = 0; d < width; ++d) {
                        const float input_value = input[start + d];
                        const auto* dictionary_row = center_stage + d * alphabet;
                        for (std::size_t k = 0; k < alphabet; ++k) {
                            table[k] += input_value * dictionary_row[k];
                        }
                    }
                }
            }
            for (std::size_t row = 0; row < out; ++row) {
                const auto* row_scales = scale_values.data() + row * groups;
                float value = 0.0f;
                for (std::size_t group = 0; group < groups; ++group) {
                    const std::size_t begin = group * blocks_per_group;
                    const std::size_t end = begin + std::min(blocks_per_group, blocks - begin);
                    float group_sum = 0.0f;
                    // Group scale is shared across blocks and stages. Gather
                    // from the shared LUT, accumulate, then scale once.
                    for (std::size_t stage = 0; stage < stages; ++stage) {
                        const auto* row_codes = codes + stage * stage_stride + row * blocks;
                        const auto* stage_lut = lut.data() + stage * lut_per_stage;
                        for (std::size_t block = begin; block < end; ++block) {
                            group_sum += stage_lut[block * alphabet + row_codes[block]];
                        }
                    }
                    value += group_sum * row_scales[group];
                }
                output[token * out + row] = value;
            }
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return kAllocationFailure;
    } catch (const std::length_error&) {
        return kAllocationFailure;
    } catch (...) {
        return kUnexpectedFailure;
    }
}
