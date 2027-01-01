// TensorForge native reference packed INT4 projection, portable C ABI v1.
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

bool addressable(std::size_t elements, std::size_t width) noexcept {
    std::size_t bytes = 0;
    return checked_mul(elements, width, bytes)
        && bytes <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
}

std::uint16_t read_half(const void* source, std::size_t index) noexcept {
    // The ABI accepts the runtime's binary16 representation without alignment
    // or strict-aliasing requirements.
    std::uint16_t bits;
    const auto* bytes = static_cast<const unsigned char*>(source);
    std::memcpy(&bits, bytes + index * sizeof(bits), sizeof(bits));
    return bits;
}

bool positive_finite_half(std::uint16_t bits) noexcept {
    return bits != 0 && (bits & 0x8000u) == 0 && (bits & 0x7c00u) != 0x7c00u;
}

float half_to_float(std::uint16_t bits) noexcept {
    std::uint32_t exponent = (bits >> 10) & 31u;
    std::uint32_t fraction = bits & 1023u;
    std::uint32_t result = 0;  // Positive finite scales only.
    if (exponent != 0) {
        result = ((exponent + 112u) << 23) | (fraction << 13);
    } else if (fraction != 0) {
        exponent = 113u;
        while ((fraction & 1024u) == 0) {
            fraction <<= 1;
            --exponent;
        }
        result = (exponent << 23) | ((fraction & 1023u) << 13);
    }
    float converted;
    std::memcpy(&converted, &result, sizeof(converted));
    return converted;
}

// PackedInt4 flattens all row-padded groups into a single nibble stream. An
// odd group width or row width can start at a byte's upper nibble. The common
// even-aligned path reads two values per byte without creating dense weights.
float group_dot(const float* x, const std::uint8_t* codes,
                std::size_t nibble_offset, std::size_t width) noexcept {
    float value = 0.0f;
    std::size_t col = 0;
    if ((nibble_offset & 1u) != 0 && width != 0) {
        const int q = static_cast<int>(codes[nibble_offset / 2] >> 4) - 8;
        value += x[0] * static_cast<float>(q);
        ++nibble_offset;
        ++col;
    }
    while (width - col >= 2) {
        const std::uint8_t byte = codes[nibble_offset / 2];
        const int lo = static_cast<int>(byte & 15u) - 8;
        const int hi = static_cast<int>(byte >> 4) - 8;
        value += x[col] * static_cast<float>(lo);
        value += x[col + 1] * static_cast<float>(hi);
        nibble_offset += 2;
        col += 2;
    }
    if (col < width) {
        const int q = static_cast<int>(codes[nibble_offset / 2] & 15u) - 8;
        value += x[col] * static_cast<float>(q);
    }
    return value;
}
}  // namespace

// Counts represent elements (codes are bytes, scales are uint16 binary16).
// Caller supplies non-overlapping buffers with at least the declared capacity,
// keeps them alive, and avoids concurrent mutation. No pointers are retained.
TF_EXPORT int tf_int4_fp32(
    const float* x, std::size_t x_count,
    const std::uint8_t* codes, std::size_t code_count,
    const void* scales, std::size_t scale_count,
    float* output, std::size_t output_count,
    std::size_t tokens, std::size_t out, std::size_t inp,
    std::size_t group_size, std::size_t workspace_limit) noexcept {
    try {
        if (out == 0 || inp == 0 || group_size == 0) {
            return kInvalidGeometry;
        }
        const std::size_t groups = 1 + (inp - 1) / group_size;
        std::size_t x_size, output_size, padded_width, padded_values, scale_size, scratch_bytes;
        if (!checked_mul(tokens, inp, x_size) || !checked_mul(tokens, out, output_size)
            || !checked_mul(groups, group_size, padded_width) || !checked_mul(out, padded_width, padded_values)
            || !checked_mul(out, groups, scale_size) || !checked_mul(scale_size, sizeof(float), scratch_bytes)
            || !addressable(x_size, sizeof(float)) || !addressable(output_size, sizeof(float))
            || !addressable(scale_size, 2) || !addressable(scale_size, sizeof(float))) {
            return kWorkspaceOrOverflow;
        }
        const std::size_t packed_size = padded_values / 2 + padded_values % 2;
        if (!addressable(packed_size, 1)) {
            return kWorkspaceOrOverflow;
        }
        if (x_count < x_size || output_count < output_size || code_count < packed_size || scale_count < scale_size
            || codes == nullptr || scales == nullptr || (x_size != 0 && x == nullptr)
            || (output_size != 0 && output == nullptr)) {
            return kInvalidGeometry;
        }
        if (tokens == 0) {
            return 0;
        }
        if (scratch_bytes > workspace_limit) {
            return kWorkspaceOrOverflow;
        }

        // One selected expert's scales are the only numerical workspace. The
        // integer dot is formed directly from packed codes, then scaled once.
        std::vector<float> decoded_scales(scale_size);
        double max_scale = 0.0;
        for (std::size_t i = 0; i < scale_size; ++i) {
            const auto bits = read_half(scales, i);
            if (!positive_finite_half(bits)) {
                return kInvalidPayload;
            }
            decoded_scales[i] = half_to_float(bits);
            max_scale = std::max(max_scale, static_cast<double>(decoded_scales[i]));
        }
        double max_input = 0.0;
        for (std::size_t i = 0; i < x_size; ++i) {
            if (!std::isfinite(x[i])) {
                return kUnsafeNumericRange;
            }
            max_input = std::max(max_input, std::abs(static_cast<double>(x[i])));
        }
        // The reference reconstructs q*scale before multiplication. In this
        // order the unscaled group sum can overflow even when that reference
        // does not. Conservatively bound both orders before writing any output.
        // Nibble 0 decodes to -8 even though the normal packer uses [-7, 7].
        const double safety_limit = static_cast<double>(std::numeric_limits<float>::max()) / 4;
        const double q_input = 8.0 * max_input;
        if (q_input * static_cast<double>(std::min(inp, group_size)) > safety_limit
            || q_input * static_cast<double>(inp) * max_scale > safety_limit) {
            return kUnsafeNumericRange;
        }

        for (std::size_t token = 0; token < tokens; ++token) {
            const auto* input = x + token * inp;
            for (std::size_t row = 0; row < out; ++row) {
                const auto* row_scales = decoded_scales.data() + row * groups;
                const std::size_t row_offset = row * padded_width;
                float value = 0.0f;
                for (std::size_t group = 0; group < groups; ++group) {
                    const std::size_t start = group * group_size;
                    const std::size_t width = std::min(group_size, inp - start);
                    const float sum = group_dot(input + start, codes, row_offset + start, width);
                    value += sum * row_scales[group];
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
