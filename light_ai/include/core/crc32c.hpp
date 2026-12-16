// SPDX-License-Identifier: MIT
// include/core/crc32c.hpp
// Castagnoli CRC32C (polynomial 0x82F63B78, RFC 3720).
// Hardware-accelerated on ARMv8.2-A (+crc) with a bit-exact portable C++17 software implementation.
#pragma once

#include <cstddef>
#include <cstdint>

namespace core
{
    inline constexpr uint32_t kCrc32cPolyReversed = 0x82F63B78u;
    inline constexpr uint32_t kCrc32cInit = 0xFFFFFFFFu;

    // Incremental CRC32C: pass prev_crc = 0u for the first chunk; returns finalized CRC32C.
    uint32_t crc32c_update( uint32_t prev_crc, const void* data, size_t len ) noexcept;
    uint32_t crc32c( const void* data, size_t len ) noexcept;

    // Explicit portable software path (exposed for bit-exact HW-vs-SW verification in unit tests).
    uint32_t crc32c_update_sw( uint32_t prev_crc, const void* data, size_t len ) noexcept;
    uint32_t crc32c_sw( const void* data, size_t len ) noexcept;

    // True when compiled with ARMv8 hardware CRC32C instructions enabled.
    bool crc32c_has_hw() noexcept;
}  // namespace core
