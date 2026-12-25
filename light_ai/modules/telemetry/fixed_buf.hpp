// SPDX-License-Identifier: MIT
// modules/telemetry/fixed_buf.hpp
// Fixed-capacity, heap-free byte buffers for the telemetry event loop. Every member is noexcept: a failed append sets a
// sticky overflow flag (cleared only by clear()/scrub_and_clear()) and leaves the bytes already written untouched.
#pragma once

#include <strings.h>

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <system_error>

namespace telemetry
{
    template <size_t N>
    struct FixedBuf
    {
        static_assert( N > 0u, "FixedBuf needs a non-zero capacity" );

        void clear() noexcept
        {
            len = 0u;
            overflow = false;
        }

        // Clears and wipes every byte: used for buffers that may have held a Bearer token.
        void scrub_and_clear() noexcept
        {
            ::explicit_bzero( data.data(), data.size() );
            len = 0u;
            overflow = false;
        }

        [[nodiscard]] size_t size() const noexcept { return len; }
        [[nodiscard]] bool empty() const noexcept { return len == 0u; }
        [[nodiscard]] size_t remaining() const noexcept { return N - len; }
        [[nodiscard]] std::string_view view() const noexcept { return std::string_view( data.data(), len ); }

        // Drops the first n bytes (partial send() advancement). Resets the overflow flag only when the buffer empties.
        void consume_prefix( const size_t n ) noexcept
        {
            if ( n >= len || n >= N )  // n >= N is implied by len <= N; spelled out so GCC -Warray-bounds sees it
            {
                clear();
                return;
            }
            std::memmove( data.data(), data.data() + n, len - n );
            len -= n;
        }

        bool append( const std::string_view sv ) noexcept
        {
            if ( overflow || sv.size() > remaining() )
            {
                overflow = true;
                return false;
            }
            if ( !sv.empty() )
            {
                std::memcpy( data.data() + len, sv.data(), sv.size() );
            }
            len += sv.size();
            return true;
        }

        bool append_char( const char c ) noexcept { return append( std::string_view( &c, 1u ) ); }

        bool append_uint( const uint64_t v ) noexcept
        {
            std::array<char, 24u> tmp {};
            const std::to_chars_result res = std::to_chars( tmp.data(), tmp.data() + tmp.size(), v );
            if ( res.ec != std::errc {} )
            {
                overflow = true;
                return false;
            }
            return append( std::string_view( tmp.data(), static_cast<size_t>( res.ptr - tmp.data() ) ) );
        }

        bool append_int( const int64_t v ) noexcept
        {
            std::array<char, 24u> tmp {};
            const std::to_chars_result res = std::to_chars( tmp.data(), tmp.data() + tmp.size(), v );
            if ( res.ec != std::errc {} )
            {
                overflow = true;
                return false;
            }
            return append( std::string_view( tmp.data(), static_cast<size_t>( res.ptr - tmp.data() ) ) );
        }

        // Locale-free "%.4f" for one float. A float has a 24-bit significand and 10000 needs 14 bits, so the FP64 product
        // is exact; std::llrint rounds it with the current (FE_TONEAREST) mode, i.e. round-half-to-even on the exact binary
        // value -- the same digits glibc printf produces. Non-finite and |v| >= 1e12 print as 0.0000; a value that rounds to
        // zero never prints a '-' sign.
        bool append_fixed4( const float v ) noexcept
        {
            constexpr uint64_t scale_u64 = 10000u;
            constexpr double scale_f64 = 10000.0;
            constexpr float abs_limit = 1.0e12f;
            if ( !std::isfinite( v ) || std::fabs( v ) >= abs_limit )
            {
                return append( "0.0000" );
            }
            const double scaled_d = std::fabs( static_cast<double>( v ) ) * scale_f64;
            const auto scaled = static_cast<uint64_t>( std::llrint( scaled_d ) );
            if ( v < 0.0f && scaled > 0u && !append_char( '-' ) )
            {
                return false;
            }
            if ( !append_uint( scaled / scale_u64 ) || !append_char( '.' ) )
            {
                return false;
            }
            uint64_t frac = scaled % scale_u64;
            std::array<char, 4u> digits {};
            for ( auto it = digits.rbegin(); it != digits.rend(); ++it )
            {
                *it = static_cast<char>( '0' + static_cast<char>( frac % 10u ) );
                frac /= 10u;
            }
            return append( std::string_view( digits.data(), digits.size() ) );
        }

        // Locale-free "%.4e" for one float (Entry 035: ion_drift_max, dw_mean_rel, dw_max_abs).
        // Non-finite and zero values emit 0.0000e+00 without a leading '-'.
        bool append_sci4( const float v ) noexcept
        {
            if ( !std::isfinite( v ) || v == 0.0f )
            {
                return append( "0.0000e+00" );
            }
            if ( v < 0.0f && !append_char( '-' ) )
            {
                return false;
            }
            const double x = std::fabs( static_cast<double>( v ) );
            int exp10 = static_cast<int>( std::floor( std::log10( x ) ) );
            double mant = x / std::pow( 10.0, static_cast<double>( exp10 ) );
            if ( mant >= 10.0 )
            {
                mant /= 10.0;
                ++exp10;
            }
            if ( mant < 1.0 )
            {
                mant *= 10.0;
                --exp10;
            }
            uint64_t scaled = static_cast<uint64_t>( std::llrint( mant * 10000.0 ) );
            if ( scaled >= 100000uLL )
            {
                scaled /= 10uLL;
                ++exp10;
            }
            if ( !append_char( static_cast<char>( '0' + static_cast<char>( scaled / 10000uLL ) ) ) ||
                 !append_char( '.' ) )
            {
                return false;
            }
            uint64_t frac = scaled % 10000uLL;
            std::array<char, 4u> digits {};
            for ( auto it = digits.rbegin(); it != digits.rend(); ++it )
            {
                *it = static_cast<char>( '0' + static_cast<char>( frac % 10uLL ) );
                frac /= 10uLL;
            }
            if ( !append( std::string_view( digits.data(), digits.size() ) ) || !append_char( 'e' ) ||
                 !append_char( ( exp10 < 0 ) ? '-' : '+' ) )
            {
                return false;
            }
            const uint32_t abs_exp = static_cast<uint32_t>( ( exp10 < 0 ) ? -exp10 : exp10 );
            if ( abs_exp < 10u && !append_char( '0' ) )
            {
                return false;
            }
            return append_uint( abs_exp );
        }

        // Fixed 16-lowercase-hex-digit JSON string for u64 hashes (Entry 035: avoids JS/JSON 2^53 loss).
        bool append_hex16_str( const uint64_t v ) noexcept
        {
            constexpr std::string_view hex_digits = "0123456789abcdef";
            std::array<char, 18u> buf {};
            buf[0] = '"';
            buf[17] = '"';
            for ( std::size_t i = 0u; i < 16u; ++i )
            {
                const unsigned shift = static_cast<unsigned>( ( 15u - i ) * 4u );
                buf[1u + i] = hex_digits[static_cast<std::size_t>( ( v >> shift ) & 0xFuLL )];
            }
            return append( std::string_view( buf.data(), buf.size() ) );
        }

        std::array<char, N> data {};
        size_t len = 0u;
        bool overflow = false;
    };

    // NUL-terminated fixed-capacity string (secrets: callers explicit_bzero data on teardown).
    template <size_t N>
    struct FixedString
    {
        // Returns false (and leaves an empty, zeroed string) when sv does not fit.
        bool assign( const std::string_view sv ) noexcept
        {
            if ( sv.size() > N )
            {
                ::explicit_bzero( data.data(), data.size() );
                len = 0u;
                return false;
            }
            if ( len > sv.size() )
            {
                ::explicit_bzero( data.data() + sv.size(), len - sv.size() );
            }
            if ( !sv.empty() )
            {
                std::memcpy( data.data(), sv.data(), sv.size() );
            }
            data[sv.size()] = '\0';
            len = sv.size();
            return true;
        }

        [[nodiscard]] const char* c_str() const noexcept { return data.data(); }
        [[nodiscard]] std::string_view view() const noexcept { return std::string_view( data.data(), len ); }
        [[nodiscard]] bool empty() const noexcept { return len == 0u; }
        [[nodiscard]] size_t size() const noexcept { return len; }

        std::array<char, N + 1u> data {};
        size_t len = 0u;
    };
}  // namespace telemetry
