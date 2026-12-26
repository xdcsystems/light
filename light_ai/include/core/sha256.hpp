// SPDX-License-Identifier: MIT
// include/core/sha256.hpp
// Pure C++17 FIPS 180-4 SHA-256 streaming hasher (reused from tools/vocos_npu_smoke_lib.hpp).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace core
{
    namespace sha256_detail
    {
        inline constexpr char kHexDigits[] = "0123456789abcdef";
        inline constexpr std::size_t kBlockBytes = 64u;
        inline constexpr std::array<uint32_t, 64u> kRoundConstants {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
        };

        inline uint32_t rotr32( const uint32_t x, const uint32_t n ) noexcept
        {
            return ( x >> n ) | ( x << ( 32u - n ) );
        }

        inline std::array<uint32_t, 64u> build_schedule( const uint8_t* const blk ) noexcept
        {
            std::array<uint32_t, 64u> w {};
            for ( std::size_t i = 0u; i < 16u; ++i )
            {
                const std::size_t j = i * 4u;
                w[i] = ( static_cast<uint32_t>( blk[j] ) << 24u ) | ( static_cast<uint32_t>( blk[j + 1u] ) << 16u ) |
                       ( static_cast<uint32_t>( blk[j + 2u] ) << 8u ) | static_cast<uint32_t>( blk[j + 3u] );
            }
            for ( std::size_t i = 16u; i < 64u; ++i )
            {
                const uint32_t s0 = rotr32( w[i - 15u], 7u ) ^ rotr32( w[i - 15u], 18u ) ^ ( w[i - 15u] >> 3u );
                const uint32_t s1 = rotr32( w[i - 2u], 17u ) ^ rotr32( w[i - 2u], 19u ) ^ ( w[i - 2u] >> 10u );
                w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
            }
            return w;
        }
    }  // namespace sha256_detail

    class Sha256Hasher
    {
    public:
        void update( const uint8_t* const data, const std::size_t len ) noexcept
        {
            if ( ( data == nullptr ) || ( len == 0u ) )
            {
                return;
            }
            std::size_t off = 0u;
            while ( off < len )
            {
                const std::size_t take = std::min( sha256_detail::kBlockBytes - buf_len_, len - off );
                for ( std::size_t i = 0u; i < take; ++i )
                {
                    buf_[buf_len_ + i] = data[off + i];
                }
                buf_len_ += take;
                off += take;
                total_bytes_ += static_cast<uint64_t>( take );
                if ( buf_len_ == sha256_detail::kBlockBytes )
                {
                    compress_block( buf_.data() );
                    buf_len_ = 0u;
                }
            }
        }

        std::string finish_hex()
        {
            const uint64_t bit_len = total_bytes_ * 8uLL;
            buf_[buf_len_] = 0x80u;
            ++buf_len_;
            if ( buf_len_ > 56u )
            {
                while ( buf_len_ < sha256_detail::kBlockBytes )
                {
                    buf_[buf_len_] = 0u;
                    ++buf_len_;
                }
                compress_block( buf_.data() );
                buf_len_ = 0u;
            }
            while ( buf_len_ < 56u )
            {
                buf_[buf_len_] = 0u;
                ++buf_len_;
            }
            for ( std::size_t i = 0u; i < 8u; ++i )
            {
                buf_[56u + i] = static_cast<uint8_t>( ( bit_len >> ( 56u - ( i * 8u ) ) ) & 0xFFu );
            }
            compress_block( buf_.data() );
            buf_len_ = 0u;

            std::string out;
            out.reserve( 64u );
            for ( const uint32_t h : state_ )
            {
                for ( int shift = 28; shift >= 0; shift -= 4 )
                {
                    out.push_back( sha256_detail::kHexDigits[( h >> static_cast<unsigned>( shift ) ) & 0xFu] );
                }
            }
            return out;
        }

    private:
        void compress_block( const uint8_t* const blk ) noexcept
        {
            const std::array<uint32_t, 64u> w = sha256_detail::build_schedule( blk );

            uint32_t a = state_[0];
            uint32_t b = state_[1];
            uint32_t c = state_[2];
            uint32_t d = state_[3];
            uint32_t e = state_[4];
            uint32_t f = state_[5];
            uint32_t g = state_[6];
            uint32_t h = state_[7];

            for ( std::size_t i = 0u; i < 64u; ++i )
            {
                const uint32_t s1 =
                    sha256_detail::rotr32( e, 6u ) ^ sha256_detail::rotr32( e, 11u ) ^ sha256_detail::rotr32( e, 25u );
                const uint32_t ch = ( e & f ) ^ ( ( ~e ) & g );
                const uint32_t t1 = h + s1 + ch + sha256_detail::kRoundConstants[i] + w[i];
                const uint32_t s0 =
                    sha256_detail::rotr32( a, 2u ) ^ sha256_detail::rotr32( a, 13u ) ^ sha256_detail::rotr32( a, 22u );
                const uint32_t maj = ( a & b ) ^ ( a & c ) ^ ( b & c );
                const uint32_t t2 = s0 + maj;

                h = g;
                g = f;
                f = e;
                e = d + t1;
                d = c;
                c = b;
                b = a;
                a = t1 + t2;
            }

            state_[0] += a;
            state_[1] += b;
            state_[2] += c;
            state_[3] += d;
            state_[4] += e;
            state_[5] += f;
            state_[6] += g;
            state_[7] += h;
        }

        std::array<uint32_t, 8u> state_ {
            0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
            0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
        };
        std::array<uint8_t, sha256_detail::kBlockBytes> buf_ {};
        std::size_t buf_len_ = 0u;
        uint64_t total_bytes_ = 0uLL;
    };

    inline std::string sha256_bytes_hex( const uint8_t* const data, const std::size_t len )
    {
        Sha256Hasher hasher;
        hasher.update( data, len );
        return hasher.finish_hex();
    }
}  // namespace core
