// SPDX-License-Identifier: MIT
// src/audio/companion_s2s_wire.cpp
// Wire protocol, SipHash-2-4 authentication, CRC32C verification, and 64-bit sliding replay
// window for external Companion S2S audio stream (Producer B, PR-W6-01).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "audio/companion_s2s_wire.hpp"
#include "core/crc32c.hpp"

#if defined( __BYTE_ORDER__ ) && defined( __ORDER_LITTLE_ENDIAN__ )
static_assert( __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "CompanionS2s wire codec requires little-endian host" );
#endif

namespace light_ai::audio
{

namespace
{

constexpr std::size_t kHeaderCrcOffset = 36u;
constexpr std::size_t kHeaderAuthPrefixBytes = 24u;
constexpr std::size_t kHeaderReservedOffset = 32u;
constexpr std::size_t kHeaderReservedBytes = 4u;
constexpr uint32_t kReplayWindowBits = 64u;
constexpr uint32_t kSeqHalfRange = 0x80000000u;

uint64_t rotl64( const uint64_t val, const unsigned int shift ) noexcept
{
    return ( val << shift ) | ( val >> ( 64u - shift ) );
}

uint64_t load_le64( const uint8_t* const p ) noexcept
{
    if ( p == nullptr )
    {
        return 0uLL;
    }
    uint64_t val = 0uLL;
    std::memcpy( &val, p, sizeof( val ) );
    return val;
}

void sip_round( uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3 ) noexcept
{
    v0 += v1;
    v1 = rotl64( v1, 13u );
    v1 ^= v0;
    v0 = rotl64( v0, 32u );
    v2 += v3;
    v3 = rotl64( v3, 16u );
    v3 ^= v2;
    v0 += v3;
    v3 = rotl64( v3, 21u );
    v3 ^= v0;
    v2 += v1;
    v1 = rotl64( v1, 17u );
    v1 ^= v2;
    v2 = rotl64( v2, 32u );
}

uint64_t load_tail_le64( const uint8_t* const tail, const std::size_t rem, const std::size_t total_len ) noexcept
{
    uint64_t b = static_cast<uint64_t>( total_len & 0xFFu ) << 56u;
    switch ( rem )
    {
        case 7u:
            b |= static_cast<uint64_t>( tail[6] ) << 48u;
            [[fallthrough]];
        case 6u:
            b |= static_cast<uint64_t>( tail[5] ) << 40u;
            [[fallthrough]];
        case 5u:
            b |= static_cast<uint64_t>( tail[4] ) << 32u;
            [[fallthrough]];
        case 4u:
            b |= static_cast<uint64_t>( tail[3] ) << 24u;
            [[fallthrough]];
        case 3u:
            b |= static_cast<uint64_t>( tail[2] ) << 16u;
            [[fallthrough]];
        case 2u:
            b |= static_cast<uint64_t>( tail[1] ) << 8u;
            [[fallthrough]];
        case 1u:
            b |= static_cast<uint64_t>( tail[0] );
            break;
        default:
            break;
    }
    return b;
}

bool is_valid_msg_type( const uint16_t raw ) noexcept
{
    switch ( raw )
    {
        case static_cast<uint16_t>( CompanionS2sMsgType::AudioPcm16 ):
        case static_cast<uint16_t>( CompanionS2sMsgType::StreamStart ):
        case static_cast<uint16_t>( CompanionS2sMsgType::StreamEnd ):
        case static_cast<uint16_t>( CompanionS2sMsgType::Heartbeat ):
            return true;
        default:
            return false;
    }
}

Status validate_header_fields( const CompanionS2sHeader& hdr ) noexcept
{
    if ( hdr.magic != kCompanionS2sMagic )
    {
        return make_status( Errc::Invalid, "companion_s2s: invalid magic" );
    }
    if ( hdr.version != kCompanionS2sVersion )
    {
        return make_status( Errc::Unsupported, "companion_s2s: unsupported version" );
    }
    if ( !is_valid_msg_type( hdr.msg_type ) )
    {
        return make_status( Errc::Invalid, "companion_s2s: invalid message type" );
    }
    if ( hdr.sample_rate_hz != kCompanionS2sSampleRateHz )
    {
        return make_status( Errc::Invalid, "companion_s2s: unsupported sample rate" );
    }
    if ( ( hdr.flags & static_cast<uint16_t>( ~kCompanionFlagValidMask ) ) != 0u )
    {
        return make_status( Errc::Invalid, "companion_s2s: unknown header flags" );
    }
    if ( hdr.reserved != 0u )
    {
        return make_status( Errc::Invalid, "companion_s2s: non-zero reserved field" );
    }
    const bool is_audio = ( hdr.msg_type == static_cast<uint16_t>( CompanionS2sMsgType::AudioPcm16 ) );
    if ( is_audio && ( hdr.sample_count == 0u || hdr.sample_count > kCompanionS2sMaxSamples ) )
    {
        return make_status( Errc::Invalid, "companion_s2s: invalid audio sample count" );
    }
    if ( !is_audio && hdr.sample_count != 0u )
    {
        return make_status( Errc::Invalid, "companion_s2s: control packet must have zero samples" );
    }
    return {};
}

}  // namespace

uint64_t companion_s2s_siphash24( const std::array<uint8_t, kCompanionS2sKeyBytes>& key,
                                  const uint8_t* const data,
                                  const std::size_t len ) noexcept
{
    if ( data == nullptr && len > 0u )
    {
        return 0uLL;
    }

    const uint64_t k0 = load_le64( key.data() );
    const uint64_t k1 = load_le64( key.data() + 8u );
    uint64_t v0 = 0x736f6d6570736575uLL ^ k0;
    uint64_t v1 = 0x646f72616e646f6duLL ^ k1;
    uint64_t v2 = 0x6c7967656e657261uLL ^ k0;
    uint64_t v3 = 0x7465646279746573uLL ^ k1;

    const std::size_t blocks = len / 8u;
    for ( std::size_t i = 0u; i < blocks; ++i )
    {
        const uint64_t m = load_le64( data + ( i * 8u ) );
        v3 ^= m;
        sip_round( v0, v1, v2, v3 );
        sip_round( v0, v1, v2, v3 );
        v0 ^= m;
    }

    const std::size_t rem = len & 7u;
    const uint64_t last = ( data != nullptr ) ? load_tail_le64( data + ( blocks * 8u ), rem, len ) : 0uLL;
    v3 ^= last;
    sip_round( v0, v1, v2, v3 );
    sip_round( v0, v1, v2, v3 );
    v0 ^= last;

    v2 ^= 0xFFuLL;
    sip_round( v0, v1, v2, v3 );
    sip_round( v0, v1, v2, v3 );
    sip_round( v0, v1, v2, v3 );
    sip_round( v0, v1, v2, v3 );
    return v0 ^ v1 ^ v2 ^ v3;
}

bool companion_s2s_ct_equal_u64( const uint64_t a, const uint64_t b ) noexcept
{
    const uint64_t diff = a ^ b;
    std::atomic_signal_fence( std::memory_order_seq_cst );
    return diff == 0uLL;
}

uint64_t companion_s2s_compute_auth_tag( const CompanionS2sAuthKey& key,
                                         const CompanionS2sHeader& hdr,
                                         const uint8_t* const pcm_bytes,
                                         const std::size_t sample_count ) noexcept
{
    if ( !key.configured || sample_count > kCompanionS2sMaxSamples )
    {
        return 0uLL;
    }
    std::array<uint8_t, kHeaderAuthPrefixBytes + kHeaderReservedBytes + kCompanionS2sMaxPayloadBytes> msg {};
    std::array<uint8_t, kCompanionS2sHeaderBytes> raw_hdr {};
    std::memcpy( raw_hdr.data(), &hdr, kCompanionS2sHeaderBytes );
    std::memcpy( msg.data(), raw_hdr.data(), kHeaderAuthPrefixBytes );
    std::memcpy( msg.data() + kHeaderAuthPrefixBytes, raw_hdr.data() + kHeaderReservedOffset, kHeaderReservedBytes );

    std::size_t msg_len = kHeaderAuthPrefixBytes + kHeaderReservedBytes;
    if ( sample_count > 0u && pcm_bytes != nullptr )
    {
        const std::size_t payload_bytes = sample_count * sizeof( int16_t );
        std::memcpy( msg.data() + msg_len, pcm_bytes, payload_bytes );
        msg_len += payload_bytes;
    }
    return companion_s2s_siphash24( key.bytes, msg.data(), msg_len );
}

uint32_t companion_s2s_compute_crc32c( const CompanionS2sHeader& hdr,
                                       const uint8_t* const pcm_bytes,
                                       const std::size_t sample_count ) noexcept
{
    std::array<uint8_t, kCompanionS2sHeaderBytes> raw_hdr {};
    std::memcpy( raw_hdr.data(), &hdr, kCompanionS2sHeaderBytes );
    uint32_t crc = core::crc32c( raw_hdr.data(), kHeaderCrcOffset );
    if ( sample_count > 0u && pcm_bytes != nullptr )
    {
        crc = core::crc32c_update( crc, pcm_bytes, sample_count * sizeof( int16_t ) );
    }
    return crc;
}

Status companion_s2s_encode_packet( const CompanionS2sHeader& hdr,
                                    const int16_t* const pcm_s16,
                                    const std::size_t sample_count,
                                    const CompanionS2sAuthKey& auth_key,
                                    uint8_t* const out_buf,
                                    const std::size_t out_cap,
                                    std::size_t& out_len ) noexcept
{
    if ( out_buf == nullptr )
    {
        return make_status( Errc::Invalid, "companion_s2s: null output buffer" );
    }
    if ( sample_count > kCompanionS2sMaxSamples )
    {
        return make_status( Errc::Invalid, "companion_s2s: sample_count exceeds max" );
    }
    if ( sample_count > 0u && pcm_s16 == nullptr )
    {
        return make_status( Errc::Invalid, "companion_s2s: null pcm payload" );
    }
    if ( !auth_key.configured && ( ( hdr.flags & kCompanionFlagAuthPresent ) != 0u ) )
    {
        return make_status( Errc::Invalid, "companion_s2s: auth flag set without key" );
    }

    CompanionS2sHeader wire_hdr = hdr;
    wire_hdr.sample_count = static_cast<uint16_t>( sample_count );
    wire_hdr.auth_tag = 0uLL;
    wire_hdr.crc32c = 0u;
    if ( auth_key.configured )
    {
        wire_hdr.flags = static_cast<uint16_t>( wire_hdr.flags | kCompanionFlagAuthPresent );
    }

    const Status valid = validate_header_fields( wire_hdr );
    if ( !valid.ok() )
    {
        return valid;
    }

    const std::size_t payload_bytes = sample_count * sizeof( int16_t );
    const std::size_t total_bytes = kCompanionS2sHeaderBytes + payload_bytes;
    if ( out_cap < total_bytes )
    {
        return make_status( Errc::Invalid, "companion_s2s: output buffer too small" );
    }

    const uint8_t* const pcm_raw = ( payload_bytes > 0u ) ? reinterpret_cast<const uint8_t*>( pcm_s16 ) : nullptr;
    if ( auth_key.configured )
    {
        wire_hdr.auth_tag = companion_s2s_compute_auth_tag( auth_key, wire_hdr, pcm_raw, sample_count );
    }
    wire_hdr.crc32c = companion_s2s_compute_crc32c( wire_hdr, pcm_raw, sample_count );

    std::memcpy( out_buf, &wire_hdr, kCompanionS2sHeaderBytes );
    if ( payload_bytes > 0u )
    {
        std::memcpy( out_buf + kCompanionS2sHeaderBytes, pcm_raw, payload_bytes );
    }
    out_len = total_bytes;
    return {};
}

Status companion_s2s_decode_packet( const uint8_t* const wire_buf,
                                    const std::size_t wire_len,
                                    const CompanionS2sAuthKey& auth_key,
                                    const bool require_auth,
                                    CompanionS2sPacketView& out ) noexcept
{
    if ( wire_buf == nullptr )
    {
        return make_status( Errc::Invalid, "companion_s2s: null wire buffer" );
    }
    if ( wire_len < kCompanionS2sHeaderBytes || wire_len > kCompanionS2sMaxPacketBytes )
    {
        return make_status( Errc::Invalid, "companion_s2s: invalid packet length" );
    }

    CompanionS2sHeader hdr {};
    std::memcpy( &hdr, wire_buf, kCompanionS2sHeaderBytes );
    const Status valid = validate_header_fields( hdr );
    if ( !valid.ok() )
    {
        return valid;
    }

    const std::size_t payload_bytes = static_cast<std::size_t>( hdr.sample_count ) * sizeof( int16_t );
    if ( wire_len != kCompanionS2sHeaderBytes + payload_bytes )
    {
        return make_status( Errc::Invalid, "companion_s2s: payload length mismatch" );
    }

    const uint8_t* const pcm_raw = ( hdr.sample_count > 0u ) ? ( wire_buf + kCompanionS2sHeaderBytes ) : nullptr;
    const uint32_t expected_crc = companion_s2s_compute_crc32c( hdr, pcm_raw, hdr.sample_count );
    if ( expected_crc != hdr.crc32c )
    {
        return make_status( Errc::Invalid, "companion_s2s: crc32c mismatch" );
    }

    const bool has_auth_flag = ( ( hdr.flags & kCompanionFlagAuthPresent ) != 0u );
    if ( require_auth && !has_auth_flag )
    {
        return make_status( Errc::Invalid, "companion_s2s: auth required but missing" );
    }
    if ( require_auth || has_auth_flag )
    {
        if ( !auth_key.configured )
        {
            return make_status( Errc::Invalid, "companion_s2s: auth key not configured" );
        }
        const uint64_t expected_tag = companion_s2s_compute_auth_tag( auth_key, hdr, pcm_raw, hdr.sample_count );
        if ( !companion_s2s_ct_equal_u64( expected_tag, hdr.auth_tag ) )
        {
            return make_status( Errc::Invalid, "companion_s2s: auth tag mismatch" );
        }
    }

    out.header = hdr;
    out.pcm_bytes = pcm_raw;
    out.sample_count = hdr.sample_count;
    return {};
}

void CompanionS2sReplayWindow::reset() noexcept
{
    initialized_ = false;
    has_stream_ = false;
    stream_id_ = 0u;
    max_seq_ = 0u;
    bitmap_ = 0uLL;
}

void CompanionS2sReplayWindow::reset_stream( const uint32_t stream_id ) noexcept
{
    initialized_ = false;
    has_stream_ = true;
    stream_id_ = stream_id;
    max_seq_ = 0u;
    bitmap_ = 0uLL;
}

bool CompanionS2sReplayWindow::check_and_accept( const uint32_t stream_id, const uint32_t seq_num ) noexcept
{
    if ( has_stream_ && stream_id != stream_id_ )
    {
        return false;
    }
    if ( !initialized_ )
    {
        initialized_ = true;
        has_stream_ = true;
        stream_id_ = stream_id;
        max_seq_ = seq_num;
        bitmap_ = 1uLL;
        return true;
    }

    const uint32_t forward_diff = seq_num - max_seq_;
    if ( forward_diff == 0u )
    {
        return false;
    }
    if ( forward_diff < kSeqHalfRange )
    {
        if ( forward_diff >= kReplayWindowBits )
        {
            bitmap_ = 1uLL;
        }
        if ( forward_diff < kReplayWindowBits )
        {
            bitmap_ = ( bitmap_ << forward_diff ) | 1uLL;
        }
        max_seq_ = seq_num;
        return true;
    }

    const uint32_t behind_diff = max_seq_ - seq_num;
    if ( behind_diff >= kReplayWindowBits )
    {
        return false;
    }
    const uint64_t bit = 1uLL << behind_diff;
    if ( ( bitmap_ & bit ) != 0uLL )
    {
        return false;
    }
    bitmap_ |= bit;
    return true;
}

}  // namespace light_ai::audio
