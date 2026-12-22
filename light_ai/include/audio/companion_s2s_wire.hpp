// SPDX-License-Identifier: MIT
// include/audio/companion_s2s_wire.hpp
// Wire protocol, SipHash-2-4 authentication, CRC32C verification, and 64-bit sliding replay
// window for external Companion S2S audio stream (Producer B, PR-W6-01).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kCompanionS2sMagic = 0x43533253u;  // "CS2S"
constexpr uint16_t kCompanionS2sVersion = 1u;
constexpr uint32_t kCompanionS2sSampleRateHz = 24000u;
constexpr uint16_t kCompanionS2sMaxSamples = 480u;  // 20 ms @ 24 kHz
constexpr std::size_t kCompanionS2sHeaderBytes = 40u;
constexpr std::size_t kCompanionS2sMaxPayloadBytes = kCompanionS2sMaxSamples * sizeof( int16_t );
constexpr std::size_t kCompanionS2sMaxPacketBytes = kCompanionS2sHeaderBytes + kCompanionS2sMaxPayloadBytes;
constexpr std::size_t kCompanionS2sKeyBytes = 16u;

constexpr uint16_t kCompanionFlagAuthPresent = 1u << 0u;
constexpr uint16_t kCompanionFlagEos = 1u << 1u;
constexpr uint16_t kCompanionFlagDiscontinuity = 1u << 2u;
constexpr uint16_t kCompanionFlagValidMask =
    kCompanionFlagAuthPresent | kCompanionFlagEos | kCompanionFlagDiscontinuity;

enum class CompanionS2sMsgType : uint16_t
{
    AudioPcm16 = 1u,
    StreamStart = 2u,
    StreamEnd = 3u,
    Heartbeat = 4u,
};

struct alignas( 8 ) CompanionS2sHeader
{
    uint32_t magic = kCompanionS2sMagic;
    uint16_t version = kCompanionS2sVersion;
    uint16_t msg_type = 0u;
    uint32_t stream_id = 0u;
    uint32_t seq_num = 0u;
    uint32_t sample_rate_hz = kCompanionS2sSampleRateHz;
    uint16_t sample_count = 0u;
    uint16_t flags = 0u;
    uint64_t auth_tag = 0uLL;
    uint32_t reserved = 0u;
    uint32_t crc32c = 0u;
};

static_assert( sizeof( CompanionS2sHeader ) == kCompanionS2sHeaderBytes,
               "CompanionS2sHeader must be exactly 40 bytes with zero padding" );
static_assert( std::is_trivially_copyable_v<CompanionS2sHeader>,
               "CompanionS2sHeader must be trivially copyable" );

struct CompanionS2sAuthKey
{
    std::array<uint8_t, kCompanionS2sKeyBytes> bytes {};
    bool configured = false;
};

// Decoded view over a wire datagram; pcm_bytes points to raw S16_LE bytes (no alignment assumption).
struct CompanionS2sPacketView
{
    CompanionS2sHeader header {};
    const uint8_t* pcm_bytes = nullptr;
    std::size_t sample_count = 0u;
};

// Pure C++17 SipHash-2-4 (Aumasson & Bernstein) returning a 64-bit keyed MAC.
uint64_t companion_s2s_siphash24( const std::array<uint8_t, kCompanionS2sKeyBytes>& key,
                                  const uint8_t* data,
                                  std::size_t len ) noexcept;

// Constant-time 64-bit tag equality with compiler-barrier fence.
bool companion_s2s_ct_equal_u64( uint64_t a, uint64_t b ) noexcept;

// Computes SipHash-2-4 over authenticated header fields [0..24), reserved [32..36), and PCM bytes.
uint64_t companion_s2s_compute_auth_tag( const CompanionS2sAuthKey& key,
                                         const CompanionS2sHeader& hdr,
                                         const uint8_t* pcm_bytes,
                                         std::size_t sample_count ) noexcept;

// Computes Castagnoli CRC32C over header bytes [0..36) chained with PCM payload bytes.
uint32_t companion_s2s_compute_crc32c( const CompanionS2sHeader& hdr,
                                       const uint8_t* pcm_bytes,
                                       std::size_t sample_count ) noexcept;

// Encodes header + optional S16_LE PCM payload into out_buf.
// Fail-closed with zero error-path mutation on out_len.
Status companion_s2s_encode_packet( const CompanionS2sHeader& hdr,
                                    const int16_t* pcm_s16,
                                    std::size_t sample_count,
                                    const CompanionS2sAuthKey& auth_key,
                                    uint8_t* out_buf,
                                    std::size_t out_cap,
                                    std::size_t& out_len ) noexcept;

// Decodes and validates a wire datagram (header invariants, CRC32C, optional/required SipHash-2-4).
// Fail-closed with zero error-path mutation on out; safe for arbitrary wire_buf alignment.
Status companion_s2s_decode_packet( const uint8_t* wire_buf,
                                    std::size_t wire_len,
                                    const CompanionS2sAuthKey& auth_key,
                                    bool require_auth,
                                    CompanionS2sPacketView& out ) noexcept;

// 64-bit sliding anti-replay window for uint32_t sequence numbers (RFC 6479 style).
// Must be updated ONLY after CRC32C and authentication checks have succeeded.
class CompanionS2sReplayWindow
{
public:
    CompanionS2sReplayWindow() noexcept = default;
    ~CompanionS2sReplayWindow() = default;

    void reset() noexcept;
    void reset_stream( uint32_t stream_id ) noexcept;
    bool check_and_accept( uint32_t stream_id, uint32_t seq_num ) noexcept;

    bool initialized() const noexcept { return initialized_; }
    uint32_t stream_id() const noexcept { return stream_id_; }
    uint32_t max_seq() const noexcept { return max_seq_; }

private:
    bool initialized_ = false;
    bool has_stream_ = false;
    uint32_t stream_id_ = 0u;
    uint32_t max_seq_ = 0u;
    uint64_t bitmap_ = 0uLL;
};

}  // namespace light_ai::audio
