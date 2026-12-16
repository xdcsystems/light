// SPDX-License-Identifier: MIT
// Unit tests for core/ipc_contracts.hpp and core/piper_framing.hpp (ABI sizes, ring, waterline, seqlock, curio CRC).

#include <array>
#include <cstdint>
#include <cstring>

#include "check.hpp"
#include "core/ipc_contracts.hpp"
#include "core/piper_framing.hpp"
#include "suites.hpp"

namespace
{
    void check_ring_fifo_and_wraparound( TestRun& t )
    {
        ipc::MpmcRing256<32> ring{};
        ipc::ring_init( ring );
        CHECK_EQ( t, ipc::ring_used_approx( ring ), 0u );

        uint16_t out_type = 0u;
        uint16_t out_len = 0u;
        uint8_t out_buf[ipc::kRingPayloadMaxBytes] = {};
        CHECK( t, !ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );

        // Fill all 32 slots
        for ( uint32_t i = 0u; i < 32u; ++i )
        {
            const ipc::KwsWakeTrigger trig{ 1000uLL + i, i, 60000u, 1u };
            CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), trig ) );
        }
        CHECK_EQ( t, ipc::ring_used_approx( ring ), 32u );

        // 33rd push must fail cleanly (bounded)
        const ipc::KwsWakeTrigger extra{ 9999uLL, 99u, 1u, 1u };
        CHECK( t, !ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), extra ) );

        // Drain and verify FIFO order + payload integrity
        for ( uint32_t i = 0u; i < 32u; ++i )
        {
            CHECK( t, ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );
            CHECK_EQ( t, out_type, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ) );
            CHECK_EQ( t, out_len, static_cast<uint16_t>( sizeof( ipc::KwsWakeTrigger ) ) );
            ipc::KwsWakeTrigger got{};
            std::memcpy( &got, out_buf, sizeof( got ) );
            CHECK_EQ( t, got.ts_mono_ns, 1000uLL + i );
            CHECK_EQ( t, got.wake_seq, i );
        }

        // Wraparound 5x capacity
        for ( uint32_t i = 0u; i < 160u; ++i )
        {
            const ipc::EventBargeIn ev{ 5000uLL + i, i, 1u, 0u, 0 };
            CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventBargeIn ), ev ) );
            CHECK( t, ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );
            ipc::EventBargeIn got{};
            std::memcpy( &got, out_buf, sizeof( got ) );
            CHECK_EQ( t, got.gen_id, i );
        }
        CHECK_EQ( t, ipc::ring_used_approx( ring ), 0u );
    }

    void check_prosody_waterline( TestRun& t )
    {
        ipc::MpmcRing256<64> ring{};
        ipc::ring_init( ring );

        const ipc::ProsodyFrame frame{ 1234uLL, 180.0f, -20.0f, 3.5f, 0.9f, 1u, {} };
        for ( uint32_t i = 0u; i < ipc::kVoiceToCoreProsodyWaterline; ++i )
        {
            CHECK( t,
                   ipc::ring_try_push_waterline( ring,
                                                 static_cast<uint16_t>( ipc::VoiceToCoreType::ProsodyFrame ),
                                                 frame,
                                                 ipc::kVoiceToCoreProsodyWaterline ) );
        }

        // At waterline (48/64), prosody is dropped while control events still fit in the 16 reserved slots
        CHECK( t,
               !ipc::ring_try_push_waterline( ring,
                                              static_cast<uint16_t>( ipc::VoiceToCoreType::ProsodyFrame ),
                                              frame,
                                              ipc::kVoiceToCoreProsodyWaterline ) );
        const ipc::EventBargeIn ctrl{ 999uLL, 7u, 1u, 1u, 0 };
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::EventBargeIn ), ctrl ) );
        CHECK_EQ( t, ipc::ring_used_approx( ring ), ipc::kVoiceToCoreProsodyWaterline + 1u );
    }

    void check_seqlock_and_curio_crc( TestRun& t )
    {
        ipc::SeqlockBox<ipc::TelemetrySnapshotShm> box{};
        CHECK_EQ( t, box.words[0], 0u );

        ipc::TelemetrySnapshotShm src{};
        src.abi_magic = ipc::kTelemetryMagic;
        src.abi_version = ipc::kTelemetryAbiVersion;
        src.ts_mono_ns = 424242uLL;
        src.active_neurons = 256u;
        src.biocore_time_scale = 1.0f;

        ipc::seqlock_write( box, src );
        CHECK_EQ( t, box.words[0], 2u );

        ipc::TelemetrySnapshotShm dst{};
        const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>& ro_ref = box;
        CHECK( t, ipc::seqlock_read( ro_ref, dst ) );
        CHECK_EQ( t, dst.seq, 2u );
        CHECK_EQ( t, dst.abi_magic, ipc::kTelemetryMagic );
        CHECK_EQ( t, dst.ts_mono_ns, 424242uLL );
        CHECK_EQ( t, dst.active_neurons, 256u );

        // Odd sequence (writer active or prior SIGKILL mid-write) must cause seqlock_read to return false cleanly
        box.words[0] = 3u;
        CHECK( t, !ipc::seqlock_read( ro_ref, dst, 3u ) );

        // Next seqlock_write must self-heal odd words[0] (3 -> odd 5 -> even 6) so readers recover cleanly
        src.ts_mono_ns = 999999uLL;
        ipc::seqlock_write( box, src );
        CHECK_EQ( t, box.words[0], 6u );
        CHECK( t, ipc::seqlock_read( ro_ref, dst ) );
        CHECK_EQ( t, dst.seq, 6u );
        CHECK_EQ( t, dst.ts_mono_ns, 999999uLL );

        // CurioHeader CRC32C covers header[0..24) || payload[0..payload_len)
        const ipc::CurioCmdAbortAll payload{ 777uLL, 4u, 0u };
        ipc::CurioHeader hdr{};
        hdr.magic = ipc::kCurioMagic;
        hdr.version = 1u;
        hdr.msg_type = static_cast<uint16_t>( ipc::CurioMsgType::CmdAbortAll );
        hdr.req_id = 12345uLL;
        hdr.payload_len = static_cast<uint32_t>( sizeof( payload ) );
        hdr.flags = 1u;
        hdr.crc32c = 0xDEADBEEFu;  // excluded from CRC range
        hdr.reserved = 0xCAFEBABEu;
        const uint32_t crc1 = ipc::curio_header_crc32c( hdr, &payload, sizeof( payload ) );

        hdr.crc32c = 0u;
        hdr.reserved = 0u;
        const uint32_t crc2 = ipc::curio_header_crc32c( hdr, &payload, sizeof( payload ) );
        CHECK_EQ( t, crc1, crc2 );

        // Piper framing constants sanity
        const piper_ipc::PiperReqFrameHeader req{ 1u, piper_ipc::kPiperReqFlagEndOfUtterance, 12u };
        const piper_ipc::PiperRespFrameHeader resp{ 1u, 0u, piper_ipc::kPiperRespFlagEosSentence };
        CHECK_EQ( t, req.gen_id, resp.gen_id );
        CHECK_EQ( t, piper_ipc::kPiperSampleRateHz, 22050u );
    }
}  // namespace

void test_ipc_contracts( TestRun& t )
{
    check_ring_fifo_and_wraparound( t );
    check_prosody_waterline( t );
    check_seqlock_and_curio_crc( t );
}
