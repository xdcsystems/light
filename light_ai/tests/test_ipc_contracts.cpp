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
        src.ext_flags = ipc::kTelemExtVision;
        src.vision_dropped_frames = 7u;
        src.vision_stale_frames = 2u;
        src.vision_to_brain_p99_ms = 8.5f;
        src.foa_clamp_events = 4u;
        src.vision_capture_mono_ns = 111111uLL;
        src.vision_brain_inject_mono_ns = 222222uLL;

        ipc::seqlock_write( box, src );
        CHECK_EQ( t, box.words[0], 2u );

        ipc::TelemetrySnapshotShm dst{};
        const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>& ro_ref = box;
        CHECK( t, ipc::seqlock_read( ro_ref, dst ) );
        CHECK_EQ( t, dst.seq, 2u );
        CHECK_EQ( t, dst.abi_magic, ipc::kTelemetryMagic );
        CHECK_EQ( t, dst.ts_mono_ns, 424242uLL );
        CHECK_EQ( t, dst.active_neurons, 256u );
        CHECK_EQ( t, dst.vision_dropped_frames, 7u );
        CHECK_EQ( t, dst.vision_stale_frames, 2u );
        CHECK_EQ( t, dst.foa_clamp_events, 4u );
        CHECK_EQ( t, dst.vision_capture_mono_ns, 111111uLL );
        CHECK_EQ( t, dst.vision_brain_inject_mono_ns, 222222uLL );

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

    void check_ring_oversized_payload_recovers( TestRun& t )
    {
        ipc::MpmcRing256<4> ring{};
        ipc::ring_init( ring );

        const ipc::KwsWakeTrigger first{ 100uLL, 10u, 50000u, 1u };
        const ipc::KwsWakeTrigger second{ 200uLL, 20u, 60000u, 1u };
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), first ) );
        CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), second ) );

        // Corrupt slot 0 payload_len beyond kRingPayloadMaxBytes; pop must fail closed without mutating outputs or wedging
        ring.slots[0].payload_len = static_cast<uint16_t>( ipc::kRingPayloadMaxBytes + 1u );

        uint16_t out_type = 0xBEEFu;
        uint16_t out_len = 0xCAFEu;
        uint8_t out_buf[ipc::kRingPayloadMaxBytes] = {};
        std::memset( out_buf, 0x5A, sizeof( out_buf ) );

        CHECK( t, !ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );
        CHECK_EQ( t, out_type, static_cast<uint16_t>( 0xBEEFu ) );
        CHECK_EQ( t, out_len, static_cast<uint16_t>( 0xCAFEu ) );
        CHECK_EQ( t, out_buf[0], static_cast<uint8_t>( 0x5Au ) );
        CHECK_EQ( t, out_buf[ipc::kRingPayloadMaxBytes - 1u], static_cast<uint8_t>( 0x5Au ) );

        // Ring must still drain the valid second entry cleanly
        CHECK( t, ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );
        CHECK_EQ( t, out_type, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ) );
        CHECK_EQ( t, out_len, static_cast<uint16_t>( sizeof( ipc::KwsWakeTrigger ) ) );
        ipc::KwsWakeTrigger got{};
        std::memcpy( &got, out_buf, sizeof( got ) );
        CHECK_EQ( t, got.wake_seq, 20u );

        // Full capacity wraparound proves corrupted slot 0's seq was properly advanced (+ CapacityPow2)
        for ( uint32_t i = 0u; i < 4u; ++i )
        {
            const ipc::KwsWakeTrigger trig{ 300uLL + i, 30u + i, 61000u, 1u };
            CHECK( t, ipc::ring_try_push( ring, static_cast<uint16_t>( ipc::VoiceToCoreType::KwsWakeTrigger ), trig ) );
        }
        for ( uint32_t i = 0u; i < 4u; ++i )
        {
            CHECK( t, ipc::ring_try_pop( ring, out_type, out_len, out_buf ) );
            std::memcpy( &got, out_buf, sizeof( got ) );
            CHECK_EQ( t, got.wake_seq, 30u + i );
        }
        CHECK_EQ( t, ipc::ring_used_approx( ring ), 0u );
    }

    void check_abi_v3_and_remap_mailbox( TestRun& t )
    {
        CHECK_EQ( t, ipc::kIpcAbiVersion, 3u );
        CHECK_EQ( t, sizeof( ipc::SharedControlBlock ), static_cast<size_t>( 192u ) );
        CHECK_EQ( t, sizeof( ipc::CoreIpcShm ), static_cast<size_t>( 40960u ) );
        CHECK_EQ( t, sizeof( ipc::MemoryRemapEntry ), static_cast<size_t>( 8u ) );
        CHECK_EQ( t, sizeof( ipc::MemoryRemapMailbox ), static_cast<size_t>( 8256u ) );
        CHECK_EQ( t, sizeof( ipc::RemapAckPayload ), static_cast<size_t>( 24u ) );
        CHECK_EQ( t, sizeof( ipc::MemoryRemapReadyPayload ), static_cast<size_t>( 24u ) );

        ipc::SeqlockBox<ipc::MemoryRemapMailbox> box {};
        ipc::MemoryRemapMailbox src {};
        src.seq = 5uLL;
        src.core_epoch = 2uLL;
        src.bion_generation_id = 42uLL;
        src.entry_count = 2u;
        src.flags = 0u;
        src.entries[0] = ipc::MemoryRemapEntry { 10u, 20u };
        src.entries[1] = ipc::MemoryRemapEntry { 20u, 10u };
        src.payload_crc32c = ipc::memory_remap_crc32c( src );
        ipc::seqlock_write( box, src );

        ipc::MemoryRemapMailbox dst {};
        const ipc::SeqlockBox<ipc::MemoryRemapMailbox>& ro_box = box;
        CHECK( t, ipc::seqlock_read( ro_box, dst ) );
        CHECK_EQ( t, dst.seq, 5uLL );
        CHECK_EQ( t, dst.core_epoch, 2uLL );
        CHECK_EQ( t, dst.bion_generation_id, 42uLL );
        CHECK_EQ( t, dst.entry_count, 2u );
        CHECK_EQ( t, dst.entries[0].old_attr_id, 10u );
        CHECK_EQ( t, dst.entries[0].new_attr_id, 20u );
        CHECK_EQ( t, dst.entries[1].old_attr_id, 20u );
        CHECK_EQ( t, dst.entries[1].new_attr_id, 10u );
        CHECK_EQ( t, ipc::memory_remap_crc32c( dst ), dst.payload_crc32c );

        dst.entries[1].new_attr_id = 99u;
        CHECK( t, ipc::memory_remap_crc32c( dst ) != dst.payload_crc32c );
    }
}  // namespace

void test_ipc_contracts( TestRun& t )
{
    check_ring_fifo_and_wraparound( t );
    check_prosody_waterline( t );
    check_seqlock_and_curio_crc( t );
    check_ring_oversized_payload_recovers( t );
    check_abi_v3_and_remap_mailbox( t );
}
