// SPDX-License-Identifier: MIT
// tests/test_companion_s2s.cpp
// Unit and TSan concurrency tests for PR-W6-01: Companion S2S wire protocol, SipHash-2-4,
// replay window, zero-heap jitter buffer, VoiceProducerArbiter (A > B priority, barge-in,
// thermal/sleep suppression, self-voice masking), and non-blocking UDP receiver.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "audio/alsa_playback.hpp"
#include "audio/companion_s2s_arbiter.hpp"
#include "audio/companion_s2s_jitter.hpp"
#include "audio/companion_s2s_wire.hpp"
#include "audio/mel_frontend.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "check.hpp"
#include "core/log.hpp"
#include "core/audio_ring.hpp"
#include "core/ipc_contracts.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/unique_fd.hpp"
#include "suites.hpp"

namespace
{

struct MockPcmDevice
{
    int open_calls = 0;
    int close_calls = 0;
    int set_params_calls = 0;
    int prepare_calls = 0;
    int drop_calls = 0;
    int drain_calls = 0;
    int inject_open_fail_count = 0;
    int64_t mock_now_ns = 1000000000LL;
    std::atomic<uint64_t> writei_calls { 0uLL };
    std::atomic<uint64_t> total_frames_written { 0uLL };
    MockPcmDevice* self = nullptr;
};

int mock_pcm_open( const void* const ctx, void** const pcm_out, const char* const name, const int stream, const int mode )
{
    (void)name;
    (void)stream;
    (void)mode;
    if ( ctx == nullptr || pcm_out == nullptr )
    {
        return -22;
    }
    MockPcmDevice* const dev = static_cast<const MockPcmDevice*>( ctx )->self;
    if ( dev == nullptr )
    {
        return -22;
    }
    ++dev->open_calls;
    if ( dev->inject_open_fail_count > 0 )
    {
        --dev->inject_open_fail_count;
        return -16;
    }
    *pcm_out = dev;
    return 0;
}

int mock_pcm_close( const void* const ctx, void* const pcm )
{
    (void)ctx;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev != nullptr )
    {
        ++dev->close_calls;
    }
    return 0;
}

int mock_pcm_set_params( const void* const ctx,
                         void* const pcm,
                         const int format,
                         const int access,
                         const unsigned int channels,
                         const unsigned int rate,
                         const int soft_resample,
                         const unsigned int latency_us )
{
    (void)ctx;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev != nullptr )
    {
        ++dev->set_params_calls;
    }
    (void)format;
    (void)access;
    (void)channels;
    (void)rate;
    (void)soft_resample;
    (void)latency_us;
    return 0;
}

int mock_pcm_prepare( const void* const ctx, void* const pcm )
{
    (void)ctx;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev != nullptr )
    {
        ++dev->prepare_calls;
    }
    return 0;
}

long mock_pcm_writei( const void* const ctx, void* const pcm, const void* const buffer, const unsigned long size )
{
    (void)ctx;
    (void)buffer;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev == nullptr )
    {
        return -22;
    }
    dev->writei_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    dev->total_frames_written.fetch_add( static_cast<uint64_t>( size ), std::memory_order_relaxed );
    return static_cast<long>( size );
}

int mock_pcm_drop( const void* const ctx, void* const pcm )
{
    (void)ctx;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev != nullptr )
    {
        ++dev->drop_calls;
    }
    return 0;
}

int mock_pcm_drain( const void* const ctx, void* const pcm )
{
    (void)ctx;
    auto* const dev = static_cast<MockPcmDevice*>( pcm );
    if ( dev != nullptr )
    {
        ++dev->drain_calls;
    }
    return 0;
}

light_ai::audio::PlaybackPcmOps make_mock_ops( MockPcmDevice& dev ) noexcept
{
    dev.self = &dev;
    light_ai::audio::PlaybackPcmOps ops {};
    ops.ctx = &dev;
    ops.open = &mock_pcm_open;
    ops.close = &mock_pcm_close;
    ops.set_params = &mock_pcm_set_params;
    ops.prepare = &mock_pcm_prepare;
    ops.writei = &mock_pcm_writei;
    ops.drop = &mock_pcm_drop;
    ops.drain = &mock_pcm_drain;
    ops.now_ns = []( const void* const ctx ) noexcept -> int64_t {
        if ( ctx == nullptr )
        {
            return 0LL;
        }
        return static_cast<const MockPcmDevice*>( ctx )->mock_now_ns;
    };
    return ops;
}

light_ai::audio::CompanionS2sAuthKey make_test_key() noexcept
{
    light_ai::audio::CompanionS2sAuthKey key {};
    for ( std::size_t i = 0u; i < key.bytes.size(); ++i )
    {
        key.bytes[i] = static_cast<uint8_t>( i );
    }
    key.configured = true;
    return key;
}

void test_siphash_and_wire( TestRun& t )
{
    using namespace light_ai::audio;
    const CompanionS2sAuthKey key = make_test_key();

    // Official Aumasson-Bernstein SipHash-2-4 test vector for 15-byte message 0x00..0x0e.
    std::array<uint8_t, 15u> msg {};
    for ( std::size_t i = 0u; i < msg.size(); ++i )
    {
        msg[i] = static_cast<uint8_t>( i );
    }
    const uint64_t digest = companion_s2s_siphash24( key.bytes, msg.data(), msg.size() );
    CHECK( t, digest == 0xa129ca6149be45e5uLL );
    CHECK( t, companion_s2s_ct_equal_u64( digest, 0xa129ca6149be45e5uLL ) );
    CHECK( t, !companion_s2s_ct_equal_u64( digest, digest ^ 1uLL ) );
    CHECK( t, companion_s2s_siphash24( key.bytes, nullptr, 16u ) == 0uLL );

    std::array<int16_t, 160u> pcm {};
    for ( std::size_t i = 0u; i < pcm.size(); ++i )
    {
        pcm[i] = static_cast<int16_t>( ( static_cast<int>( i ) - 80 ) * 100 );
    }

    CompanionS2sHeader hdr {};
    hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::AudioPcm16 );
    hdr.stream_id = 42u;
    hdr.seq_num = 7u;

    std::array<uint8_t, kCompanionS2sMaxPacketBytes + 4u> unaligned_buf {};
    std::size_t wire_len = 999u;
    // Zero error-path mutation on encode_packet when capacity is too small.
    CHECK( t, !companion_s2s_encode_packet( hdr, pcm.data(), pcm.size(), key, unaligned_buf.data(), 10u, wire_len ).ok() );
    CHECK( t, wire_len == 999u );

    // Encode into odd-aligned offset (+1) to verify zero alignment/strict-aliasing UB.
    const Status enc_st = companion_s2s_encode_packet(
        hdr, pcm.data(), pcm.size(), key, unaligned_buf.data() + 1u, kCompanionS2sMaxPacketBytes, wire_len );
    CHECK( t, enc_st.ok() );
    CHECK( t, wire_len == kCompanionS2sHeaderBytes + pcm.size() * sizeof( int16_t ) );

    CompanionS2sPacketView decoded {};
    const Status dec_st = companion_s2s_decode_packet( unaligned_buf.data() + 1u, wire_len, key, true, decoded );
    CHECK( t, dec_st.ok() );
    CHECK( t, decoded.header.stream_id == 42u );
    CHECK( t, decoded.header.seq_num == 7u );
    CHECK( t, decoded.sample_count == pcm.size() );
    CHECK( t, decoded.pcm_bytes != nullptr );
    if ( decoded.pcm_bytes != nullptr )
    {
        CHECK( t, std::memcmp( decoded.pcm_bytes, pcm.data(), pcm.size() * sizeof( int16_t ) ) == 0 );
    }

    // Tampering payload fails CRC32C and must NOT mutate caller output.
    std::array<uint8_t, kCompanionS2sMaxPacketBytes> bad_wire {};
    std::memcpy( bad_wire.data(), unaligned_buf.data() + 1u, wire_len );
    bad_wire[kCompanionS2sHeaderBytes + 4u] ^= 0x01u;
    CompanionS2sPacketView untouched = decoded;
    CHECK( t, !companion_s2s_decode_packet( bad_wire.data(), wire_len, key, true, untouched ).ok() );
    CHECK( t, untouched.header.seq_num == 7u );

    // Wrong key & unconfigured key fail auth check.
    CompanionS2sAuthKey wrong_key = key;
    wrong_key.bytes[0] ^= 0xFFu;
    CHECK( t, !companion_s2s_decode_packet( unaligned_buf.data() + 1u, wire_len, wrong_key, true, untouched ).ok() );
    const CompanionS2sAuthKey empty_key {};
    CHECK( t, !companion_s2s_decode_packet( unaligned_buf.data() + 1u, wire_len, empty_key, false, untouched ).ok() );

    // Auth flag without configured key fails encode_packet.
    CompanionS2sHeader bad_auth_hdr = hdr;
    bad_auth_hdr.flags = kCompanionFlagAuthPresent;
    CHECK( t,
           !companion_s2s_encode_packet( bad_auth_hdr, pcm.data(), pcm.size(), empty_key, bad_wire.data(), bad_wire.size(), wire_len )
                .ok() );
}

void test_wire_malformed_headers( TestRun& t )
{
    using namespace light_ai::audio;
    const CompanionS2sAuthKey empty_key {};
    std::array<uint8_t, kCompanionS2sMaxPacketBytes> wire {};
    std::size_t wire_len = 0u;
    CompanionS2sPacketView view {};

    CHECK( t, !companion_s2s_decode_packet( nullptr, kCompanionS2sHeaderBytes, empty_key, false, view ).ok() );
    CHECK( t, !companion_s2s_decode_packet( wire.data(), kCompanionS2sHeaderBytes - 1u, empty_key, false, view ).ok() );
    CHECK( t, !companion_s2s_decode_packet( wire.data(), kCompanionS2sMaxPacketBytes + 1u, empty_key, false, view ).ok() );

    // Valid unauthenticated Heartbeat, then verify require_auth rejects it.
    CompanionS2sHeader hb {};
    hb.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::Heartbeat );
    CHECK( t, companion_s2s_encode_packet( hb, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    CHECK( t, companion_s2s_decode_packet( wire.data(), wire_len, empty_key, false, view ).ok() );
    CHECK( t, !companion_s2s_decode_packet( wire.data(), wire_len, make_test_key(), true, view ).ok() );

    // Malformed header invariants fail closed on encode.
    CompanionS2sHeader bad = hb;
    bad.magic = 0x12345678u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    bad = hb;
    bad.version = 2u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    bad = hb;
    bad.msg_type = 99u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    bad = hb;
    bad.sample_rate_hz = 16000u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    bad = hb;
    bad.flags = 1u << 8u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    bad = hb;
    bad.reserved = 1u;
    CHECK( t, !companion_s2s_encode_packet( bad, nullptr, 0u, empty_key, wire.data(), wire.size(), wire_len ).ok() );
    std::array<int16_t, 4u> tiny {};
    CHECK( t, !companion_s2s_encode_packet( hb, tiny.data(), tiny.size(), empty_key, wire.data(), wire.size(), wire_len ).ok() );
}

void test_replay_window( TestRun& t )
{
    using namespace light_ai::audio;
    CompanionS2sReplayWindow win {};
    CHECK( t, win.check_and_accept( 10u, 100u ) );
    CHECK( t, !win.check_and_accept( 10u, 100u ) );  // duplicate
    CHECK( t, win.check_and_accept( 10u, 105u ) );
    CHECK( t, win.check_and_accept( 10u, 102u ) );   // in-window out-of-order
    CHECK( t, !win.check_and_accept( 10u, 102u ) );  // duplicate out-of-order
    CHECK( t, win.check_and_accept( 10u, 42u ) );    // exact 63 behind max_seq (105 - 42 == 63)
    CHECK( t, !win.check_and_accept( 10u, 41u ) );   // 64 behind max_seq -> rejected
    CHECK( t, win.check_and_accept( 10u, 200u ) );   // forward jump >= 64
    CHECK( t, !win.check_and_accept( 10u, 136u ) );  // 64 behind 200 -> rejected
    CHECK( t, !win.check_and_accept( 11u, 201u ) );  // wrong stream_id

    // uint32_t sequence wrap-around (0xFFFFFFFE -> 0xFFFFFFFF -> 0 -> 1).
    win.reset_stream( 11u );
    CHECK( t, win.check_and_accept( 11u, 0xFFFFFFFEu ) );
    CHECK( t, win.check_and_accept( 11u, 1u ) );
    CHECK( t, win.check_and_accept( 11u, 0u ) );
    CHECK( t, !win.check_and_accept( 11u, 0u ) );
}

void test_jitter_buffer( TestRun& t )
{
    using namespace light_ai::audio;
    CompanionS2sJitterBuffer jitter {};
    CHECK( t, !jitter.configure( 0u, 200000000LL ).ok() );
    CHECK( t, !jitter.configure( 9u, 200000000LL ).ok() );
    CHECK( t, !jitter.configure( 2u, 0LL ).ok() );
    CHECK( t, jitter.configure( 2u, 200000000LL ).ok() );

    std::array<int16_t, 240u> f0 {};
    std::array<int16_t, 240u> f1 {};
    std::array<int16_t, 240u> f2 {};
    f0.fill( 1000 );
    f1.fill( 2000 );
    f2.fill( 3000 );

    CHECK( t, !jitter.push_pcm16( 5u, 0u, nullptr, 240u, 0u, 1000000LL ).ok() );
    CHECK( t, !jitter.push_pcm16( 5u, 0u, f0.data(), 0u, 0u, 1000000LL ).ok() );

    // Out-of-order arrival: seq 1 then seq 0, plus duplicate seq 1 & mismatched stream.
    CHECK( t, jitter.push_pcm16( 5u, 1u, f1.data(), f1.size(), 0u, 1000000LL ).ok() );
    CHECK( t, jitter.push_pcm16( 5u, 1u, f1.data(), f1.size(), 0u, 1500000LL ).ok() );
    CHECK( t, jitter.stats().duplicate_dropped == 1uLL );
    CHECK( t, !jitter.push_pcm16( 99u, 0u, f0.data(), f0.size(), 0u, 1600000LL ).ok() );

    std::array<float, 480u> out {};
    std::size_t out_n = 0u;
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 2000000LL ) == CompanionPopResult::Buffering );

    CHECK( t, jitter.push_pcm16( 5u, 0u, f0.data(), f0.size(), 0u, 3000000LL ).ok() );
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 4000000LL ) == CompanionPopResult::AudioFrame );
    CHECK( t, out_n == 240u );
    CHECK( t, std::fabs( out[0] - ( 1000.0f / 32768.0f ) ) < 1e-5f );

    // Late packet arrival after playing seq 0 must be dropped.
    CHECK( t, jitter.push_pcm16( 5u, 0u, f0.data(), f0.size(), 0u, 4500000LL ).ok() );
    CHECK( t, jitter.stats().late_dropped == 1uLL );

    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 5000000LL ) == CompanionPopResult::AudioFrame );
    CHECK( t, std::fabs( out[0] - ( 2000.0f / 32768.0f ) ) < 1e-5f );

    // Underrun produces linear fade-out to 0.
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 6000000LL ) == CompanionPopResult::UnderrunFade );
    CHECK( t, out_n == kCompanionS2sMaxSamples );
    CHECK( t, std::fabs( out[out_n - 1u] ) < 1e-6f );

    // Idle timeout > 200 ms resets stream cleanly.
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 250000000LL ) == CompanionPopResult::IdleTimeout );
    CHECK( t, !jitter.active() );

    // Overrun (> 16 slots) evicts oldest and tracks overrun_dropped.
    for ( uint32_t seq = 0u; seq < 18u; ++seq )
    {
        CHECK( t, jitter.push_pcm16( 8u, seq, f2.data(), f2.size(), 0u, 300000000LL + static_cast<int64_t>( seq ) ).ok() );
    }
    CHECK( t, jitter.queued_frames() == kCompanionJitterSlots );
    CHECK( t, jitter.stats().overrun_dropped == 2uLL );
    jitter.reset();

    // EOS draining.
    CHECK( t, jitter.push_pcm16( 6u, 10u, f2.data(), f2.size(), kCompanionFlagEos, 400000000LL ).ok() );
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 401000000LL ) == CompanionPopResult::AudioFrame );
    CHECK( t, jitter.pop_24k_float( out.data(), out.size(), out_n, 402000000LL ) == CompanionPopResult::EndOfStream );
}

void test_arbiter_priority_and_suppression( TestRun& t )
{
    using namespace light_ai::audio;
    MockPcmDevice dev {};
    AudioRing aec_ring {};
    light_ai::platform::PiMutex aec_mu {};
    AlsaPlaybackSink sink {};
    const AlsaPlaybackConfig cfg {};
    CHECK( t, sink.open( cfg, make_mock_ops( dev ), &aec_ring, &aec_mu ).ok() );

    VoiceProducerArbiter arbiter {};
    CHECK( t, !arbiter.attach_sink( nullptr ).ok() );
    CHECK( t, arbiter.attach_sink( &sink ).ok() );

    std::array<float, 480u> tone_b {};
    std::array<float, 256u> tone_a {};
    tone_b.fill( 0.25f );
    tone_a.fill( -0.4f );

    // Producer B plays when Idle and populates AEC efference copy ring.
    CHECK( t, arbiter.write_producer_b( tone_b.data(), tone_b.size(), 100000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::PlayingB );
    CHECK( t, aec_ring.pushed_count() > 0uLL );
    CHECK( t, arbiter.is_self_voice_active( 100000000LL ) );

    AudioFrame cap_frame {};
    arbiter.tag_capture_frame( cap_frame, 100000000LL );
    CHECK( t, ( cap_frame.flags & kAudioFlagSelfVoice ) != 0u );

    // Producer A immediately preempts Producer B.
    const uint64_t epoch_before = arbiter.b_epoch();
    CHECK( t, arbiter.write_producer_a( tone_a.data(), tone_a.size(), 110000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::PlayingA );
    CHECK( t, arbiter.b_epoch() == epoch_before + 1uLL );
    CHECK( t, arbiter.stats().b_preempted_by_a == 1uLL );

    // Producer B is rejected while Producer A owns the sink.
    const Status busy_b = arbiter.write_producer_b( tone_b.data(), tone_b.size(), 115000000LL );
    CHECK( t, busy_b.code() == Errc::Busy );
    CHECK( t, arbiter.stats().b_rejected_busy == 1uLL );

    // Barge-in during PlayingA blocks Producer A until cleared.
    CHECK( t, arbiter.trigger_barge_in( 116000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::BargeInCooldown );
    CHECK( t, arbiter.write_producer_a( tone_a.data(), tone_a.size(), 117000000LL ).code() == Errc::Busy );
    arbiter.clear_barge_in();
    CHECK( t, arbiter.state() == ArbiterState::Idle );

    CHECK( t, arbiter.write_producer_a( tone_a.data(), tone_a.size(), 118000000LL ).ok() );
    CHECK( t, arbiter.finish_producer_a( 120000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::Idle );
    CHECK( t, arbiter.is_self_voice_active( 190000000LL ) );
    CHECK( t, !arbiter.is_self_voice_active( 210000000LL ) );

    // Thermal level 3, pause_voice, SleepConsolidation, and DegradedFreeze suppress B.
    CHECK( t, arbiter.write_producer_b( tone_b.data(), tone_b.size(), 230000000LL ).ok() );
    VoiceSuppressionPolicy thermal_hot {};
    thermal_hot.thermal_level = 3u;
    CHECK( t, arbiter.update_suppression( thermal_hot, 235000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::Suppressed );
    CHECK( t, arbiter.write_producer_b( tone_b.data(), tone_b.size(), 240000000LL ).code() == Errc::Busy );

    VoiceSuppressionPolicy pause_pol {};
    pause_pol.pause_voice = 1u;
    CHECK( t, is_companion_suppressed( pause_pol ) );

    VoiceSuppressionPolicy freeze_pol {};
    freeze_pol.bio_phase = ipc::BioPhase::DegradedFreeze;
    CHECK( t, is_companion_suppressed( freeze_pol ) );

    VoiceSuppressionPolicy sleep_policy {};
    sleep_policy.bio_phase = ipc::BioPhase::SleepConsolidation;
    CHECK( t, arbiter.update_suppression( sleep_policy, 245000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::Suppressed );

    const VoiceSuppressionPolicy normal_policy {};
    CHECK( t, arbiter.update_suppression( normal_policy, 250000000LL ).ok() );
    CHECK( t, arbiter.state() == ArbiterState::Idle );

    arbiter.detach_sink();
    CHECK( t, arbiter.write_producer_a( tone_a.data(), tone_a.size(), 260000000LL ).code() == Errc::Absent );
    CHECK( t, arbiter.write_producer_b( tone_b.data(), tone_b.size(), 260000000LL ).code() == Errc::Absent );
    sink.close();
}

void test_udp_receiver_loopback_and_security( TestRun& t )
{
    using namespace light_ai::audio;
    CompanionS2sReceiver rx {};

    // Non-loopback bind without auth key MUST fail closed.
    CompanionS2sReceiverConfig bad_cfg {};
    bad_cfg.bind_ip = "0.0.0.0";
    bad_cfg.port = 0u;
    bad_cfg.auth_key.configured = false;
    CHECK( t, !rx.open( bad_cfg ).ok() );

    // Loopback bind with ephemeral port, auth key, and rate limit of 5 pkt/s succeeds.
    CompanionS2sReceiverConfig ok_cfg {};
    ok_cfg.bind_ip = "127.0.0.1";
    ok_cfg.port = 0u;
    ok_cfg.auth_key = make_test_key();
    ok_cfg.require_auth = true;
    ok_cfg.max_packets_per_sec = 5u;
    CHECK( t, rx.open( ok_cfg ).ok() );
    const uint16_t orig_port = rx.bound_port();
    CHECK( t, orig_port > 0u );

    // Zero error-path mutation: failed open() on already-open receiver keeps existing socket intact.
    CHECK( t, !rx.open( bad_cfg ).ok() );
    CHECK( t, rx.is_open() );
    CHECK( t, rx.bound_port() == orig_port );

    const light_ai::platform::UniqueFd tx( ::socket( AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0 ) );
    CHECK( t, tx.valid() );

    struct sockaddr_in dst {};
    dst.sin_family = AF_INET;
    dst.sin_port = htons( orig_port );
    CHECK( t, ::inet_pton( AF_INET, "127.0.0.1", &dst.sin_addr ) == 1 );

    std::array<int16_t, 240u> pcm {};
    pcm.fill( 4096 );
    std::array<uint8_t, kCompanionS2sMaxPacketBytes> wire {};
    std::size_t wire_len = 0u;

    CompanionS2sHeader start_hdr {};
    start_hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::StreamStart );
    start_hdr.stream_id = 77u;
    start_hdr.seq_num = 1u;
    CHECK( t, companion_s2s_encode_packet( start_hdr, nullptr, 0u, ok_cfg.auth_key, wire.data(), wire.size(), wire_len ).ok() );
    CHECK( t, ::sendto( tx.get(), wire.data(), wire_len, 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) ) > 0 );
    // Replayed StreamStart must be rejected and must NOT reset replay window.
    CHECK( t, ::sendto( tx.get(), wire.data(), wire_len, 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) ) > 0 );

    CompanionS2sHeader audio_hdr {};
    audio_hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::AudioPcm16 );
    audio_hdr.stream_id = 77u;
    audio_hdr.seq_num = 2u;
    CHECK( t, companion_s2s_encode_packet( audio_hdr, pcm.data(), pcm.size(), ok_cfg.auth_key, wire.data(), wire.size(), wire_len ).ok() );
    CHECK( t, ::sendto( tx.get(), wire.data(), wire_len, 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) ) > 0 );

    // Oversized truncated datagram (> 1000 B) and malformed short datagram.
    const std::array<uint8_t, kCompanionS2sMaxPacketBytes + 64u> big_dgram {};
    const ssize_t big_rc = ::sendto(
        tx.get(), big_dgram.data(), big_dgram.size(), 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) );
    CHECK( t, big_rc > 0 );
    const std::array<uint8_t, 8u> junk {};
    CHECK( t, ::sendto( tx.get(), junk.data(), junk.size(), 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) ) > 0 );
    // 6th packet in same second triggers rate limiter.
    CHECK( t, ::sendto( tx.get(), junk.data(), junk.size(), 0, reinterpret_cast<const struct sockaddr*>( &dst ), sizeof( dst ) ) > 0 );

    CompanionS2sJitterBuffer jitter {};
    CHECK( t, jitter.configure( 1u, 200000000LL ).ok() );
    CHECK( t, rx.poll_receive( jitter, 10000000LL, 16u ).ok() );
    CHECK( t, rx.stats().rx_control == 1uLL );
    CHECK( t, rx.stats().rx_valid_audio == 1uLL );
    CHECK( t, rx.stats().rx_replay_dropped == 1uLL );
    CHECK( t, rx.stats().rx_truncated == 1uLL );
    CHECK( t, rx.stats().rx_invalid == 1uLL );
    CHECK( t, rx.stats().rx_rate_limited == 1uLL );
    CHECK( t, jitter.queued_frames() == 1u );
    rx.close();
}

void run_arbiter_ctrl_stress( light_ai::audio::VoiceProducerArbiter& arbiter )
{
    using namespace light_ai::audio;
    int64_t ts = 15000000LL;
    for ( int i = 0; i < 30; ++i )
    {
        if ( ( i % 3 ) == 0 )
        {
            (void)arbiter.trigger_barge_in( ts );
            arbiter.clear_barge_in();
        }
        VoiceSuppressionPolicy pol {};
        pol.thermal_level = ( ( i % 4 ) == 0 ) ? 3u : 0u;
        (void)arbiter.update_suppression( pol, ts + 500000LL );
        AudioFrame frame {};
        arbiter.tag_capture_frame( frame, ts + 600000LL );
        ts += 10000000LL;
    }
    const VoiceSuppressionPolicy clear_pol {};
    (void)arbiter.update_suppression( clear_pol, ts );
}

bool send_s2s_pkt( int tx_fd,
                   const sockaddr_in& dst,
                   const light_ai::audio::CompanionS2sHeader& hdr,
                   const int16_t* pcm,
                   std::size_t samples )
{
    const light_ai::audio::CompanionS2sAuthKey no_key {};
    std::array<uint8_t, light_ai::audio::kCompanionS2sMaxPacketBytes> pkt {};
    std::size_t pkt_len = 0u;
    if ( !light_ai::audio::companion_s2s_encode_packet(
             hdr, pcm, samples, no_key, pkt.data(), pkt.size(), pkt_len )
              .ok() )
        return false;
    return ::sendto( tx_fd, pkt.data(), pkt_len, 0,
                     reinterpret_cast<const sockaddr*>( &dst ), sizeof( dst ) ) > 0;
}

void test_kws_wake_debounce_and_fail_closed( TestRun& t )
{
    using namespace light_ai::audio;
    float parsed = 0.25f;
    CHECK( t, !parse_voice_float_threshold( "", parsed ) );
    CHECK( t, !parse_voice_float_threshold( "0.0", parsed ) );
    CHECK( t, !parse_voice_float_threshold( "-0.5", parsed ) );
    CHECK( t, !parse_voice_float_threshold( "1.5", parsed ) );
    CHECK( t, !parse_voice_float_threshold( "nan", parsed ) );
    CHECK( t, !parse_voice_float_threshold( "0.7abc", parsed ) );
    CHECK( t, !parse_voice_float_threshold( " 0.5", parsed ) );
    CHECK( t, parsed == 0.25f );
    CHECK( t, parse_voice_float_threshold( "0.65", parsed ) );
    CHECK( t, parsed > 0.64f && parsed < 0.66f );

    std::array<uint8_t, sizeof( float )> buf {};
    const KwsWakeConfig cfg { 0.5f, 1500000000uLL };
    KwsWakeState st {};
    constexpr auto fp32_dt = rknn_tensor::TensorDType::Fp32;
    CHECK( t, !evaluate_kws_wake( nullptr, sizeof( float ), fp32_dt, cfg, 1000uLL, st ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), 2u, fp32_dt, cfg, 1000uLL, st ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, KwsWakeConfig { 0.0f, 1uLL }, 1000uLL, st ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, KwsWakeConfig { 1.1f, 1uLL }, 1000uLL, st ) );

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::memcpy( buf.data(), &nan_v, sizeof( float ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 1000uLL, st ) );
    const float over_v = 1.01f;
    std::memcpy( buf.data(), &over_v, sizeof( float ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 1000uLL, st ) );
    const float neg_v = -0.1f;
    std::memcpy( buf.data(), &neg_v, sizeof( float ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 1000uLL, st ) );
    const float hit_v = 0.85f;
    std::memcpy( buf.data(), &hit_v, sizeof( float ) );
    // Zero timestamp fails closed and does not arm state.
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 0uLL, st ) );
    CHECK( t, !st.has_wake );
    CHECK( t, evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 2000000000uLL, st ) );
    CHECK( t, st.has_wake && st.last_wake_ns == 2000000000uLL );
    // Non-monotonic regression and in-cooldown both fail closed without mutating last_wake_ns.
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 1999999999uLL, st ) );
    CHECK( t, !evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 3000000000uLL, st ) );
    CHECK( t, st.last_wake_ns == 2000000000uLL );
    CHECK( t, evaluate_kws_wake( buf.data(), buf.size(), fp32_dt, cfg, 3500000000uLL, st ) );
    CHECK( t, st.last_wake_ns == 3500000000uLL );
}

void test_voice_s2s_lifecycle_and_pacing( TestRun& t )
{
    using namespace light_ai::audio;
    std::ostringstream oss_out;
    std::ostringstream oss_err;
    const Log log( oss_out, oss_err );

    VoiceDaemonConfig cfg {};
    VoiceS2sContext ctx {};
    MockPcmDevice dev {};
    const PlaybackPcmOps ops = make_mock_ops( dev );
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &ops ).ok() );
    CHECK( t, !ctx.active && dev.open_calls == 0 );

    cfg.enable_companion_s2s = true;
    cfg.enable_aec = false;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    cfg.s2s_jitter_depth = 1u;
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &ops ).ok() );
    CHECK( t, ctx.active && ctx.rx.fd() >= 0 );

    const light_ai::platform::UniqueFd tx_fd( ::socket( AF_INET, SOCK_DGRAM, 0 ) );
    CHECK( t, tx_fd.valid() );
    if ( !tx_fd.valid() )
    {
        shutdown_voice_s2s_context( ctx );
        return;
    }
    sockaddr_in dst {};
    dst.sin_family = AF_INET;
    dst.sin_port = htons( ctx.rx.bound_port() );
    CHECK( t, ::inet_pton( AF_INET, "127.0.0.1", &dst.sin_addr ) == 1 );

    std::array<int16_t, 240u> pcm {};
    pcm.fill( 4000 );
    CompanionS2sHeader hdr {};
    hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::StreamStart );
    hdr.stream_id = 77u;
    CHECK( t, send_s2s_pkt( tx_fd.get(), dst, hdr, nullptr, 0u ) );
    hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::AudioPcm16 );
    hdr.seq_num = 1u;
    hdr.sample_count = static_cast<uint16_t>( pcm.size() );
    CHECK( t, send_s2s_pkt( tx_fd.get(), dst, hdr, pcm.data(), pcm.size() ) );
    hdr.seq_num = 2u;
    CHECK( t, send_s2s_pkt( tx_fd.get(), dst, hdr, pcm.data(), pcm.size() ) );

    // Pacing: 1 frame played at t0, 0 frames at t0 + 10 ms, 2nd frame at t0 + 20 ms.
    const CoreIpcVoiceTickState awake_st { static_cast<uint32_t>( ipc::BioPhase::Awake ), 0u, false };
    step_companion_s2s( ctx, awake_st, false, 1000000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 1uLL );
    step_companion_s2s( ctx, awake_st, false, 1010000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 1uLL );
    step_companion_s2s( ctx, awake_st, false, 1000000000LL + kVoiceS2sFrameIntervalNs, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 2uLL );

    // EndOfStream transitions arbiter back to Idle and resets playout cadence.
    hdr.msg_type = static_cast<uint16_t>( CompanionS2sMsgType::StreamEnd );
    hdr.seq_num = 3u;
    hdr.sample_count = 0u;
    CHECK( t, send_s2s_pkt( tx_fd.get(), dst, hdr, nullptr, 0u ) );
    step_companion_s2s( ctx, awake_st, false, 1000000000LL + 2LL * kVoiceS2sFrameIntervalNs, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::Idle && ctx.next_playout_ns == 0LL );
    CHECK( t, oss_err.str().empty() );

    const int closes_before_shutdown = dev.close_calls;
    shutdown_voice_s2s_context( ctx );
    shutdown_voice_s2s_context( ctx );
    CHECK( t, !ctx.active && dev.close_calls == closes_before_shutdown + 1 && dev.close_calls == dev.open_calls );
}

void test_voice_s2s_suppression_barge_in_and_busy( TestRun& t )
{
    using namespace light_ai::audio;
    std::ostringstream oss_out;
    std::ostringstream oss_err;
    const Log log( oss_out, oss_err );

    VoiceDaemonConfig bad_cfg {};
    bad_cfg.enable_companion_s2s = true;
    bad_cfg.companion_rx.bind_ip = "not_an_ip";
    VoiceS2sContext ctx {};
    MockPcmDevice dev {};
    const PlaybackPcmOps ops = make_mock_ops( dev );
    CHECK( t, !init_voice_s2s_context( bad_cfg, ctx, log, &ops ).ok() );
    CHECK( t, !ctx.active && dev.open_calls == 1 && dev.close_calls == 1 );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = false;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    cfg.s2s_jitter_depth = 1u;
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &ops ).ok() );

    // Immediate barge-in abort (idempotent on same-tick step) + suppression dominance on expiry.
    abort_s2s_on_barge_in( ctx, 200000000LL );
    const CoreIpcVoiceTickState quiet_st { static_cast<uint32_t>( ipc::BioPhase::QuietWatch ), 0u, false };
    step_companion_s2s( ctx, quiet_st, true, 200001000LL, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::BargeInCooldown );
    CHECK( t, ctx.arbiter.stats().barge_in_aborts == 1uLL );
    const CoreIpcVoiceTickState hot_st { static_cast<uint32_t>( ipc::BioPhase::Awake ), 3u, false };
    step_companion_s2s( ctx, hot_st, false, 200001000LL + kVoiceBargeInCooldownNs, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::Suppressed );

    // Unknown BioPhase fails closed; DegradedSlowTime and WakeOnDemand restore Idle.
    const CoreIpcVoiceTickState unk_st { 99u, 0u, false };
    step_companion_s2s( ctx, unk_st, false, 600000000LL, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::Suppressed );
    const CoreIpcVoiceTickState slow_st { static_cast<uint32_t>( ipc::BioPhase::DegradedSlowTime ), 0u, false };
    step_companion_s2s( ctx, slow_st, false, 610000000LL, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::Idle );
    const CoreIpcVoiceTickState wake_st { static_cast<uint32_t>( ipc::BioPhase::WakeOnDemand ), 0u, false };
    step_companion_s2s( ctx, wake_st, false, 620000000LL, log );
    CHECK( t, ctx.arbiter.state() == ArbiterState::Idle );

    // Producer A busy must NOT pop/discard queued jitter frames.
    std::array<float, 128u> a_pcm {};
    a_pcm.fill( 0.2f );
    CHECK( t, ctx.arbiter.write_producer_a( a_pcm.data(), a_pcm.size(), 640000000LL ).ok() );
    ctx.jitter.begin_stream( 99u, 640000000LL );
    std::array<int16_t, 240u> b_pcm {};
    b_pcm.fill( 3000 );
    CHECK( t, ctx.jitter.push_pcm16( 99u, 1u, b_pcm.data(), b_pcm.size(), 0u, 640000000LL ).ok() );
    step_companion_s2s( ctx, wake_st, false, 640000000LL, log );
    CHECK( t, ctx.jitter.queued_frames() == 1u );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 0uLL );
    CHECK( t, ctx.arbiter.finish_producer_a( 650000000LL ).ok() );
    step_companion_s2s( ctx, wake_st, false, 660000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 1uLL );

    // Closed UDP socket with active context must not spam warnings.
    ctx.rx.close();
    step_companion_s2s( ctx, wake_st, false, 680000000LL, log );
    CHECK( t, oss_err.str().empty() );

    shutdown_voice_s2s_context( ctx );
}

void test_voice_drain_steady_and_pause( TestRun& t )
{
    using namespace light_ai::audio;
    CHECK( t, select_voice_poll_timeout_ms( false ) == kVoicePollTimeoutMs );
    CHECK( t, select_voice_poll_timeout_ms( true ) == kVoicePollTimeoutS2sMs );
    CHECK( t, should_run_kws_this_tick( 0u ) );
    CHECK( t, should_run_kws_this_tick( kMaxKwsFramesPerTick - 1u ) );
    CHECK( t, !should_run_kws_this_tick( kMaxKwsFramesPerTick ) );
    CHECK( t, !should_run_kws_this_tick( 0u, 0u ) );
    CHECK( t, !should_run_kws_this_tick( std::numeric_limits<std::size_t>::max() ) );

    // Steady-state 10 s @ 100 frames/s drained at kVoicePollTimeoutMs (20 ms/tick -> 2 frames/tick).
    AudioRing ring {};
    MelFrontend mel {};
    AudioFrame src {};
    src.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    src.pcm.fill( 1000 );

    std::size_t drained_steady = 0u;
    std::size_t on_frame_steady = 0u;
    std::size_t kws_steady = 0u;
    std::size_t skipped_steady = 0u;
    const auto pop_fn = [&ring]( AudioFrame& out ) noexcept { return ring.pop( out ); };
    const auto frame_cb = [&on_frame_steady]( AudioFrame& ) noexcept { ++on_frame_steady; };
    const auto mel_ready = []( const AudioFrame&, const MelFrame& ) noexcept { return true; };
    const auto kws_cb = [&kws_steady]( const AudioFrame&, const MelFrame& ) noexcept { ++kws_steady; };

    for ( std::size_t tick = 0u; tick < 500u; ++tick )
    {
        src.seq = static_cast<uint64_t>( tick * 2u + 1u );
        ring.push_overwrite( src );
        src.seq = static_cast<uint64_t>( tick * 2u + 2u );
        ring.push_overwrite( src );
        std::size_t tick_skip = 0u;
        drained_steady += drain_voice_capture_frames( pop_fn, mel, false, frame_cb, mel_ready, kws_cb, &tick_skip );
        skipped_steady += tick_skip;
    }
    CHECK( t, ring.dropped_count() == 0uLL && ring.empty() );
    CHECK( t, drained_steady == 1000u && on_frame_steady == 1000u );
    CHECK( t, kws_steady == 998u && skipped_steady == 0u && mel.frames_emitted() == 998uLL );

    // pause_voice=true still drains the ring and runs on_frame, with zero Mel/KWS invocations.
    for ( std::size_t i = 0u; i < kMaxCaptureDrainPerTick; ++i )
        ring.push_overwrite( src );
    std::size_t paused_frames = 0u;
    std::size_t paused_kws = 0u;
    std::size_t paused_skip = 99u;
    const auto paused_frame_cb = [&paused_frames]( AudioFrame& ) noexcept { ++paused_frames; };
    const auto paused_kws_cb = [&paused_kws]( const AudioFrame&, const MelFrame& ) noexcept { ++paused_kws; };
    const std::size_t drained_paused =
        drain_voice_capture_frames( pop_fn, mel, true, paused_frame_cb, mel_ready, paused_kws_cb, &paused_skip );
    CHECK( t, drained_paused == kMaxCaptureDrainPerTick && paused_frames == kMaxCaptureDrainPerTick );
    CHECK( t, ring.empty() && paused_kws == 0u && paused_skip == 0u && mel.frames_emitted() == 998uLL );
}

void test_voice_drain_backlog_and_kws_failure_cap( TestRun& t )
{
    using namespace light_ai::audio;
    AudioRing ring {};
    MelFrontend mel {};
    AudioFrame src {};
    src.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    src.pcm.fill( 1000 );
    const auto pop_fn = [&ring]( AudioFrame& out ) noexcept { return ring.pop( out ); };
    const auto noop_frame = []( AudioFrame& ) noexcept {};
    const auto mel_ready = []( const AudioFrame&, const MelFrame& ) noexcept { return true; };

    // Warm up MelFrontend (2 hops).
    for ( std::size_t i = 0u; i < 2u; ++i )
        ring.push_overwrite( src );
    std::size_t warmup_kws = 0u;
    const auto warmup_cb = [&warmup_kws]( const AudioFrame&, const MelFrame& ) noexcept { ++warmup_kws; };
    static_cast<void>( drain_voice_capture_frames( pop_fn, mel, false, noop_frame, mel_ready, warmup_cb ) );
    CHECK( t, warmup_kws == 0u );

    // Full 128-frame ring + ongoing 2 frames/tick producer: net drain 14/tick clears within 10 ticks.
    for ( int i = 0; i < kAudioRingCapacity; ++i )
        ring.push_overwrite( src );
    std::size_t kws_attempts = 0u;
    std::size_t skipped_total = 0u;
    // Simulate failing KWS callback: budget must still cap attempts at kMaxKwsFramesPerTick per tick.
    const auto failing_kws_cb = [&kws_attempts]( const AudioFrame&, const MelFrame& ) noexcept { ++kws_attempts; };
    for ( std::size_t tick = 0u; tick < 10u; ++tick )
    {
        const std::size_t before = kws_attempts;
        std::size_t tick_skip = 0u;
        static_cast<void>( drain_voice_capture_frames( pop_fn, mel, false, noop_frame, mel_ready, failing_kws_cb, &tick_skip ) );
        CHECK( t, ( kws_attempts - before ) <= kMaxKwsFramesPerTick );
        skipped_total += tick_skip;
        if ( tick < 9u )
        {
            ring.push_overwrite( src );
            ring.push_overwrite( src );
        }
    }
    CHECK( t, ring.dropped_count() == 0uLL && ring.empty() );
    CHECK( t, mel.frames_emitted() == 146uLL );
    CHECK( t, kws_attempts == 38u && skipped_total == 108u );

    // max_kws_per_tick == 0 drains all frames and skips KWS cleanly.
    for ( std::size_t i = 0u; i < 6u; ++i )
        ring.push_overwrite( src );
    std::size_t zero_kws = 0u;
    std::size_t zero_skip = 0u;
    const auto zero_cb = [&zero_kws]( const AudioFrame&, const MelFrame& ) noexcept { ++zero_kws; };
    const std::size_t drained_zero =
        drain_voice_capture_frames( pop_fn, mel, false, noop_frame, mel_ready, zero_cb, &zero_skip, 0u );
    CHECK( t, drained_zero == 6u && zero_kws == 0u && zero_skip == 6u );
}

bool write_s2s_key_test_file( const std::filesystem::path& path, const std::string_view content, const mode_t mode )
{
    std::ofstream ofs( path, std::ios::binary | std::ios::trunc );
    if ( !ofs.is_open() )
        return false;
    ofs.write( content.data(), static_cast<std::streamsize>( content.size() ) );
    ofs.close();
    if ( !ofs )
        return false;
    return ::chmod( path.c_str(), mode ) == 0;
}

void test_voice_s2s_cadence_drift_and_resync( TestRun& t )
{
    using namespace light_ai::audio;
    // Direct unit checks on advance_s2s_playout_ns saturation and boundary behavior.
    constexpr int64_t max_i64 = std::numeric_limits<int64_t>::max();
    CHECK( t, advance_s2s_playout_ns( 0LL, max_i64 ) == max_i64 );
    CHECK( t, advance_s2s_playout_ns( max_i64, max_i64 ) == max_i64 );
    CHECK( t, advance_s2s_playout_ns( 1000000000LL, 0LL ) == 0LL );
    CHECK( t, advance_s2s_playout_ns( 0LL, -kVoiceS2sFrameIntervalNs ) == 0LL );
    CHECK( t, advance_s2s_playout_ns( 1040000000LL, 1020000000LL ) == 1040000000LL );

    MockPcmDevice dev {};
    const PlaybackPcmOps ops = make_mock_ops( dev );
    std::ostringstream out {};
    std::ostringstream err {};
    const Log log( out, err );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = false;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    cfg.s2s_jitter_depth = 1u;

    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &ops ).ok() );

    std::array<int16_t, kCompanionS2sMaxSamples> pcm {};
    pcm.fill( 1000 );
    for ( uint32_t seq = 1u; seq <= 14u; ++seq )
        CHECK( t, ctx.jitter.push_pcm16( 100u, seq, pcm.data(), pcm.size(), 0u, 1000000000LL ).ok() );

    CoreIpcVoiceTickState ipc_st {};
    ipc_st.bio_phase = static_cast<uint32_t>( ipc::BioPhase::Awake );

    // Frame 1 at 1000 ms initializes next_playout_ns = 1020 ms.
    step_companion_s2s( ctx, ipc_st, false, 1000000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 1uLL );
    CHECK( t, ctx.next_playout_ns == 1020000000LL );

    // +4 ms overshoot on each frame must NOT drift the 20 ms playout grid.
    const std::array<int64_t, 4> jittered_ns { 1024000000LL, 1044000000LL, 1064000000LL, 1084000000LL };
    for ( std::size_t i = 0u; i < jittered_ns.size(); ++i )
    {
        step_companion_s2s( ctx, ipc_st, false, jittered_ns[i], log );
        CHECK( t, ctx.next_playout_ns == ( 1040000000LL + ( static_cast<int64_t>( i ) * kVoiceS2sFrameIntervalNs ) ) );
    }
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 5uLL );
    // Frame 6 fires right on 1100 ms (not drifted to 1104 ms).
    step_companion_s2s( ctx, ipc_st, false, 1100000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 6uLL );
    CHECK( t, ctx.next_playout_ns == 1120000000LL );

    // Exact 60 ms lag boundary preserves grid and catches up 1 frame per 10 ms tick.
    step_companion_s2s( ctx, ipc_st, false, 1180000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 7uLL );
    CHECK( t, ctx.next_playout_ns == 1140000000LL );
    step_companion_s2s( ctx, ipc_st, false, 1190000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 8uLL );
    CHECK( t, ctx.next_playout_ns == 1160000000LL );

    // Stall > 60 ms resyncs cleanly to now_ns + 20 ms without firing a burst 10 ms later.
    // Refresh jitter arrival timestamp so idle timeout (200 ms) does not preempt the stall test.
    CHECK( t, ctx.jitter.push_pcm16( 100u, 15u, pcm.data(), pcm.size(), 0u, 1190000000LL ).ok() );
    const int64_t stall_now = ctx.next_playout_ns + kVoiceS2sMaxCatchupLagNs + 1000000LL;
    step_companion_s2s( ctx, ipc_st, false, stall_now, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 9uLL );
    CHECK( t, ctx.next_playout_ns == ( stall_now + kVoiceS2sFrameIntervalNs ) );
    step_companion_s2s( ctx, ipc_st, false, stall_now + 10000000LL, log );
    CHECK( t, ctx.arbiter.stats().b_chunks_written == 9uLL );

    // Producer A preemption resets next_playout_ns to 0.
    std::array<float, 256> a_pcm {};
    a_pcm.fill( 0.1f );
    CHECK( t, ctx.arbiter.write_producer_a( a_pcm.data(), a_pcm.size(), stall_now + 25000000LL ).ok() );
    step_companion_s2s( ctx, ipc_st, false, stall_now + 26000000LL, log );
    CHECK( t, ctx.next_playout_ns == 0LL );
    CHECK( t, ctx.arbiter.finish_producer_a( stall_now + 27000000LL ).ok() );

    // pause_voice and barge-in both clear next_playout_ns.
    CHECK( t, ctx.jitter.push_pcm16( 100u, 16u, pcm.data(), pcm.size(), 0u, stall_now + 30000000LL ).ok() );
    step_companion_s2s( ctx, ipc_st, false, stall_now + 30000000LL, log );
    CHECK( t, ctx.next_playout_ns > 0LL );
    ipc_st.pause_voice = true;
    step_companion_s2s( ctx, ipc_st, false, stall_now + 50000000LL, log );
    CHECK( t, ctx.next_playout_ns == 0LL );

    ipc_st.pause_voice = false;
    CHECK( t, ctx.jitter.push_pcm16( 102u, 1u, pcm.data(), pcm.size(), 0u, stall_now + 60000000LL ).ok() );
    step_companion_s2s( ctx, ipc_st, false, stall_now + 60000000LL, log );
    CHECK( t, ctx.next_playout_ns > 0LL );
    step_companion_s2s( ctx, ipc_st, true, stall_now + 70000000LL, log );
    CHECK( t, ctx.next_playout_ns == 0LL );

    shutdown_voice_s2s_context( ctx );
}

void test_voice_s2s_key_file_permissions_and_types( TestRun& t, const std::filesystem::path& dir )
{
    using namespace light_ai::audio;
    constexpr std::string_view hex_lower = "00112233445566778899aabbccddeeff";
    constexpr std::string_view hex_upper = "00112233445566778899AABBCCDDEEFF";
    const std::array<uint8_t, kCompanionS2sKeyBytes> expected {
        0x00u, 0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u,
        0x88u, 0x99u, 0xAAu, 0xBBu, 0xCCu, 0xDDu, 0xEEu, 0xFFu,
    };

    const auto f0600 = dir / "key_0600.hex";
    const auto f0400 = dir / "key_0400.hex";
    const auto fcrlf = dir / "key_crlf.hex";
    CHECK( t, write_s2s_key_test_file( f0600, std::string( hex_lower ) + "\n", 0600 ) );
    CHECK( t, write_s2s_key_test_file( f0400, hex_upper, 0400 ) );
    CHECK( t, write_s2s_key_test_file( fcrlf, "  " + std::string( hex_lower ) + "\r\n", 0600 ) );

    CompanionS2sAuthKey key {};
    CHECK( t, load_companion_s2s_key_file( f0600.string(), key ).ok() );
    CHECK( t, key.configured && key.bytes == expected );
    scrub_companion_s2s_auth_key( key );
    const std::array<uint8_t, kCompanionS2sKeyBytes> zeros {};
    CHECK( t, !key.configured && key.bytes == zeros );

    CHECK( t, load_companion_s2s_key_file( f0400.string(), key ).ok() );
    CHECK( t, key.configured && key.bytes == expected );
    CHECK( t, load_companion_s2s_key_file( fcrlf.string(), key ).ok() );
    CHECK( t, key.configured && key.bytes == expected );

    // Sentinel key must remain untouched across every error path.
    CompanionS2sAuthKey sentinel {};
    sentinel.bytes.fill( 0xA5u );
    sentinel.configured = true;
    const CompanionS2sAuthKey sentinel_copy = sentinel;

    const std::array<mode_t, 6> bad_modes { 0644, 0640, 0604, 0660, 0700, 0444 };
    for ( std::size_t i = 0u; i < bad_modes.size(); ++i )
    {
        const auto bad_file = dir / ( "bad_mode_" + std::to_string( i ) + ".hex" );
        CHECK( t, write_s2s_key_test_file( bad_file, hex_lower, bad_modes[i] ) );
        const Status st = load_companion_s2s_key_file( bad_file.string(), sentinel );
        CHECK( t, !st.ok() && sentinel.configured == sentinel_copy.configured && sentinel.bytes == sentinel_copy.bytes );
    }

    // Symlink, directory, FIFO, missing file, empty path, embedded NUL path must fail closed.
    const auto sym = dir / "key_symlink.hex";
    std::error_code ec {};
    std::filesystem::create_symlink( f0600, sym, ec );
    CHECK( t, !ec );
    CHECK( t, !load_companion_s2s_key_file( sym.string(), sentinel ).ok() );
    CHECK( t, !load_companion_s2s_key_file( dir.string(), sentinel ).ok() );

    const auto fifo_path = dir / "key_fifo";
    CHECK( t, ::mkfifo( fifo_path.c_str(), 0600 ) == 0 );
    CHECK( t, !load_companion_s2s_key_file( fifo_path.string(), sentinel ).ok() );

    CHECK( t, !load_companion_s2s_key_file( ( dir / "does_not_exist.hex" ).string(), sentinel ).ok() );
    CHECK( t, !load_companion_s2s_key_file( "", sentinel ).ok() );
    CHECK( t, !load_companion_s2s_key_file( std::string_view( "a\0b", 3u ), sentinel ).ok() );
    CHECK( t, sentinel.configured == sentinel_copy.configured && sentinel.bytes == sentinel_copy.bytes );
}

void test_voice_s2s_key_content_and_auth_policy( TestRun& t, const std::filesystem::path& dir )
{
    using namespace light_ai::audio;
    constexpr std::string_view secret_hex = "deadbeefcafebabe0123456789abcdef";

    CompanionS2sAuthKey sentinel {};
    sentinel.bytes.fill( 0x5Au );
    sentinel.configured = true;
    const CompanionS2sAuthKey sentinel_copy = sentinel;

    const std::array<std::string, 7> bad_payloads {
        "",
        "   \n\t  ",
        "00112233445566778899aabbccddee",
        "00112233445566778899aabbccddeef",
        "00112233445566778899aabbccddeeff00",
        "00112233445566778899aabbccddeefg",
        "0011223344556677\n8899aabbccddeeff\n",
    };
    for ( std::size_t i = 0u; i < bad_payloads.size(); ++i )
    {
        const auto fp = dir / ( "bad_content_" + std::to_string( i ) + ".hex" );
        CHECK( t, write_s2s_key_test_file( fp, bad_payloads[i], 0600 ) );
        const Status st = load_companion_s2s_key_file( fp.string(), sentinel );
        CHECK( t, !st.ok() );
        CHECK( t, std::string_view( st.what() ).find( "00112233" ) == std::string_view::npos );
        CHECK( t, sentinel.configured == sentinel_copy.configured && sentinel.bytes == sentinel_copy.bytes );
    }

    // Exact 256 B boundary must pass; 257 B and oversized (> 256 B) must fail without mutating sentinel.
    const auto exact_256_fp = dir / "exact_256.hex";
    CHECK( t, write_s2s_key_test_file( exact_256_fp, std::string( 224u, ' ' ) + std::string( secret_hex ), 0600 ) );
    CompanionS2sAuthKey boundary_key {};
    CHECK( t, load_companion_s2s_key_file( exact_256_fp.string(), boundary_key ).ok() && boundary_key.configured );
    scrub_companion_s2s_auth_key( boundary_key );

    const auto over_257_fp = dir / "over_257.hex";
    CHECK( t, write_s2s_key_test_file( over_257_fp, std::string( 225u, ' ' ) + std::string( secret_hex ), 0600 ) );
    CHECK( t, !load_companion_s2s_key_file( over_257_fp.string(), sentinel ).ok() );

    const auto huge_fp = dir / "huge.hex";
    CHECK( t, write_s2s_key_test_file( huge_fp, std::string( 300u, 'a' ), 0600 ) );
    CHECK( t, !load_companion_s2s_key_file( huge_fp.string(), sentinel ).ok() );
    constexpr std::string_view nul_raw( "deadbeef\0cafebabe0123456789abcde", 32u );
    const Status nul_st = parse_companion_s2s_key_hex( nul_raw, sentinel );
    CHECK( t, !nul_st.ok() && std::string_view( nul_st.what() ).find( "deadbeef" ) == std::string_view::npos );
    CHECK( t, sentinel.configured == sentinel_copy.configured && sentinel.bytes == sentinel_copy.bytes );

    // Loopback IPv4 predicate boundaries.
    CHECK( t, is_s2s_ipv4_loopback( "127.0.0.1" ) );
    CHECK( t, is_s2s_ipv4_loopback( "127.255.255.254" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "0.0.0.0" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "128.0.0.1" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "localhost" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "::1" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "invalid" ) );
    CHECK( t, !is_s2s_ipv4_loopback( " 127.0.0.1" ) );
    CHECK( t, !is_s2s_ipv4_loopback( "127.0.0.1 " ) );

    // configure_voice_s2s_auth policy checks.
    const auto good_fp = dir / "valid_auth.hex";
    CHECK( t, write_s2s_key_test_file( good_fp, std::string( secret_hex ) + "\n", 0600 ) );

    VoiceDaemonConfig cfg_nonloop_nokey {};
    cfg_nonloop_nokey.enable_companion_s2s = true;
    cfg_nonloop_nokey.companion_rx.bind_ip = "0.0.0.0";
    CHECK( t, !configure_voice_s2s_auth( cfg_nonloop_nokey ).ok() );
    CHECK( t, !cfg_nonloop_nokey.companion_rx.auth_key.configured );

    VoiceDaemonConfig cfg_testnet_nokey {};
    cfg_testnet_nokey.enable_companion_s2s = true;
    cfg_testnet_nokey.companion_rx.bind_ip = "203.0.113.10";
    CHECK( t, !configure_voice_s2s_auth( cfg_testnet_nokey ).ok() );

    VoiceDaemonConfig cfg_nonloop_ok {};
    cfg_nonloop_ok.enable_companion_s2s = true;
    cfg_nonloop_ok.companion_rx.bind_ip = "0.0.0.0";
    cfg_nonloop_ok.s2s_key_file = good_fp.string();
    CHECK( t, configure_voice_s2s_auth( cfg_nonloop_ok ).ok() );
    CHECK( t, cfg_nonloop_ok.companion_rx.auth_key.configured && cfg_nonloop_ok.companion_rx.require_auth );

    VoiceDaemonConfig cfg_loop_nokey {};
    cfg_loop_nokey.enable_companion_s2s = true;
    cfg_loop_nokey.companion_rx.bind_ip = "127.0.0.1";
    CHECK( t, configure_voice_s2s_auth( cfg_loop_nokey ).ok() );
    CHECK( t, !cfg_loop_nokey.companion_rx.auth_key.configured && !cfg_loop_nokey.companion_rx.require_auth );

    VoiceDaemonConfig cfg_loop_key {};
    cfg_loop_key.enable_companion_s2s = true;
    cfg_loop_key.companion_rx.bind_ip = "127.0.0.1";
    cfg_loop_key.s2s_key_file = good_fp.string();
    CHECK( t, configure_voice_s2s_auth( cfg_loop_key ).ok() );
    CHECK( t, cfg_loop_key.companion_rx.auth_key.configured && cfg_loop_key.companion_rx.require_auth );

    VoiceDaemonConfig cfg_bad_ip {};
    cfg_bad_ip.enable_companion_s2s = true;
    cfg_bad_ip.companion_rx.bind_ip = "not_an_ip";
    CHECK( t, !configure_voice_s2s_auth( cfg_bad_ip ).ok() );

    VoiceDaemonConfig cfg_disabled_badkey {};
    cfg_disabled_badkey.enable_companion_s2s = false;
    cfg_disabled_badkey.s2s_key_file = ( dir / "missing.hex" ).string();
    CHECK( t, !configure_voice_s2s_auth( cfg_disabled_badkey ).ok() );
}

struct ScopedTempDir final
{
    std::filesystem::path path {};
    ~ScopedTempDir() noexcept
    {
        if ( !path.empty() )
        {
            std::error_code ec {};
            std::filesystem::remove_all( path, ec );
        }
    }
};

void test_voice_s2s_key_file_and_auth( TestRun& t )
{
    std::string tmpl = ( std::filesystem::temp_directory_path() / "light_ai_s2s_key_test_XXXXXX" ).string();
    char* const created = ::mkdtemp( tmpl.data() );
    CHECK( t, created != nullptr );
    if ( created == nullptr )
        return;
    const ScopedTempDir temp_dir { std::filesystem::path( created ) };
    test_voice_s2s_key_file_permissions_and_types( t, temp_dir.path );
    test_voice_s2s_key_content_and_auth_policy( t, temp_dir.path );
}

struct MockS2sAecState
{
    double atten = 0.1;
    uint32_t cancel_calls = 0u;
    uint32_t reset_calls = 0u;
    uint32_t destroy_calls = 0u;
    int16_t last_far0 = 0;
    int ctl_rate = 0;
    MockS2sAecState* self = nullptr;
};

void* mock_s2s_aec_init( const void* const ctx, const int frame_size, const int filter_length )
{
    if ( ctx == nullptr || frame_size <= 0 || filter_length <= 0 )
    {
        return nullptr;
    }
    return static_cast<const MockS2sAecState*>( ctx )->self;
}

void mock_s2s_aec_destroy( const void* const ctx, void* const state )
{
    (void)ctx;
    auto* const st = static_cast<MockS2sAecState*>( state );
    if ( st != nullptr )
    {
        ++st->destroy_calls;
    }
}

void mock_s2s_aec_reset( const void* const ctx, void* const state )
{
    (void)ctx;
    auto* const st = static_cast<MockS2sAecState*>( state );
    if ( st != nullptr )
    {
        ++st->reset_calls;
    }
}

void mock_s2s_aec_cancel( const void* const ctx,
                          void* const state,
                          const int16_t* const rec,
                          const int16_t* const play,
                          int16_t* const out )
{
    (void)ctx;
    auto* const st = static_cast<MockS2sAecState*>( state );
    if ( st == nullptr || rec == nullptr || play == nullptr || out == nullptr )
    {
        return;
    }
    ++st->cancel_calls;
    st->last_far0 = play[0];
    for ( std::size_t i = 0u; i < light_ai::audio::kSpeexAecFrameSamples; ++i )
    {
        const double scaled = static_cast<double>( rec[i] ) * st->atten;
        out[i] = static_cast<int16_t>( std::clamp( scaled, -32767.0, 32767.0 ) );
    }
}

int mock_s2s_aec_ctl( const void* const ctx, void* const state, const int request, void* const ptr )
{
    const auto* const c = static_cast<const MockS2sAecState*>( ctx );
    auto* const st = static_cast<MockS2sAecState*>( state );
    if ( c == nullptr || st == nullptr || st != c->self || ptr == nullptr )
    {
        return -1;
    }
    constexpr int speex_echo_get_sampling_rate = 25;
    auto* const rate_ptr = static_cast<int*>( ptr );
    switch ( request )
    {
        case light_ai::audio::kSpeexEchoSetSamplingRate:
            st->ctl_rate = *rate_ptr;
            return 0;
        case speex_echo_get_sampling_rate:
            *rate_ptr = st->ctl_rate;
            return 0;
        default:
            return -1;
    }
}

light_ai::audio::SpeexAecOps make_mock_s2s_aec_ops( MockS2sAecState& st )
{
    st.self = &st;
    light_ai::audio::SpeexAecOps ops {};
    ops.ctx = &st;
    ops.state_init = &mock_s2s_aec_init;
    ops.state_destroy = &mock_s2s_aec_destroy;
    ops.state_reset = &mock_s2s_aec_reset;
    ops.cancellation = &mock_s2s_aec_cancel;
    ops.ctl = &mock_s2s_aec_ctl;
    return ops;
}

void test_voice_s2s_aec_wiring_and_drift( TestRun& t )
{
    using namespace light_ai::audio;
    MockPcmDevice dev {};
    MockS2sAecState aec_st {};
    const PlaybackPcmOps pcm_ops = make_mock_ops( dev );
    const SpeexAecOps aec_ops = make_mock_s2s_aec_ops( aec_st );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;

    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pcm_ops, &aec_ops ).ok() );
    CHECK( t, ctx.active && ctx.aec.initialized() && aec_st.ctl_rate == static_cast<int>( kSpeexAecSampleRateHz ) );

    // Empty far-end ring -> clean idle bypass preserving raw_vad and mic PCM.
    AudioFrame mic {};
    mic.sample_count = kAudioFrameSamples;
    mic.vad_active = 1u;
    mic.pcm.fill( 10000 );
    bool clean_vad = false;
    CHECK( t, !process_voice_aec_frame( ctx, cfg, mic, clean_vad ) );
    CHECK( t, clean_vad && mic.pcm[0] == 10000 );
    CHECK( t, ctx.aec_frames_bypassed == 1uLL && aec_st.cancel_calls == 0u );

    // Writing 24 kHz S2S playback populates ctx.aec_ref_ring via AlsaPlaybackSink.
    std::array<float, 480u> tone_24k {};
    tone_24k.fill( 0.5f );
    CHECK( t, ctx.arbiter.write_producer_b( tone_24k.data(), tone_24k.size(), 100000000LL ).ok() );
    CHECK( t, !ctx.aec_ref_ring.empty() );

    // Full-duplex AEC cancels echo (10000 -> 1000) and updates ERLE + clean_vad.
    CHECK( t, process_voice_aec_frame( ctx, cfg, mic, clean_vad ) );
    CHECK( t, aec_st.cancel_calls == 1u && aec_st.last_far0 > 0 );
    CHECK( t, mic.pcm[0] == 1000 && ctx.aec_frames_processed == 1uLL );
    CHECK( t, ctx.last_erle.last_erle_db > 15.0f );

    // Dual-clock drift cap: queueing > kAecMaxRefQueueFrames trims oldest excess frames.
    AudioFrame ref {};
    ref.sample_count = kAudioFrameSamples;
    ref.pcm.fill( 2000 );
    for ( std::size_t i = 0u; i < kAecMaxRefQueueFrames + 4u; ++i )
    {
        (void)ctx.aec_ref_ring.push_overwrite( ref );
    }
    AudioFrame mic2 {};
    mic2.sample_count = kAudioFrameSamples;
    mic2.pcm.fill( 8000 );
    CHECK( t, process_voice_aec_frame( ctx, cfg, mic2, clean_vad ) );
    CHECK( t, ctx.aec_ref_dropped_slip >= 4uLL );
    CHECK( t, static_cast<std::size_t>( ctx.aec_ref_ring.size() ) < kAecMaxRefQueueFrames );

    shutdown_voice_s2s_context( ctx );
    CHECK( t, !ctx.active && !ctx.aec.initialized() && aec_st.destroy_calls == 1u );
}

void test_voice_s2s_aec_barge_in_and_errors( TestRun& t )
{
    using namespace light_ai::audio;
    MockPcmDevice dev {};
    MockS2sAecState aec_st {};
    const PlaybackPcmOps pcm_ops = make_mock_ops( dev );
    const SpeexAecOps aec_ops = make_mock_s2s_aec_ops( aec_st );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    // Invalid AEC filter_len fails closed and rolls back sink/rx cleanly.
    VoiceDaemonConfig bad_cfg {};
    bad_cfg.enable_companion_s2s = true;
    bad_cfg.enable_aec = true;
    bad_cfg.aec_filter_len = 8u;
    bad_cfg.companion_rx.bind_ip = "127.0.0.1";
    bad_cfg.companion_rx.port = 0u;
    VoiceS2sContext bad_ctx {};
    CHECK( t, !init_voice_s2s_context( bad_cfg, bad_ctx, log, &pcm_ops, &aec_ops ).ok() );
    CHECK( t, !bad_ctx.active && !bad_ctx.sink.is_open() && !bad_ctx.aec.initialized() );

    // Barge-in clears aec_ref_ring and resets clean_vad while preserving SpeexAec filter state.
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pcm_ops, &aec_ops ).ok() );

    AudioFrame ref {};
    ref.sample_count = kAudioFrameSamples;
    ref.pcm.fill( 3000 );
    (void)ctx.aec_ref_ring.push_overwrite( ref );
    (void)ctx.aec_ref_ring.push_overwrite( ref );
    abort_s2s_on_barge_in( ctx, 500000000LL );
    CHECK( t, ctx.aec_ref_ring.empty() && aec_st.reset_calls == 0u );

    // Cancel error path (invalid ERLE config -> cancel_monitored fails) leaves mic.pcm untouched.
    VoiceDaemonConfig bad_erle_cfg = cfg;
    bad_erle_cfg.aec_erle.min_erle_db = std::numeric_limits<float>::quiet_NaN();
    (void)ctx.aec_ref_ring.push_overwrite( ref );
    AudioFrame mic {};
    mic.sample_count = kAudioFrameSamples;
    mic.vad_active = 1u;
    mic.pcm.fill( 12345 );
    bool clean_vad = false;
    CHECK( t, !process_voice_aec_frame( ctx, bad_erle_cfg, mic, clean_vad ) );
    CHECK( t, clean_vad && mic.pcm[0] == 12345 );

    // Post-AEC barge-in gating: while G is not yet estimated, bypass frames never self-barge-in.
    clear_voice_aec_ref( ctx );
    ctx.aec_consec_bypass_speaking = 0u;
    for ( uint32_t i = 1u; i < kAecRawFallbackBypassFrames; ++i )
    {
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, false, true ) );
        CHECK( t, ctx.aec_consec_bypass_speaking == i );
    }
    // Single processed AEC frame resets the bypass streak.
    ctx.barge_in.last_ref_rms = 3000.0f;
    ctx.barge_in.last_mic_rms = 1500.0f;
    ctx.barge_in.last_clean_rms = 100.0f;
    ctx.last_erle.last_erle_db = 18.0f;
    CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, true, false ) );
    CHECK( t, ctx.aec_consec_bypass_speaking == 0u );

    // Once G is valid (~0.5), n=8 consecutive clean frames > 0.65 * G * ref_peak trigger barge-in.
    ctx.barge_in.g_estimate = 0.5f;
    ctx.barge_in.g_valid = true;
    ctx.barge_in.last_ref_rms = 3000.0f;
    ctx.barge_in.last_mic_rms = 4500.0f;
    ctx.barge_in.last_clean_rms = 3200.0f;
    ctx.last_erle.last_erle_db = 2.0f;
    for ( uint32_t i = 1u; i < kDefaultBargeInConsecFrames; ++i )
    {
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, true, true ) );
    }
    CHECK( t, should_trigger_post_aec_barge_in( ctx, true, true, true ) );

    // Persistent ref starvation during echo-only (raw_mic <= 1.5 * G * ref_peak) does NOT self-barge-in.
    ctx.barge_in.last_mic_rms = 1500.0f;
    for ( uint32_t i = 0u; i < 20u; ++i )
    {
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, false, true ) );
    }
    // Loud human speech above 1.5 * G * ref_peak during raw fallback requires kAecRawFallbackConsecFrames hits.
    ctx.barge_in.last_mic_rms = 4500.0f;
    for ( uint32_t i = 1u; i < kAecRawFallbackConsecFrames; ++i )
    {
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, false, true ) );
    }
    CHECK( t, should_trigger_post_aec_barge_in( ctx, true, false, true ) );
    // Non-speaking state resets streak and suppresses barge-in.
    CHECK( t, !should_trigger_post_aec_barge_in( ctx, false, false, true ) );
    CHECK( t, ctx.aec_consec_bypass_speaking == 0u );

    shutdown_voice_s2s_context( ctx );
    // When AEC is unavailable (!initialized), barge-in is suppressed during playback to prevent self-interrupt.
    CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, false, true ) );
    CHECK( t, !ctx.barge_in.last_telemetry.valid );
}

void test_voice_s2s_reopen_logging_and_recovery( TestRun& t )
{
    using namespace light_ai::audio;
    MockPcmDevice dev {};
    const PlaybackPcmOps pcm_ops = make_mock_ops( dev );
    std::ostringstream log_out;
    std::ostringstream log_err;
    const Log log( log_out, log_err, Log::Level::Error );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = false;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pcm_ops ).ok() );

    std::array<float, 240u> tone {};
    tone.fill( 0.4f );
    CHECK( t, ctx.arbiter.write_producer_b( tone.data(), tone.size(), 1000000000LL ).ok() );

    // Fail open() across drain and the entire next phrase.
    dev.inject_open_fail_count = 100;
    CHECK( t, !ctx.arbiter.finish_producer_b( 1010000000LL ).ok() );
    CHECK( t, log_err.str().find( "reopen failed" ) != std::string::npos );
    CHECK( t, ctx.sink.is_open() && ctx.sink.reopen_pending() );
    for ( int i = 0; i < 6; ++i )
    {
        dev.mock_now_ns += kPlaybackReopenBackoffNs;
        CHECK( t, !ctx.arbiter.write_producer_b( tone.data(), tone.size(), dev.mock_now_ns ).ok() );
    }
    CHECK( t, ctx.arbiter.finish_producer_b( 1200000000LL ).ok() );

    // Next phrase recovers once ALSA device is available again.
    dev.inject_open_fail_count = 0;
    const uint64_t frames_before = dev.total_frames_written.load( std::memory_order_relaxed );
    CHECK( t, ctx.arbiter.write_producer_b( tone.data(), tone.size(), 1300000000LL ).ok() );
    CHECK( t, ctx.arbiter.finish_producer_b( 1320000000LL ).ok() );
    CHECK( t, dev.total_frames_written.load( std::memory_order_relaxed ) > frames_before );

    shutdown_voice_s2s_context( ctx );
}

}  // namespace

void test_companion_s2s( TestRun& t )
{
    test_siphash_and_wire( t );
    test_wire_malformed_headers( t );
    test_replay_window( t );
    test_jitter_buffer( t );
    test_arbiter_priority_and_suppression( t );
    test_udp_receiver_loopback_and_security( t );
    test_kws_wake_debounce_and_fail_closed( t );
    test_voice_s2s_lifecycle_and_pacing( t );
    test_voice_s2s_suppression_barge_in_and_busy( t );
    test_voice_drain_steady_and_pause( t );
    test_voice_drain_backlog_and_kws_failure_cap( t );
    test_voice_s2s_cadence_drift_and_resync( t );
    test_voice_s2s_key_file_and_auth( t );
    test_voice_s2s_aec_wiring_and_drift( t );
    test_voice_s2s_aec_barge_in_and_errors( t );
    test_voice_s2s_reopen_logging_and_recovery( t );
}

void test_companion_s2s_threads( TestRun& t )
{
    using namespace light_ai::audio;
    MockPcmDevice dev {};
    AudioRing aec_ring {};
    light_ai::platform::PiMutex aec_mu {};
    AlsaPlaybackSink sink {};
    const AlsaPlaybackConfig cfg {};
    CHECK( t, sink.open( cfg, make_mock_ops( dev ), &aec_ring, &aec_mu ).ok() );

    VoiceProducerArbiter arbiter {};
    CHECK( t, arbiter.attach_sink( &sink ).ok() );

    std::atomic<bool> stop { false };
    std::atomic<uint64_t> unexpected_errors { 0uLL };
    std::array<float, 768u> buf_b {};
    std::array<float, 256u> buf_a {};
    buf_b.fill( 0.1f );
    buf_a.fill( -0.2f );

    std::thread thread_b( [&]() {
        int64_t ts = 10000000LL;
        for ( int i = 0; i < 120 && !stop.load( std::memory_order_acquire ); ++i )
        {
            const Status st = arbiter.write_producer_b( buf_b.data(), buf_b.size(), ts );
            if ( !st.ok() && st.code() != Errc::Busy )
            {
                unexpected_errors.fetch_add( 1uLL, std::memory_order_relaxed );
            }
            ts += 5000000LL;
        }
        (void)arbiter.finish_producer_b( ts );
    } );

    std::thread thread_a( [&]() {
        int64_t ts = 12000000LL;
        for ( int i = 0; i < 40; ++i )
        {
            const Status st = arbiter.write_producer_a( buf_a.data(), buf_a.size(), ts );
            if ( !st.ok() && st.code() != Errc::Busy )
            {
                unexpected_errors.fetch_add( 1uLL, std::memory_order_relaxed );
            }
            (void)arbiter.finish_producer_a( ts + 1000000LL );
            ts += 15000000LL;
        }
    } );

    std::thread thread_ctrl( [&]() { run_arbiter_ctrl_stress( arbiter ); } );

    thread_a.join();
    thread_ctrl.join();
    stop.store( true, std::memory_order_release );
    thread_b.join();

    const VoiceArbiterStats st = arbiter.stats();
    CHECK( t, unexpected_errors.load( std::memory_order_relaxed ) == 0uLL );
    CHECK( t, dev.writei_calls.load( std::memory_order_relaxed ) > 0uLL );
    CHECK( t, st.a_chunks_written > 0uLL );
    CHECK( t, st.barge_in_aborts > 0uLL );
    arbiter.detach_sink();
    CHECK( t, arbiter.state() == ArbiterState::Idle );
    sink.close();
}
