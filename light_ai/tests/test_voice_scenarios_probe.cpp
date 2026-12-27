// SPDX-License-Identifier: MIT
// tests/test_voice_scenarios_probe.cpp
// Unit and end-to-end acoustic-loopback tests for tools/voice_scenarios_probe_lib.hpp.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <sstream>
#include <thread>

#include "audio/alsa_capture.hpp"
#include "audio/alsa_playback.hpp"
#include "audio/speex_aec.hpp"
#include "audio/voice_daemon_config.hpp"
#include "check.hpp"
#include "core/audio_ring.hpp"
#include "core/log.hpp"
#include "core/stop_flag.hpp"
#include "suites.hpp"
#include "voice_scenarios_probe_lib.hpp"

namespace
{

using light_ai::audio::kAudioFrameSamples;
using light_ai::audio::PcmOps;
using light_ai::audio::PlaybackPcmOps;
using light_ai::audio::SpeexAecOps;
using light_ai::tools::evaluate_probe_verdicts;
using light_ai::tools::generate_probe_phrase_24k;
using light_ai::tools::ProbeClockOps;
using light_ai::tools::run_voice_scenarios_probe;
using light_ai::tools::validate_probe_config;
using light_ai::tools::VoiceProbeConfig;
using light_ai::tools::VoiceProbeReport;

struct MockAudioBus
{
    std::mutex mu;
    std::condition_variable cv;
    std::array<int16_t, kAudioFrameSamples> last_16k {};
    uint64_t cap_budget = 0uLL;
    int64_t cap_due_ns = 0LL;  // clock not yet turned into 10 ms capture frames
    uint64_t cap_produced = 0uLL;
    uint64_t cap_delivered = 0uLL;  // the capture thread is back in wait(): its last frame is in the ring
    std::atomic<uint64_t> writei_calls { 0uLL };
    std::atomic<uint64_t> aec_calls { 0uLL };
    std::atomic<int64_t> mono_ns { 1000000000LL };
    std::atomic<bool> closed { false };
    std::atomic<bool> inject_mute { false };
    std::atomic<bool> inject_room_noise { false };  // loud sound unrelated to playback
    std::atomic<uint64_t> inject_xrun_at_write { 0uLL };
    std::atomic<uint64_t> inject_self_barge_after_aec { 0uLL };
    std::atomic<uint32_t> pace_writei_ms { 0u };
    uint32_t noise_rng = 1u;
    long mock_delay_48k = 960;  // 20 ms @ 48 kHz -> causal lag ~ -160 @ 16 kHz
};

struct MockBusHandle
{
    MockAudioBus* bus = nullptr;
};

int64_t mock_now_ns( const void* const ctx ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    return h->bus->mono_ns.load( std::memory_order_acquire );
}

void mock_sleep_ms( const void* const ctx, const uint32_t ms ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    h->bus->mono_ns.fetch_add( static_cast<int64_t>( ms ) * 1000000LL, std::memory_order_release );
    std::unique_lock<std::mutex> lk( h->bus->mu );
    h->bus->cap_due_ns += static_cast<int64_t>( ms ) * 1000000LL;
    const uint64_t want_frames = static_cast<uint64_t>( h->bus->cap_due_ns / 10000000LL );
    h->bus->cap_due_ns -= static_cast<int64_t>( want_frames ) * 10000000LL;
    const uint64_t target = h->bus->cap_produced + want_frames;
    h->bus->cap_budget = std::max( h->bus->cap_budget, target );
    h->bus->cv.notify_all();
    // wait_until( system_clock ): TSan in GCC 10 does not intercept pthread_cond_clockwait used by wait_for.
    h->bus->cv.wait_until( lk, std::chrono::system_clock::now() + std::chrono::milliseconds( 200 ),
                           [&]() { return h->bus->cap_delivered >= target || h->bus->closed.load(); } );
}

void mock_realtime_sleep_ms( const void* const ctx, const uint32_t ms ) noexcept
{
    std::this_thread::sleep_for( std::chrono::milliseconds( ms ) );
    mock_sleep_ms( ctx, ms );
}

int mock_pb_open( const void* const ctx, void** const pcm_out, const char* const /*name*/, const int /*stream*/,
                  const int /*mode*/ ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    *pcm_out = h->bus;
    return 0;
}

int mock_pb_close( const void* const /*ctx*/, void* const /*pcm*/ ) noexcept
{
    return 0;
}

int mock_cap_close( const void* const ctx, void* const /*pcm*/ ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    {
        const std::lock_guard<std::mutex> lk( h->bus->mu );
        h->bus->closed.store( true, std::memory_order_release );
    }
    h->bus->cv.notify_all();
    return 0;
}

int mock_pb_set_params( const void* const /*ctx*/, void* const /*pcm*/, const int /*fmt*/, const int /*acc*/,
                        const unsigned int /*ch*/, const unsigned int /*rate*/, const int /*soft*/,
                        const unsigned int /*lat*/ ) noexcept
{
    return 0;
}

int mock_pb_prepare( const void* const /*ctx*/, void* const /*pcm*/ ) noexcept
{
    return 0;
}

long mock_pb_writei( const void* const ctx, void* const /*pcm*/, const void* const buf,
                     const unsigned long frames ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    const uint64_t call_idx = h->bus->writei_calls.fetch_add( 1uLL, std::memory_order_acq_rel ) + 1uLL;
    const uint64_t xrun_at = h->bus->inject_xrun_at_write.load( std::memory_order_acquire );
    if ( xrun_at > 0uLL && call_idx == xrun_at )
        return -32;  // -EPIPE

    const uint32_t pace_ms = h->bus->pace_writei_ms.load( std::memory_order_acquire );
    if ( pace_ms > 0u )
        std::this_thread::sleep_for( std::chrono::milliseconds( pace_ms ) );

    const auto* const s16 = static_cast<const int16_t*>( buf );
    const bool muted = h->bus->inject_mute.load( std::memory_order_acquire );
    const std::lock_guard<std::mutex> lk( h->bus->mu );
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        const std::size_t src = i * 3u;
        const int16_t v =
            ( !muted && src < frames ) ? static_cast<int16_t>( s16[src] / 2 ) : static_cast<int16_t>( 0 );
        h->bus->last_16k[i] = v;
    }
    return static_cast<long>( frames );
}

int mock_pb_drop( const void* const /*ctx*/, void* const /*pcm*/ ) noexcept
{
    return 0;
}

int mock_pb_drain( const void* const /*ctx*/, void* const /*pcm*/ ) noexcept
{
    return 0;
}

int mock_pb_delay( const void* const ctx, void* const /*pcm*/, long* const delayp ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    *delayp = h->bus->mock_delay_48k;
    return 0;
}

int mock_cap_open( const void* const ctx, void** const pcm_out, const char* const /*name*/, const int /*stream*/,
                   const int /*mode*/ ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    *pcm_out = h->bus;
    return 0;
}

int mock_cap_start( const void* const /*ctx*/, void* const /*pcm*/ ) noexcept
{
    return 0;
}

int mock_cap_wait( const void* const ctx, void* const /*pcm*/, const int timeout_ms ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    std::unique_lock<std::mutex> lk( h->bus->mu );
    h->bus->cap_delivered = h->bus->cap_produced;
    h->bus->cv.notify_all();
    const bool ready = h->bus->cv.wait_until(
        lk, std::chrono::system_clock::now() + std::chrono::milliseconds( std::clamp( timeout_ms, 1, 20 ) ),
        [&]() { return h->bus->cap_produced < h->bus->cap_budget || h->bus->closed.load(); } );
    if ( !ready || h->bus->closed.load() )
        return 0;
    return 1;
}

long mock_cap_readi( const void* const ctx, void* const /*pcm*/, void* const buf,
                     const unsigned long frames ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    auto* const dst = static_cast<int16_t*>( buf );
    const std::size_t n = std::min<std::size_t>( frames, kAudioFrameSamples );
    {
        const std::lock_guard<std::mutex> lk( h->bus->mu );
        if ( h->bus->cap_produced >= h->bus->cap_budget )
            return -11;  // -EAGAIN
        const uint64_t leak_after = h->bus->inject_self_barge_after_aec.load( std::memory_order_acquire );
        const bool leak_mic = ( leak_after > 0uLL ) && ( h->bus->aec_calls.load( std::memory_order_acquire ) >= leak_after );
        for ( std::size_t i = 0u; i < n; ++i )
        {
            const int16_t burst = ( ( i % 8u ) < 4u ) ? static_cast<int16_t>( 12000 ) : static_cast<int16_t>( -12000 );
            dst[i] = leak_mic ? burst : h->bus->last_16k[i];
            if ( h->bus->inject_room_noise.load( std::memory_order_acquire ) && h->bus->cap_produced > 20uLL )
            {
                h->bus->noise_rng = ( h->bus->noise_rng * 1664525u ) + 1013904223u;
                dst[i] = static_cast<int16_t>( static_cast<int32_t>( h->bus->noise_rng >> 20u ) - 2048 );
            }
        }
        ++h->bus->cap_produced;
    }
    h->bus->cv.notify_all();
    return static_cast<long>( n );
}

void* mock_aec_create( const void* const ctx, const int /*frame_size*/, const int /*filter_len*/ ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    return h->bus;
}

void mock_aec_destroy( const void* const /*ctx*/, void* const /*st*/ ) noexcept
{
}

void mock_aec_reset( const void* const /*ctx*/, void* const /*st*/ ) noexcept
{
}

int mock_aec_ctl( const void* const /*ctx*/, void* const /*st*/, const int /*req*/, void* const /*ptr*/ ) noexcept
{
    return 0;
}

void mock_aec_cancel( const void* const ctx, void* const /*st*/, const int16_t* const rec,
                      const int16_t* const /*play*/, int16_t* const out ) noexcept
{
    const auto* const h = static_cast<const MockBusHandle*>( ctx );
    const uint64_t call_idx = h->bus->aec_calls.fetch_add( 1uLL, std::memory_order_acq_rel ) + 1uLL;
    const uint64_t leak_after = h->bus->inject_self_barge_after_aec.load( std::memory_order_acquire );
    const bool leak = ( leak_after > 0uLL ) && ( call_idx >= leak_after );
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        const int16_t leak_val = ( ( i % 8u ) < 4u ) ? static_cast<int16_t>( 12000 ) : static_cast<int16_t>( -12000 );
        out[i] = leak ? leak_val : static_cast<int16_t>( rec[i] / 16 );
    }
}

PlaybackPcmOps make_mock_pb_ops( const MockBusHandle& h ) noexcept
{
    PlaybackPcmOps ops {};
    ops.ctx = &h;
    ops.open = &mock_pb_open;
    ops.close = &mock_pb_close;
    ops.set_params = &mock_pb_set_params;
    ops.prepare = &mock_pb_prepare;
    ops.writei = &mock_pb_writei;
    ops.drop = &mock_pb_drop;
    ops.drain = &mock_pb_drain;
    ops.delay = &mock_pb_delay;
    return ops;
}

PcmOps make_mock_cap_ops( const MockBusHandle& h ) noexcept
{
    PcmOps ops {};
    ops.ctx = &h;
    ops.open = &mock_cap_open;
    ops.close = &mock_cap_close;
    ops.set_params = &mock_pb_set_params;
    ops.prepare = &mock_pb_prepare;
    ops.start = &mock_cap_start;
    ops.resume = &mock_pb_prepare;
    ops.wait = &mock_cap_wait;
    ops.readi = &mock_cap_readi;
    ops.drop = &mock_pb_drop;
    return ops;
}

SpeexAecOps make_mock_aec_ops( const MockBusHandle& h ) noexcept
{
    SpeexAecOps ops {};
    ops.ctx = &h;
    ops.state_init = &mock_aec_create;
    ops.state_destroy = &mock_aec_destroy;
    ops.state_reset = &mock_aec_reset;
    ops.ctl = &mock_aec_ctl;
    ops.cancellation = &mock_aec_cancel;
    return ops;
}

void test_config_validation( TestRun& t )
{
    const VoiceProbeConfig ok {};
    CHECK( t, validate_probe_config( ok ).ok() );

    VoiceProbeConfig bad = ok;
    bad.phrase_ms = 50u;
    CHECK( t, !validate_probe_config( bad ).ok() );

    bad = ok;
    bad.scenario3_stall_ms = 20u;
    CHECK( t, !validate_probe_config( bad ).ok() );

    bad = ok;
    bad.phrase_amplitude = 1.5f;
    CHECK( t, !validate_probe_config( bad ).ok() );

    bad = ok;
    bad.lag_tolerance_samples = 41.0f;  // the tolerance may be tightened, never widened
    CHECK( t, !validate_probe_config( bad ).ok() );

    bad = ok;
    bad.playback_device.clear();
    CHECK( t, !validate_probe_config( bad ).ok() );
}

void test_phrase_generator_bounds( TestRun& t )
{
    std::array<float, 2400u> a {};
    std::array<float, 2400u> b {};
    generate_probe_phrase_24k( a.data(), a.size(), 0u, 0.25f );
    generate_probe_phrase_24k( b.data(), b.size(), 0u, 0.25f );

    double energy = 0.0;
    bool bounded = true;
    bool deterministic = true;
    for ( std::size_t i = 0u; i < a.size(); ++i )
    {
        if ( !std::isfinite( a[i] ) || std::fabs( a[i] ) > 0.95f )
            bounded = false;
        if ( a[i] != b[i] )
            deterministic = false;
        energy += static_cast<double>( a[i] ) * static_cast<double>( a[i] );
    }
    CHECK( t, bounded );
    CHECK( t, deterministic );
    CHECK( t, energy > 10.0 );
    CHECK( t, std::fabs( a.front() ) < 0.01f );
    CHECK( t, std::fabs( a.back() ) < 0.01f );
}

void test_verdicts_catch_all_four_failure_modes( TestRun& t )
{
    const VoiceProbeConfig cfg {};
    VoiceProbeReport base {};
    base.s1.audible_phrases = cfg.scenario1_phrases;
    base.s2.interrupted_count = cfg.scenario2_interrupted;
    base.s2.barge_in_count_delta = cfg.scenario2_interrupted;
    base.s2.full_after_audible = cfg.scenario2_full_after;
    base.s3.stall_actual_ms = cfg.scenario3_stall_ms;
    base.s3.expected_min_stall_frames = 6720uLL;
    base.s3.frames_written_during_stall = 9600uLL;
    base.s3.expected_min_prequeue_sounding_frames = 16200uLL;
    base.s3.prequeue_sounding_frames_48k = 21600uLL;
    base.s3.post_stall_phrase.audible = true;
    base.s4.barge_in_armed = true;
    base.s4.armed_speaking_frames = light_ai::audio::kDefaultBargeInWarmupFrames;
    base.s4.steady_delay_est_valid = true;
    base.s4.steady_delay_est_samples = -160.0f;
    evaluate_probe_verdicts( cfg, base );
    CHECK( t, base.all_passed );

    VoiceProbeReport mute_s1 = base;
    mute_s1.s1.audible_phrases = 9u;
    evaluate_probe_verdicts( cfg, mute_s1 );
    CHECK( t, !mute_s1.s1.passed && !mute_s1.all_passed );

    VoiceProbeReport busy_s1 = base;
    busy_s1.s1.write_busy_or_err = 1uLL;
    evaluate_probe_verdicts( cfg, busy_s1 );
    CHECK( t, !busy_s1.s1.passed && !busy_s1.all_passed );

    VoiceProbeReport desync_s2 = base;
    desync_s2.s2.aec_desync_delta = 1uLL;
    evaluate_probe_verdicts( cfg, desync_s2 );
    CHECK( t, !desync_s2.s2.passed && !desync_s2.all_passed );

    VoiceProbeReport reopen_s2 = base;
    reopen_s2.s2.reopen_delta = 1uLL;
    evaluate_probe_verdicts( cfg, reopen_s2 );
    CHECK( t, !reopen_s2.s2.passed && !reopen_s2.all_passed );

    VoiceProbeReport xrun_s3 = base;
    xrun_s3.s3.playback_xrun_delta = 1uLL;
    evaluate_probe_verdicts( cfg, xrun_s3 );
    CHECK( t, !xrun_s3.s3.passed && !xrun_s3.all_passed );

    VoiceProbeReport self_s4 = base;
    self_s4.s4.self_barge_in_count = 1uLL;
    evaluate_probe_verdicts( cfg, self_s4 );
    CHECK( t, !self_s4.s4.passed && !self_s4.all_passed );

    // The value left after the scenario 3 resync must not replace a missing steady one.
    VoiceProbeReport steady_missing = base;
    steady_missing.s4.steady_delay_est_valid = false;
    steady_missing.s4.delay_est_valid = true;
    steady_missing.s4.final_delay_est_samples = -160.0f;
    evaluate_probe_verdicts( cfg, steady_missing );
    CHECK( t, !steady_missing.s4.passed && !steady_missing.all_passed );

    VoiceProbeReport hardly_armed = base;
    hardly_armed.s4.armed_speaking_frames = light_ai::audio::kDefaultBargeInWarmupFrames - 1u;
    evaluate_probe_verdicts( cfg, hardly_armed );
    CHECK( t, !hardly_armed.s4.passed && !hardly_armed.all_passed );

    VoiceProbeReport holes = base;
    holes.s2.gap_count = 1u;
    evaluate_probe_verdicts( cfg, holes );
    CHECK( t, holes.s1.passed && holes.s2.passed && !holes.playout_continuous && !holes.all_passed );

    VoiceProbeReport starved_s3 = base;
    starved_s3.s3.prequeue_gap_count = 1u;
    evaluate_probe_verdicts( cfg, starved_s3 );
    CHECK( t, !starved_s3.s3.passed && !starved_s3.all_passed );

    // B2: all-zero prequeue must fail even when prequeue_gap_count == 0 and feeder wrote silence frames.
    VoiceProbeReport silent_prequeue_s3 = base;
    silent_prequeue_s3.s3.prequeue_sounding_frames_48k = 0uLL;
    silent_prequeue_s3.s3.prequeue_gap_count = 0u;
    evaluate_probe_verdicts( cfg, silent_prequeue_s3 );
    CHECK( t, !silent_prequeue_s3.s3.passed && !silent_prequeue_s3.all_passed );

    VoiceProbeReport steady_bad = base;
    steady_bad.s4.steady_delay_est_valid = true;
    steady_bad.s4.steady_delay_est_samples = +80.0f;
    steady_bad.s4.final_delay_est_samples = -160.0f;
    evaluate_probe_verdicts( cfg, steady_bad );
    CHECK( t, !steady_bad.s4.passed && !steady_bad.all_passed );
}

void test_end_to_end_probe_passes_with_mock_loopback( TestRun& t )
{
    MockAudioBus bus {};
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 500u;
    cfg.pause_ms = 120u;
    cfg.baseline_ms = 100u;
    cfg.scenario1_phrases = 10u;
    cfg.scenario2_interrupted = 5u;
    cfg.scenario2_full_after = 5u;
    cfg.scenario3_stall_ms = 200u;
    cfg.manual_feeder_step = true;

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    const StopFlag stop;
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    CHECK( t, st.ok() );
    CHECK( t, report.s1.passed );
    CHECK( t, report.s1.audible_phrases == 10u );
    CHECK( t, report.s1.write_busy_or_err == 0uLL );
    CHECK( t, report.s2.passed );
    CHECK( t, report.s2.barge_in_count_delta == 5uLL );
    CHECK( t, report.s2.full_after_audible == 5u );
    CHECK( t, report.s2.reopen_delta == 0uLL );
    CHECK( t, report.s3.passed );
    CHECK( t, report.s4.passed );
    CHECK( t, report.s4.self_barge_in_count == 0uLL );
    CHECK( t, report.s4.barge_in_armed );
    CHECK( t, report.s4.armed_speaking_frames >= light_ai::audio::kDefaultBargeInWarmupFrames );
    CHECK( t, report.s3.prequeue_gap_count == 0u );
    // The main loop slept 200 ms in the middle of this phrase, so the listener must have lost sound.
    CHECK( t, report.s3.stalled_phrase.gap_frames_48k > 4800uLL );
    CHECK( t, report.all_passed == report.playout_continuous );
}

void test_gap_finder( TestRun& t )
{
    using light_ai::tools::find_gaps;
    std::array<int16_t, 400u> pcm {};
    CHECK( t, find_gaps( pcm.data(), pcm.size() ).count == 0u );
    CHECK( t, find_gaps( pcm.data(), pcm.size() ).sounding_end == 0u );
    std::fill( pcm.begin() + 50, pcm.begin() + 300, static_cast<int16_t>( 100 ) );
    const auto full_gaps = find_gaps( pcm.data(), pcm.size() );
    CHECK( t, full_gaps.count == 0u );  // lead-in and tail are not holes
    CHECK( t, full_gaps.sounding_start == 50u );
    CHECK( t, full_gaps.sounding_end == 300u );
    CHECK( t, full_gaps.nonzero_frames_48k == 250uLL );
    std::fill( pcm.begin() + 100, pcm.begin() + 123, static_cast<int16_t>( 0 ) );
    CHECK( t, find_gaps( pcm.data(), pcm.size() ).count == 0u );  // 23 samples: below the threshold
    pcm[123] = 0;
    CHECK( t, find_gaps( pcm.data(), pcm.size() ).count == 1u );
    CHECK( t, find_gaps( pcm.data(), pcm.size() ).frames_48k == 24uLL );
}

// A silent speaker next to a TV or a talking person: the level rises, but it is not our phrase.
void test_end_to_end_mute_speaker_in_noisy_room( TestRun& t )
{
    MockAudioBus bus {};
    bus.inject_mute.store( true, std::memory_order_release );
    bus.inject_room_noise.store( true, std::memory_order_release );
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 200u;
    cfg.pause_ms = 120u;
    cfg.baseline_ms = 100u;
    cfg.scenario1_phrases = 2u;
    cfg.scenario2_interrupted = 1u;
    cfg.scenario2_full_after = 1u;
    cfg.require_barge_in_armed = false;
    cfg.manual_feeder_step = true;

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    const StopFlag stop;
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    CHECK( t, st.ok() );
    CHECK( t, report.s1.phrases.size() == 2u );
    for ( const auto& m : report.s1.phrases )
    {
        CHECK( t, m.peak_mic_rms >= cfg.min_mic_rms );  // the level alone would have passed
        CHECK( t, !m.audible );
    }
    CHECK( t, report.s1.audible_phrases == 0u );
    CHECK( t, !report.all_passed );
}

void test_end_to_end_detects_muted_speaker_bug( TestRun& t )
{
    MockAudioBus bus {};
    bus.inject_mute.store( true, std::memory_order_release );
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 200u;
    cfg.pause_ms = 100u;
    cfg.baseline_ms = 100u;
    cfg.scenario1_phrases = 2u;
    cfg.scenario2_interrupted = 1u;
    cfg.scenario2_full_after = 1u;
    cfg.require_barge_in_armed = false;
    cfg.manual_feeder_step = true;

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    const StopFlag stop;
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    CHECK( t, st.ok() );
    CHECK( t, report.s1.audible_phrases == 0u );
    CHECK( t, !report.s1.passed );
    CHECK( t, !report.all_passed );
}

void test_end_to_end_detects_xrun_and_self_barge( TestRun& t )
{
    MockAudioBus bus {};
    bus.inject_xrun_at_write.store( 25uLL, std::memory_order_release );
    bus.inject_self_barge_after_aec.store( 340uLL, std::memory_order_release );
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 500u;
    cfg.pause_ms = 120u;
    cfg.baseline_ms = 100u;
    cfg.scenario1_phrases = 10u;
    cfg.scenario2_interrupted = 2u;
    cfg.scenario2_full_after = 2u;
    cfg.manual_feeder_step = true;

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    const StopFlag stop;
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    CHECK( t, st.ok() );
    CHECK( t, report.s1.playback_xrun_delta >= 1uLL );
    CHECK( t, !report.s1.passed );
    CHECK( t, report.s4.self_barge_in_count >= 1uLL );
    CHECK( t, !report.s4.passed );
    CHECK( t, !report.all_passed );
}

void test_end_to_end_real_feeder_thread_stall( TestRun& t )
{
    MockAudioBus bus {};
    bus.pace_writei_ms.store( 10u, std::memory_order_release );
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_realtime_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 200u;
    cfg.pause_ms = 100u;
    cfg.baseline_ms = 50u;
    cfg.scenario1_phrases = 1u;
    cfg.scenario2_interrupted = 1u;
    cfg.scenario2_full_after = 1u;
    cfg.scenario3_stall_ms = 100u;
    cfg.scenario3_prequeue_ms = 260u;
    cfg.require_barge_in_armed = false;
    cfg.manual_feeder_step = false;  // Exercises real background AlsaPlaybackSink feeder thread

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    const StopFlag stop;
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    CHECK( t, st.ok() );
    CHECK( t, report.s3.passed );
    CHECK( t, report.s3.frames_written_during_stall >= report.s3.expected_min_stall_frames );
    CHECK( t, report.s3.playback_xrun_delta == 0uLL );
    CHECK( t, report.s3.write_busy_or_err == 0uLL );
}

void test_audible_rejects_short_sounding_span( TestRun& t )
{
    const VoiceProbeConfig cfg {};
    light_ai::tools::PhraseMetrics m {};
    m.frames_written_48k = 20000uLL;
    m.peak_ref_rms = 1000.0f;
    m.peak_mic_rms = 800.0f;
    m.mean_mic_rms = 500.0f;
    m.mic_frames = 40u;
    m.mic_corr = 0.80f;
    m.mic_corr_control = 0.05f;
    m.sounding_span_48k = 14999uLL;
    CHECK( t, !light_ai::tools::is_phrase_audible( cfg, 10.0f, 15000uLL, m ) );
    m.sounding_span_48k = 15000uLL;
    CHECK( t, light_ai::tools::is_phrase_audible( cfg, 10.0f, 15000uLL, m ) );
}

// B1 TSan test: StopFlag requested concurrently while real AlsaPlaybackSink feeder thread writes into PlaybackTap.
void test_end_to_end_real_feeder_mid_run_stop_tsan( TestRun& t )
{
    MockAudioBus bus {};
    bus.pace_writei_ms.store( 5u, std::memory_order_release );
    const MockBusHandle handle { &bus };
    const PlaybackPcmOps pb_ops = make_mock_pb_ops( handle );
    const PcmOps cap_ops = make_mock_cap_ops( handle );
    const SpeexAecOps aec_ops = make_mock_aec_ops( handle );
    const ProbeClockOps clk_ops { &handle, &mock_now_ns, &mock_realtime_sleep_ms };

    VoiceProbeConfig cfg {};
    cfg.capture_device = "mock_cap";
    cfg.playback_device = "mock_pb";
    cfg.phrase_ms = 200u;
    cfg.pause_ms = 100u;
    cfg.baseline_ms = 50u;
    cfg.scenario1_phrases = 3u;
    cfg.scenario2_interrupted = 1u;
    cfg.scenario2_full_after = 1u;
    cfg.scenario3_stall_ms = 100u;
    cfg.scenario3_prequeue_ms = 260u;
    cfg.require_barge_in_armed = false;
    cfg.manual_feeder_step = false;

    std::ostringstream oss;
    const Log log( oss, oss, Log::Level::Error );
    StopFlag stop;
    std::thread stopper( [&stop]() {
        std::this_thread::sleep_for( std::chrono::milliseconds( 110 ) );
        stop.request();
    } );
    VoiceProbeReport report {};
    const Status st = run_voice_scenarios_probe( cfg, log, stop, report, &cap_ops, &pb_ops, &aec_ops, &clk_ops );
    stopper.join();
    CHECK( t, st.ok() );
    CHECK( t, report.aborted_by_signal );
    CHECK( t, !report.all_passed );
}

}  // namespace

void test_voice_scenarios_probe( TestRun& t )
{
    test_config_validation( t );
    test_phrase_generator_bounds( t );
    test_gap_finder( t );
    test_audible_rejects_short_sounding_span( t );
    test_verdicts_catch_all_four_failure_modes( t );
    test_end_to_end_probe_passes_with_mock_loopback( t );
    test_end_to_end_detects_muted_speaker_bug( t );
    test_end_to_end_mute_speaker_in_noisy_room( t );
    test_end_to_end_detects_xrun_and_self_barge( t );
    test_end_to_end_real_feeder_thread_stall( t );
    test_end_to_end_real_feeder_mid_run_stop_tsan( t );
}
