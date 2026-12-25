// SPDX-License-Identifier: MIT
// tests/test_voice_aec_barge_in.cpp
// PR-FIX-07 synthetic echo & barge-in regression tests (cold start, human barge-in <= 200 ms,
// 2x speaker volume shifts, 20 dropped ref frames, room-change reset/reconvergence, Producer A).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

#include "audio/speex_aec.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "check.hpp"
#include "core/log.hpp"
#include "suites.hpp"

namespace
{

using namespace light_ai::audio;

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr std::size_t kMaxDelaySamples = 8192u;
static_assert( kMaxDelaySamples > 3600u + 560u,
               "SyntheticRoom history must hold max delay (3600) plus reverb tail (560) without wrap" );
constexpr int64_t kFrameStepNs = 10000000LL;  // 10 ms per 160-sample frame @ 16 kHz

struct MockPlaybackDev
{
    uint32_t open_calls = 0u;
    uint32_t write_calls = 0u;
};

struct MockPlaybackCtx
{
    MockPlaybackDev* dev = nullptr;
};

int mock_pb_open( const void* const ctx, void** const pcm_out, const char*, const int, const int )
{
    auto* const dev = static_cast<const MockPlaybackCtx*>( ctx )->dev;
    ++dev->open_calls;
    *pcm_out = dev;
    return 0;
}

int mock_pb_close( const void*, void* ) { return 0; }

int mock_pb_set_params( const void*, void*, const int, const int, const unsigned int, const unsigned int, const int, const unsigned int )
{
    return 0;
}

long mock_pb_writei( const void* const ctx, void*, const void*, const unsigned long frames )
{
    auto* const dev = static_cast<const MockPlaybackCtx*>( ctx )->dev;
    ++dev->write_calls;
    return static_cast<long>( frames );
}

int mock_pb_drop( const void*, void* ) { return 0; }
int mock_pb_drain( const void*, void* ) { return 0; }
int mock_pb_prepare( const void*, void* ) { return 0; }

PlaybackPcmOps make_pb_ops( const MockPlaybackCtx& ctx ) noexcept
{
    PlaybackPcmOps ops {};
    ops.ctx = &ctx;
    ops.open = &mock_pb_open;
    ops.close = &mock_pb_close;
    ops.set_params = &mock_pb_set_params;
    ops.prepare = &mock_pb_prepare;
    ops.writei = &mock_pb_writei;
    ops.drop = &mock_pb_drop;
    ops.drain = &mock_pb_drain;
    return ops;
}

float next_uniform( uint32_t& state ) noexcept
{
    state = state * 1664525u + 1013904223u;
    return static_cast<float>( ( state >> 8u ) & 0xFFFFu ) / 32768.0f - 1.0f;
}

// Deterministic synthetic acoustic room: delay (40/80/120 ms), multi-tap reverb, soft speaker
// nonlinearity (tanh), and pseudo-random ambient noise.
struct SyntheticRoom
{
    float read_delayed( const std::size_t lag ) const noexcept
    {
        const std::size_t idx = ( write_pos + kMaxDelaySamples - ( lag % kMaxDelaySamples ) ) % kMaxDelaySamples;
        return history[idx];
    }

    void generate_far_end_frame( std::array<int16_t, kAudioFrameSamples>& ref_pcm, const float amp ) noexcept
    {
        for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
        {
            const double t = static_cast<double>( sample_idx + i ) / 16000.0;
            const float env = static_cast<float>( 0.72 + 0.28 * std::sin( kTwoPi * 3.1 * t ) );
            const float w = next_uniform( rng_far );
            far_lp = 0.55f * far_lp + 0.85f * w;
            const float v = std::clamp( amp * env * far_lp, -30000.0f, 30000.0f );
            ref_pcm[i] = static_cast<int16_t>( v );
        }
    }

    void synthesize_mic_frame( const std::array<int16_t, kAudioFrameSamples>& ref_pcm,
                               std::array<int16_t, kAudioFrameSamples>& mic_pcm,
                               const float human_amp ) noexcept
    {
        for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
        {
            history[write_pos] = static_cast<float>( ref_pcm[i] );
            const float d0 = read_delayed( delay_samples );
            const float d1 = read_delayed( delay_samples + 240u ) * 0.22f;
            const float d2 = read_delayed( delay_samples + 560u ) * 0.08f;
            const float raw_echo = polarity * gain * ( d0 + d1 + d2 );
            const float sat_echo = nl_scale * std::tanh( raw_echo / nl_scale );
            const float asym = nl_asym * ( raw_echo * std::fabs( raw_echo ) ) / 12000.0f;
            const float nl_echo = sat_echo + asym;

            float human = 0.0f;
            if ( human_amp > 0.0f )
            {
                const float hw = next_uniform( rng_human );
                human_lp = 0.45f * human_lp + 0.90f * hw;
                human = human_amp * human_lp;
            }
            const float noise = next_uniform( rng_noise ) * noise_amp;
            const float mixed = std::clamp( nl_echo + human + noise, -32767.0f, 32767.0f );
            mic_pcm[i] = static_cast<int16_t>( mixed );
            write_pos = ( write_pos + 1u ) % kMaxDelaySamples;
        }
        sample_idx += kAudioFrameSamples;
    }

    std::array<float, kMaxDelaySamples> history {};
    std::size_t write_pos = 0u;
    std::size_t delay_samples = 1280u;  // 80 ms default
    float gain = 0.55f;
    float polarity = 1.0f;
    float noise_amp = 30.0f;
    float nl_scale = 18000.0f;
    float nl_asym = 0.0f;
    uint32_t rng_noise = 0x13579BDFu;
    uint32_t rng_far = 0x2468ACE1u;
    uint32_t rng_human = 0x9E3779B9u;
    float far_lp = 0.0f;
    float human_lp = 0.0f;
    uint64_t sample_idx = 0uLL;
};

// Deterministic adaptive NLMS echo canceller used when libspeexdsp.so.1 is not installed on host.
struct SimNlmsAecState
{
    std::vector<float> weights {};
    std::vector<float> ref_hist {};
    std::size_t head = 0u;
    uint32_t reset_calls = 0u;
    uint32_t cancel_calls = 0u;
};

struct SimNlmsAecCtx
{
    SimNlmsAecState* st = nullptr;
};

void* sim_aec_init( const void* const ctx, const int frame_size, const int filter_length )
{
    if ( ctx == nullptr || frame_size <= 0 || filter_length <= 0 )
        return nullptr;
    auto* const st = static_cast<const SimNlmsAecCtx*>( ctx )->st;
    st->weights.assign( static_cast<std::size_t>( filter_length ), 0.0f );
    st->ref_hist.assign( static_cast<std::size_t>( filter_length ), 0.0f );
    st->head = 0u;
    return st;
}

void sim_aec_destroy( const void*, void* ) {}

void sim_aec_reset( const void*, void* const state )
{
    auto* const st = static_cast<SimNlmsAecState*>( state );
    std::fill( st->weights.begin(), st->weights.end(), 0.0f );
    std::fill( st->ref_hist.begin(), st->ref_hist.end(), 0.0f );
    st->head = 0u;
    ++st->reset_calls;
}

void sim_aec_cancel( const void*, void* const state, const int16_t* const rec, const int16_t* const play, int16_t* const out )
{
    auto* const st = static_cast<SimNlmsAecState*>( state );
    ++st->cancel_calls;
    const std::size_t n_taps = st->weights.size();
    if ( n_taps == 0u || st->ref_hist.size() != n_taps )
        return;
    constexpr float mu = 0.35f;
    constexpr float eps = 1e6f;
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        st->ref_hist[st->head] = static_cast<float>( play[i] );
        float y = 0.0f;
        float power = eps;
        for ( std::size_t k = 0u; k < n_taps; ++k )
        {
            const std::size_t idx = ( st->head + n_taps - k ) % n_taps;
            const float x = st->ref_hist[idx];
            y += st->weights[k] * x;
            power += x * x;
        }
        const float err = static_cast<float>( rec[i] ) - y;
        const float step = ( mu * err ) / power;
        for ( std::size_t k = 0u; k < n_taps; ++k )
        {
            const std::size_t idx = ( st->head + n_taps - k ) % n_taps;
            st->weights[k] += step * st->ref_hist[idx];
        }
        out[i] = static_cast<int16_t>( std::clamp( err, -32767.0f, 32767.0f ) );
        st->head = ( st->head + 1u ) % n_taps;
    }
}

int sim_aec_ctl( const void*, void*, const int, void* ) { return 0; }

SpeexAecOps make_sim_aec_ops( const SimNlmsAecCtx& ctx ) noexcept
{
    SpeexAecOps ops {};
    ops.ctx = &ctx;
    ops.state_init = &sim_aec_init;
    ops.state_destroy = &sim_aec_destroy;
    ops.state_reset = &sim_aec_reset;
    ops.cancellation = &sim_aec_cancel;
    ops.ctl = &sim_aec_ctl;
    return ops;
}

bool step_one_echo_frame( VoiceS2sContext& ctx,
                          const VoiceDaemonConfig& cfg,
                          SyntheticRoom& room,
                          const float ref_amp,
                          const float human_amp,
                          const bool speaking,
                          const bool push_ref,
                          const int64_t now_ns ) noexcept
{
    AudioFrame ref {};
    ref.sample_count = kAudioFrameSamples;
    if ( ref_amp > 0.0f )
        room.generate_far_end_frame( ref.pcm, ref_amp );

    AudioFrame mic {};
    mic.sample_count = kAudioFrameSamples;
    room.synthesize_mic_frame( ref.pcm, mic.pcm, human_amp );
    const float raw_rms = compute_rms_i16( mic.pcm.data(), kAudioFrameSamples );
    mic.vad_active = ( raw_rms >= 400.0f ) ? 1u : 0u;

    if ( push_ref )
        static_cast<void>( ctx.aec_ref_ring.push_overwrite( ref ) );

    bool clean_vad = false;
    const bool aec_ok = process_voice_aec_frame( ctx, cfg, mic, clean_vad );
    return should_trigger_post_aec_barge_in( ctx, speaking, aec_ok, clean_vad, cfg.barge_in, now_ns );
}

uint32_t run_echo_frames( VoiceS2sContext& ctx,
                          const VoiceDaemonConfig& cfg,
                          SyntheticRoom& room,
                          int64_t& now_ns,
                          const uint32_t count,
                          const float ref_amp,
                          const float human_amp,
                          const bool speaking,
                          const bool push_ref ) noexcept
{
    uint32_t hits = 0u;
    for ( uint32_t f = 0u; f < count; ++f )
    {
        now_ns += kFrameStepNs;
        if ( step_one_echo_frame( ctx, cfg, room, ref_amp, human_amp, speaking, push_ref, now_ns ) )
            ++hits;
    }
    return hits;
}

uint32_t run_barge_in_probe( VoiceS2sContext& ctx,
                             const VoiceDaemonConfig& cfg,
                             SyntheticRoom& room,
                             int64_t& now_ns,
                             const float ref_amp,
                             const float human_amp,
                             const bool abort_on_hit ) noexcept
{
    for ( uint32_t f = 1u; f <= 20u; ++f )
    {
        now_ns += kFrameStepNs;
        if ( step_one_echo_frame( ctx, cfg, room, ref_amp, human_amp, true, true, now_ns ) )
        {
            if ( abort_on_hit )
                abort_s2s_on_barge_in( ctx, now_ns );
            return f;
        }
    }
    return 0u;
}

VoiceDaemonConfig make_test_cfg( const bool producer_a_mode )
{
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = !producer_a_mode;
    if ( producer_a_mode )
        cfg.latent_bank_path = "dummy_bank.bion";
    cfg.enable_aec = true;
    cfg.aec_filter_len = kDefaultAecFilterLen;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    return cfg;
}

// Scenario 1: Cold start (empty filter), 5 phrases with pauses across 40/80/120 ms delays -> 0 barge-ins, 0 resets.
void test_scenario1_cold_start_five_phrases( TestRun& t )
{
    const std::array<std::size_t, 3> delays = { 640u, 1280u, 1920u };
    for ( const std::size_t delay_samples : delays )
    {
        MockPlaybackDev dev {};
        const MockPlaybackCtx pb_ctx { &dev };
        const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
        SimNlmsAecState aec_st {};
        const SimNlmsAecCtx aec_ctx { &aec_st };
        const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
        std::ostringstream log_out;
        const Log log( log_out, log_out, Log::Level::Error );

        const VoiceDaemonConfig cfg = make_test_cfg( false );
        VoiceS2sContext ctx {};
        CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );
        CHECK_EQ( t, ctx.aec.filter_length(), 3200u );

        SyntheticRoom room {};
        room.delay_samples = delay_samples;
        room.gain = 0.55f;

        uint32_t false_barge_ins = 0u;
        int64_t now_ns = 1000000000LL;
        for ( uint32_t phrase = 0u; phrase < 5u; ++phrase )
        {
            false_barge_ins += run_echo_frames( ctx, cfg, room, now_ns, 80u, 5000.0f, 0.0f, true, true );
            false_barge_ins += run_echo_frames( ctx, cfg, room, now_ns, 30u, 0.0f, 0.0f, false, false );
        }
        CHECK_EQ( t, false_barge_ins, 0u );
        CHECK_EQ( t, aec_st.reset_calls, 0u );
        CHECK( t, ctx.barge_in.g_valid );
        shutdown_voice_s2s_context( ctx );
    }
}

// Scenario 2: Echo + human speech above expected echo -> 1 barge-in <= 200 ms (start, mid-phrase, post-barge-in).
void test_scenario2_human_barge_in_latency( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    room.gain = 0.50f;
    int64_t now_ns = 2000000000LL;

    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ), 0u );
    CHECK( t, ctx.barge_in.g_valid );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 25u, 0.0f, 0.0f, false, false ), 0u );

    // 2a: Start of phrase -> <= 200 ms (verify telemetry before abort clears it per N6).
    const uint32_t d_start = run_barge_in_probe( ctx, cfg, room, now_ns, 5000.0f, 4500.0f, false );
    CHECK( t, d_start > 0u && d_start <= 20u );
    CHECK( t, ctx.barge_in.last_telemetry.valid );
    CHECK( t, ctx.barge_in.last_telemetry.residual_rms >= cfg.barge_in.min_clean_rms );
    abort_s2s_on_barge_in( ctx, now_ns );
    CHECK( t, !ctx.barge_in.last_telemetry.valid );
    CHECK_EQ( t, aec_st.reset_calls, 0u );

    // 2b: Mid-phrase -> <= 200 ms, and human speech does not inflate G.
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 25u, 0.0f, 0.0f, false, false ), 0u );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 40u, 5000.0f, 0.0f, true, true ), 0u );
    const float g_before = ctx.barge_in.g_estimate;
    const uint32_t d_mid = run_barge_in_probe( ctx, cfg, room, now_ns, 5000.0f, 4500.0f, true );
    CHECK( t, d_mid > 0u && d_mid <= 20u );
    CHECK( t, ctx.barge_in.g_estimate <= g_before * 1.15f );
    CHECK_EQ( t, aec_st.reset_calls, 0u );

    // 2c: Immediately after prior barge-in -> <= 200 ms.
    const uint32_t d_post = run_barge_in_probe( ctx, cfg, room, now_ns, 5000.0f, 4500.0f, false );
    CHECK( t, d_post > 0u && d_post <= 20u );
    CHECK_EQ( t, aec_st.reset_calls, 0u );
    shutdown_voice_s2s_context( ctx );
}

// Scenario 3: 2x speaker volume changes in both directions between phrases -> 0 false barge-ins & G adapts.
void test_scenario3_volume_changes_2x( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    const std::array<float, 3> gains = { 0.45f, 0.90f, 0.45f };
    std::array<float, 3> g_tracked {};
    int64_t now_ns = 3000000000LL;
    uint32_t false_barge_ins = 0u;

    for ( std::size_t idx = 0u; idx < gains.size(); ++idx )
    {
        room.gain = gains[idx];
        false_barge_ins += run_echo_frames( ctx, cfg, room, now_ns, 320u, 4500.0f, 0.0f, true, true );
        g_tracked[idx] = ctx.barge_in.g_estimate;
        false_barge_ins += run_echo_frames( ctx, cfg, room, now_ns, 30u, 0.0f, 0.0f, false, false );
    }
    CHECK_EQ( t, false_barge_ins, 0u );
    CHECK_EQ( t, aec_st.reset_calls, 0u );
    CHECK( t, g_tracked[1] > g_tracked[0] * 1.35f );
    CHECK( t, g_tracked[2] < g_tracked[1] * 0.75f );
    shutdown_voice_s2s_context( ctx );
}

// Scenario 4: 20 consecutive dropped reference frames during speech -> 0 self-barge-ins.
void test_scenario4_dropped_ref_frames( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    room.gain = 0.55f;
    int64_t now_ns = 4000000000LL;

    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ), 0u );
    CHECK( t, ctx.barge_in.g_valid );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 20u, 5000.0f, 0.0f, true, false ), 0u );
    shutdown_voice_s2s_context( ctx );
}

// Scenario 5: Real degradation of converged filter -> ERLE reset triggers & filter reconverges.
void test_scenario5_room_change_reset_and_reconverge( TestRun& t )
{
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );

    SpeexAec aec {};
    CHECK( t, aec.init( kSpeexAecFrameSamples, kDefaultAecFilterLen, kSpeexAecSampleRateHz, aec_ops ).ok() );

    AecErleMonitorConfig erle_cfg {};
    erle_cfg.min_erle_db = 6.0f;
    erle_cfg.converge_frames = 20u;
    erle_cfg.debounce_frames = 40u;

    SyntheticRoom room {};
    room.delay_samples = 640u;
    room.gain = 0.60f;
    std::array<int16_t, kAudioFrameSamples> ref {};
    std::array<int16_t, kAudioFrameSamples> mic {};
    std::array<int16_t, kAudioFrameSamples> clean {};
    AecErleStats st {};

    for ( uint32_t f = 0u; f < 100u; ++f )
    {
        room.generate_far_end_frame( ref, 5000.0f );
        room.synthesize_mic_frame( ref, mic, 0.0f );
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), kAudioFrameSamples, erle_cfg, st ).ok() );
    }
    CHECK( t, st.converged );
    CHECK_EQ( t, aec_st.reset_calls, 0u );

    // Force sustained ERLE collapse using delay 3600 (> 3200-tap tail) + inverted polarity against fast NLMS mock.
    room.delay_samples = 3600u;
    room.polarity = -1.0f;
    bool reset_seen = false;
    for ( uint32_t f = 0u; f < 80u; ++f )
    {
        room.generate_far_end_frame( ref, 5000.0f );
        room.synthesize_mic_frame( ref, mic, 0.0f );
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), kAudioFrameSamples, erle_cfg, st ).ok() );
        if ( st.reset_triggered )
        {
            reset_seen = true;
            break;
        }
    }
    CHECK( t, reset_seen && aec_st.reset_calls >= 1u );

    // Return delay inside filter tail (120 ms) -> filter reconverges cleanly.
    room.delay_samples = 1920u;
    for ( uint32_t f = 0u; f < 120u; ++f )
    {
        room.generate_far_end_frame( ref, 5000.0f );
        room.synthesize_mic_frame( ref, mic, 0.0f );
        CHECK( t, aec.cancel_monitored( mic.data(), ref.data(), clean.data(), kAudioFrameSamples, erle_cfg, st ).ok() );
    }
    CHECK( t, st.converged );
}

// Scenario 6: Producer A (Vocos) init mode passes cold-start, 2x volume jump, 20 dropped ref frames, barge-in <= 200 ms.
void test_scenario6_producer_a_vocos_path( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( true );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );
    CHECK( t, ctx.active && !ctx.s2s_rx_active && ctx.aec.initialized() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    int64_t now_ns = 5000000000LL;

    room.gain = 0.45f;
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 200u, 4800.0f, 0.0f, true, true ), 0u );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 25u, 0.0f, 0.0f, false, false ), 0u );

    room.gain = 0.90f;
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 160u, 4800.0f, 0.0f, true, true ), 0u );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 20u, 4800.0f, 0.0f, true, false ), 0u );

    const uint32_t detect_frame = run_barge_in_probe( ctx, cfg, room, now_ns, 4800.0f, 6500.0f, true );
    CHECK( t, detect_frame > 0u && detect_frame <= 20u );
    CHECK( t, ctx.barge_in.g_valid );
    CHECK_EQ( t, aec_st.reset_calls, 0u );
    shutdown_voice_s2s_context( ctx );
}

// Regression: brief <8-frame human burst must NOT inflate G on subsequent echo frames;
// silent-mic phantom AEC output (last_clean_rms > thresh, last_mic_rms < 500) must NOT self-trigger.
void test_human_burst_no_gain_inflation_and_phantom_clamp( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    room.gain = 0.50f;
    int64_t now_ns = 5500000000LL;

    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ), 0u );
    const float g_before_burst = ctx.barge_in.g_estimate;
    // 4-frame human burst (< n=8) followed by 30 echo-only frames must not inflate G.
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 4u, 5000.0f, 6000.0f, true, true ), 0u );
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 30u, 5000.0f, 0.0f, true, true ), 0u );
    CHECK( t, ctx.barge_in.g_estimate <= g_before_burst * 1.15f );

    // Phantom AEC output on quiet mic must never trigger barge-in.
    ctx.barge_in.last_ref_rms = 3000.0f;
    ctx.barge_in.last_mic_rms = 50.0f;
    ctx.barge_in.last_clean_rms = 3000.0f;
    ctx.last_erle.last_erle_db = 0.0f;
    for ( uint32_t f = 0u; f < 12u; ++f )
    {
        now_ns += kFrameStepNs;
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in, now_ns ) );
    }
    shutdown_voice_s2s_context( ctx );
}

// B2 + N5: AEC-unavailable suppression and BargeInEchoConfig validation.
void test_b2_n4_n5_aec_unavailable_and_validation( TestRun& t )
{
    VoiceS2sContext ctx {};
    ctx.active = true;
    ctx.barge_in.last_mic_rms = 5000.0f;
    ctx.barge_in.last_clean_rms = 5000.0f;
    // B2: uninitialized AEC suppresses barge-in during playback (0 self-interrupts).
    for ( uint32_t f = 0u; f < 20u; ++f )
    {
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, false, true, BargeInEchoConfig {}, 10000000LL ) );
    }
    CHECK( t, !ctx.barge_in.last_telemetry.valid );

    // N5: BargeInEchoConfig validation rejects invalid parameters.
    const BargeInEchoConfig good {};
    CHECK( t, is_valid_barge_in_echo_config( good ) );

    BargeInEchoConfig bad_nan = good;
    bad_nan.echo_ratio = std::numeric_limits<float>::quiet_NaN();
    CHECK( t, !is_valid_barge_in_echo_config( bad_nan ) );

    BargeInEchoConfig bad_bounds = good;
    bad_bounds.gain_min_ratio = 2.0f;
    bad_bounds.gain_max_ratio = 1.0f;
    CHECK( t, !is_valid_barge_in_echo_config( bad_bounds ) );

    BargeInEchoConfig bad_warmup = good;
    bad_warmup.warmup_frames = 0u;
    CHECK( t, !is_valid_barge_in_echo_config( bad_warmup ) );

    BargeInEchoConfig bad_alpha = good;
    bad_alpha.gain_energy_alpha = 0.0f;
    CHECK( t, !is_valid_barge_in_echo_config( bad_alpha ) );

    BargeInEchoConfig bad_rho = good;
    bad_rho.rho_echo_jump_thresh = 1.0f;
    CHECK( t, !is_valid_barge_in_echo_config( bad_rho ) );

    BargeInEchoConfig bad_consec = good;
    bad_consec.consec_frames = 0u;
    CHECK( t, !is_valid_barge_in_echo_config( bad_consec ) );

    BargeInEchoConfig bad_raw = good;
    bad_raw.raw_echo_ratio = 1.0f;
    CHECK( t, !is_valid_barge_in_echo_config( bad_raw ) );
}

// Entry 030 B2: single warn at speech start when AEC unavailable + handle_voice_vad_wake_event suppression.
void test_b2_warn_once_and_vad_wake_suppression( TestRun& t )
{
    VoiceS2sContext uninit_ctx {};
    uninit_ctx.active = false;
    std::ostringstream out;
    std::ostringstream err;
    const Log log( out, err, Log::Level::Warn );
    bool warned = false;
    for ( uint32_t f = 0u; f < 20u; ++f )
        note_speech_aec_unavailable_once( true, uninit_ctx, warned, log );
    CHECK( t, warned );
    const std::string first_err = err.str();
    const std::size_t first_pos = first_err.find( "AEC unavailable during speech" );
    CHECK( t, first_pos != std::string::npos );
    CHECK( t, first_err.find( "AEC unavailable during speech", first_pos + 1u ) == std::string::npos );

    // Resets when speaking ends and emits exactly one warn on the next utterance.
    note_speech_aec_unavailable_once( false, uninit_ctx, warned, log );
    CHECK( t, !warned );
    note_speech_aec_unavailable_once( true, uninit_ctx, warned, log );
    note_speech_aec_unavailable_once( true, uninit_ctx, warned, log );
    const std::string second_err = err.str();
    const std::size_t second_pos = second_err.find( "AEC unavailable during speech", first_pos + 1u );
    CHECK( t, second_pos != std::string::npos );
    CHECK( t, second_err.find( "AEC unavailable during speech", second_pos + 1u ) == std::string::npos );

    // handle_voice_vad_wake_event suppresses during speech and dispatches when silent.
    light_ai::platform::EventFd efd {};
    CHECK( t, efd.open() );
    CuriosityClient curio {};
    efd.signal();
    CHECK( t, !handle_voice_vad_wake_event( true, curio, efd, 10000000uLL ) );
    efd.signal();
    CHECK( t, handle_voice_vad_wake_event( false, curio, efd, 20000000uLL ) );
    efd.close();
}

// B3: sudden room change + polarity flip (before & after ERLE reset) and inter-phrase alignment shifts.
void test_b3_room_change_alignment_and_unconverged( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    VoiceDaemonConfig cfg = make_test_cfg( true );
    cfg.aec_erle.debounce_frames = 40u;
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 640u;
    room.gain = 0.60f;
    int64_t now_ns = 7000000000LL;
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ), 0u );
    CHECK( t, ctx.aec.converged() );
    CHECK( t, ctx.barge_in.g_valid );

    // Sudden room change + polarity flip: 0 self-barge-ins before and after ERLE auto-reset.
    room.delay_samples = 3600u;
    room.polarity = -1.0f;
    const uint32_t resets_before = aec_st.reset_calls;
    bool saw_g_invalidated = false;
    uint32_t false_hits = 0u;
    for ( uint32_t f = 0u; f < 100u; ++f )
    {
        now_ns += kFrameStepNs;
        if ( step_one_echo_frame( ctx, cfg, room, 5000.0f, 0.0f, true, true, now_ns ) )
            ++false_hits;
        if ( ctx.last_erle.reset_triggered )
            saw_g_invalidated = ( !ctx.barge_in.g_valid );
    }
    CHECK_EQ( t, false_hits, 0u );
    CHECK( t, aec_st.reset_calls > resets_before );
    CHECK( t, saw_g_invalidated );

    // Inter-phrase reference alignment shifts: 0 self-barge-ins.
    room.polarity = 1.0f;
    const std::array<std::size_t, 4u> shifts = { 1280u, 1920u, 640u, 2400u };
    for ( const std::size_t d : shifts )
    {
        room.delay_samples = d;
        CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 80u, 5000.0f, 0.0f, true, true ), 0u );
        CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 25u, 0.0f, 0.0f, false, false ), 0u );
    }
    shutdown_voice_s2s_context( ctx );
}

// B3 downward-EMA stability: low-ERLE frames must not decay G toward gain_min_ratio.
void test_b3_downward_ema_stability( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( true );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 640u;
    room.gain = 0.55f;
    int64_t now_ns = 8000000000LL;
    CHECK_EQ( t, run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ), 0u );
    CHECK( t, ctx.barge_in.g_valid );
    const float g_before = ctx.barge_in.g_estimate;

    ctx.barge_in.last_ref_rms = 3000.0f;
    ctx.barge_in.last_mic_rms = 1600.0f;
    ctx.barge_in.last_clean_rms = 1600.0f;
    ctx.last_erle.last_erle_db = 0.0f;
    for ( uint32_t f = 0u; f < 30u; ++f )
    {
        now_ns += kFrameStepNs;
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in, now_ns ) );
    }
    CHECK( t, ctx.barge_in.g_estimate >= 0.95f * g_before );
    shutdown_voice_s2s_context( ctx );
}

struct SpeechLikeStats
{
    int64_t now_ns = 9000000000LL;
    uint32_t active_frames = 0u;
    uint32_t false_hits = 0u;
    float min_g = 1e9f;
    float max_g = 0.0f;
    bool saw_armed = false;
};

void run_speech_like_syllable( VoiceS2sContext& ctx,
                               const VoiceDaemonConfig& cfg,
                               SyntheticRoom& room,
                               SpeechLikeStats& stats,
                               const uint32_t syl_count,
                               const uint32_t pause_count,
                               const float syl_amp )
{
    for ( uint32_t f = 0u; f < syl_count; ++f )
    {
        stats.now_ns += kFrameStepNs;
        ++stats.active_frames;
        if ( step_one_echo_frame( ctx, cfg, room, syl_amp, 0.0f, true, true, stats.now_ns ) )
            ++stats.false_hits;
        if ( ctx.barge_in.g_valid && stats.active_frames >= 300u )
        {
            stats.saw_armed = true;
            stats.min_g = std::min( stats.min_g, ctx.barge_in.g_estimate );
            stats.max_g = std::max( stats.max_g, ctx.barge_in.g_estimate );
        }
    }
    for ( uint32_t f = 0u; f < pause_count; ++f )
    {
        stats.now_ns += kFrameStepNs;
        if ( step_one_echo_frame( ctx, cfg, room, 0.0f, 0.0f, true, true, stats.now_ns ) )
            ++stats.false_hits;
    }
}

// Entry 028-B/C: Speech-like reference (80-250 ms syllables, 100-400 ms pauses, <=10 ms attack,
// >=20 dB dynamic range, 40/80/120 ms delays, ~6 dB ERLE via stronger speaker nonlinearity).
// Verifies 0 self-barge-ins and G strictly within [0.6 * G_true, 1.6 * G_true] after warmup.
void run_speech_like_delay_case( TestRun& t, const std::size_t delay_samples )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( true );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = delay_samples;
    room.gain = 0.48f;
    room.nl_scale = 3200.0f;
    room.nl_asym = 0.45f;
    room.noise_amp = 45.0f;

    // 10 syllables (80-250 ms) interleaved with pauses (100-400 ms), >= 20 dB dynamic range (1200..12000).
    constexpr std::array<uint32_t, 10u> syl_frames = { 18u, 9u, 24u, 12u, 20u, 8u, 25u, 15u, 10u, 22u };
    constexpr std::array<uint32_t, 10u> pause_frames = { 14u, 30u, 12u, 38u, 18u, 25u, 10u, 35u, 20u, 15u };
    constexpr std::array<float, 10u> syl_amps = { 12000.0f, 1200.0f, 8500.0f, 2400.0f, 11000.0f,
                                                  1500.0f,  9500.0f, 3200.0f, 12000.0f, 1800.0f };
    SpeechLikeStats stats {};
    for ( uint32_t rep = 0u; rep < 3u; ++rep )
    {
        for ( std::size_t s = 0u; s < syl_frames.size(); ++s )
            run_speech_like_syllable( ctx, cfg, room, stats, syl_frames[s], pause_frames[s], syl_amps[s] );
    }
    std::cout << "[INFO] speech_like delay_ms=" << ( delay_samples / 16u ) << " false_hits=" << stats.false_hits
              << " min_g=" << stats.min_g << " max_g=" << stats.max_g << " resets=" << aec_st.reset_calls << '\n';
    CHECK_EQ( t, stats.false_hits, 0u );
    CHECK( t, stats.saw_armed );
    CHECK( t, stats.min_g >= 0.6f * room.gain );
    CHECK( t, stats.max_g <= 1.6f * room.gain );
    shutdown_voice_s2s_context( ctx );
}

void test_entry028_speech_like_echo_and_gain_bounds( TestRun& t )
{
    run_speech_like_delay_case( t, 640u );   // 40 ms
    run_speech_like_delay_case( t, 1280u );  // 80 ms
    run_speech_like_delay_case( t, 1920u );  // 120 ms
}

// Entry 032: Converged AEC, human speaks over Aurora with mic <= 1.25 * G * ref_peak
// (instantaneous ERLE drops below min_verified_erle_db or far-end pauses while ref_peak is high).
// Must trigger barge-in <= 300 ms (fails on code 211), while unconverged low-ERLE stays suppressed.
void test_entry032_human_over_converged_aec_low_inst_erle( TestRun& t )
{
    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    SimNlmsAecState aec_st {};
    const SimNlmsAecCtx aec_ctx { &aec_st };
    const SpeexAecOps aec_ops = make_sim_aec_ops( aec_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    SyntheticRoom room {};
    room.delay_samples = 640u;
    room.gain = 0.50f;
    int64_t now_ns = 10000000000LL;
    static_cast<void>( run_echo_frames( ctx, cfg, room, now_ns, 310u, 5000.0f, 0.0f, true, true ) );
    CHECK( t, ctx.aec.converged() );
    CHECK( t, ctx.barge_in.g_valid );

    const float g_est = ctx.barge_in.g_estimate;
    ctx.barge_in.ref_rms_ring.fill( 3000.0f );
    ctx.barge_in.rms_ring_count = kBargeInRefPeakWindowFrames;
    const float expected_echo = g_est * 3000.0f;

    CHECK( t, ctx.barge_in.erle_ema_valid );
    CHECK( t, ctx.barge_in.erle_verified_ema_db >= cfg.barge_in.min_verified_erle_db );
    const float erle_ema_before = ctx.barge_in.erle_verified_ema_db;

    // Subcase 1: human speaks over quiet syllable (mic <= 1.25 * G * ref_peak, inst ERLE = 1.8 dB < 4.5 dB).
    ctx.barge_in.last_rho_valid = false;
    ctx.barge_in.rho_ema = 0.0f;
    uint32_t trigger_frame = 0u;
    for ( uint32_t f = 1u; f <= 30u; ++f )
    {
        now_ns += kFrameStepNs;
        ctx.barge_in.last_ref_rms = 1500.0f;
        ctx.barge_in.last_mic_rms = 1.10f * expected_echo;
        ctx.barge_in.last_clean_rms = 0.85f * expected_echo;
        ctx.last_erle.last_erle_db = 1.8f;
        ctx.last_erle.valid = true;
        if ( should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in, now_ns ) )
        {
            trigger_frame = f;
            break;
        }
    }
    std::cout << "[INFO] entry032_human_low_erle trigger_frame=" << trigger_frame
              << " latency_ms=" << ( trigger_frame * 10u ) << '\n';
    CHECK( t, trigger_frame > 0u && trigger_frame <= 30u );
    CHECK_EQ( t, ctx.barge_in.erle_verified_ema_db, erle_ema_before );

    // Subcase 2: human speaks during far-end pause while 300ms ref_peak is still high (erle.valid == false).
    ctx.barge_in.ref_rms_ring.fill( 3000.0f );
    ctx.barge_in.rms_ring_count = kBargeInRefPeakWindowFrames;
    uint32_t pause_trigger_frame = 0u;
    for ( uint32_t f = 1u; f <= 30u; ++f )
    {
        now_ns += kFrameStepNs;
        ctx.barge_in.last_ref_rms = 0.0f;
        ctx.barge_in.last_mic_rms = 0.85f * expected_echo;
        ctx.barge_in.last_clean_rms = 0.85f * expected_echo;
        ctx.last_erle.last_erle_db = 0.0f;
        ctx.last_erle.valid = false;
        if ( should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in, now_ns ) )
        {
            pause_trigger_frame = f;
            break;
        }
    }
    CHECK( t, pause_trigger_frame > 0u && pause_trigger_frame <= 30u );

    // Subcase 3: Opus BL-1 unconverged low-ERLE table (mic=1500, clean=1200, ERLE=1.94 dB, erle_ema_valid=false).
    ctx.barge_in.g_estimate = 0.50f;
    ctx.barge_in.erle_ema_valid = false;
    ctx.barge_in.erle_verified_ema_db = 0.0f;
    ctx.barge_in.consec_hits = 0u;
    ctx.barge_in.ref_rms_ring.fill( 3000.0f );
    ctx.barge_in.rms_ring_count = kBargeInRefPeakWindowFrames;
    for ( uint32_t f = 0u; f < 30u; ++f )
    {
        now_ns += kFrameStepNs;
        ctx.barge_in.last_ref_rms = 3000.0f;
        ctx.barge_in.last_mic_rms = 1500.0f;
        ctx.barge_in.last_clean_rms = 1200.0f;
        ctx.last_erle.last_erle_db = 1.94f;
        ctx.last_erle.valid = true;
        CHECK( t, !should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in, now_ns ) );
    }
    shutdown_voice_s2s_context( ctx );
}

// Optional real libspeexdsp.so.1 cold-start smoke test with p50/p99 per-frame timing (CoolPi RK3588).
void test_real_speexdsp_if_available( TestRun& t )
{
    SpeexAec probe {};
    if ( !probe.init_system( kSpeexAecFrameSamples, kDefaultAecFilterLen, kSpeexAecSampleRateHz ).ok() )
    {
        std::cout << "[SKIP] test_real_speexdsp_if_available: libspeexdsp.so.1 not available\n";
        return;
    }
    probe.shutdown();

    MockPlaybackDev dev {};
    const MockPlaybackCtx pb_ctx { &dev };
    const PlaybackPcmOps pb_ops = make_pb_ops( pb_ctx );
    std::ostringstream log_out;
    const Log log( log_out, log_out, Log::Level::Error );

    const VoiceDaemonConfig cfg = make_test_cfg( false );
    VoiceS2sContext ctx {};
    CHECK( t, init_voice_s2s_context( cfg, ctx, log, &pb_ops, nullptr ).ok() );
    CHECK( t, ctx.aec.initialized() );

    SyntheticRoom room {};
    room.delay_samples = 1280u;
    room.gain = 0.55f;
    int64_t now_ns = 6000000000LL;
    std::array<int64_t, 310u> frame_us {};
    uint32_t hits = 0u;
    for ( int64_t& elapsed_us : frame_us )
    {
        now_ns += kFrameStepNs;
        const auto t0 = std::chrono::steady_clock::now();
        if ( step_one_echo_frame( ctx, cfg, room, 5000.0f, 0.0f, true, true, now_ns ) )
            ++hits;
        const auto t1 = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>( t1 - t0 ).count();
    }
    CHECK_EQ( t, hits, 0u );
    CHECK( t, ctx.barge_in.g_valid );
    std::sort( frame_us.begin(), frame_us.end() );
    std::cout << "[INFO] test_real_speexdsp_if_available: frames=" << frame_us.size()
              << " p50_us=" << frame_us[frame_us.size() / 2u]
              << " p99_us=" << frame_us[( frame_us.size() * 99u ) / 100u]
              << " max_us=" << frame_us.back()
              << " g_est=" << ctx.barge_in.g_estimate << '\n';
    shutdown_voice_s2s_context( ctx );
}

}  // namespace

void test_voice_aec_barge_in( TestRun& t )
{
    test_scenario1_cold_start_five_phrases( t );
    test_scenario2_human_barge_in_latency( t );
    test_scenario3_volume_changes_2x( t );
    test_scenario4_dropped_ref_frames( t );
    test_scenario5_room_change_reset_and_reconverge( t );
    test_scenario6_producer_a_vocos_path( t );
    test_human_burst_no_gain_inflation_and_phantom_clamp( t );
    test_b2_n4_n5_aec_unavailable_and_validation( t );
    test_b2_warn_once_and_vad_wake_suppression( t );
    test_b3_room_change_alignment_and_unconverged( t );
    test_b3_downward_ema_stability( t );
    test_entry028_speech_like_echo_and_gain_bounds( t );
    test_entry032_human_over_converged_aec_low_inst_erle( t );
    test_real_speexdsp_if_available( t );
}
