// SPDX-License-Identifier: MIT
// tools/voice_scenarios_probe_lib.hpp
// Reusable 4-scenario unattended ALSA/AEC/barge-in hardware probe for light-ai-voice.
// Zero edits to production src/ or include/; reuses AlsaCapture, AlsaPlaybackSink, SpeexAec,
// VoiceProducerArbiter, and voice_daemon_helpers directly.

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "audio/alsa_capture.hpp"
#include "audio/alsa_playback.hpp"
#include "audio/speex_aec.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "core/audio_ring.hpp"
#include "core/log.hpp"
#include "core/status.hpp"
#include "core/stop_flag.hpp"

namespace light_ai::tools
{

constexpr uint32_t kProbeRate24kHz = 24000u;
constexpr uint32_t kProbeRate48kHz = 48000u;
constexpr std::size_t kProbeHop24k = 240u;          // 10 ms @ 24 kHz
constexpr uint32_t kProbeTickMs = 10u;              // 10 ms control tick
constexpr uint32_t kProbeBaselineMs = 500u;         // 500 ms silence noise-floor calibration
constexpr uint32_t kProbeMinPhraseMs = 200u;
constexpr uint32_t kProbeMaxPhraseMs = 5000u;
constexpr uint32_t kProbeMinPauseMs = 100u;
constexpr uint32_t kProbeMaxPauseMs = 5000u;
constexpr uint32_t kProbeMinStallMs = 50u;
constexpr uint32_t kProbeMaxStallMs = 500u;
constexpr uint32_t kProbeStallPrequeueMs = 450u;    // Fits inside 682 ms tx_24k_ring_
constexpr float kProbeDefaultAmplitude = 0.25f;
constexpr float kProbeMinRefRms = 400.0f;
constexpr float kProbeDefaultMinMicRms = 120.0f;
constexpr float kProbeDefaultMinMicRatio = 1.5f;
constexpr float kProbeDefaultLagTolSamples = 40.0f;
constexpr float kProbeMinStallFramesRatio = 0.70f;
constexpr float kProbeMinPhraseFramesRatio = 0.75f;
constexpr int64_t kProbeNsPerMs = 1000000LL;
constexpr int64_t kProbeNsPerSec = 1000000000LL;
constexpr float kProbeTwoPi = 6.28318530717958647692f;

struct VoiceProbeConfig
{
    std::string capture_device = "auto";
    std::string playback_device = "plughw:2,0";
    std::string proc_cards_path = "/proc/asound/cards";
    uint32_t phrase_ms = 600u;
    uint32_t pause_ms = 320u;
    uint32_t baseline_ms = kProbeBaselineMs;
    uint32_t scenario1_phrases = 10u;
    uint32_t scenario2_interrupted = 5u;
    uint32_t scenario2_full_after = 5u;
    uint32_t scenario3_stall_ms = 200u;
    uint32_t scenario3_prequeue_ms = kProbeStallPrequeueMs;
    float phrase_amplitude = kProbeDefaultAmplitude;
    float min_ref_rms = kProbeMinRefRms;
    float min_mic_rms = kProbeDefaultMinMicRms;
    float min_mic_ratio = kProbeDefaultMinMicRatio;
    float lag_target_samples = audio::kAecTargetLagSamples;
    float lag_tolerance_samples = kProbeDefaultLagTolSamples;
    bool check_mic_audibility = true;
    bool require_barge_in_armed = true;
    bool manual_feeder_step = false;
};

struct PhraseMetrics
{
    // Total hardware frames written by continuous feeder (active audio + silence pad);
    // paired with write_busy_or_err == 0 to guarantee queued audio actually entered tx_24k_ring_.
    uint64_t frames_written_48k = 0uLL;
    uint64_t write_busy_or_err = 0uLL;
    float peak_ref_rms = 0.0f;
    float peak_mic_rms = 0.0f;
    float mean_mic_rms = 0.0f;
    uint32_t mic_frames = 0u;
    bool interrupted = false;
    bool audible = false;
};

struct Scenario1Report
{
    std::vector<PhraseMetrics> phrases {};
    uint32_t audible_phrases = 0u;
    uint64_t write_busy_or_err = 0uLL;
    uint64_t write_err_delta = 0uLL;
    uint64_t partial_write_err_delta = 0uLL;
    uint64_t playback_xrun_delta = 0uLL;
    uint64_t delay_err_delta = 0uLL;
    uint64_t reopen_delta = 0uLL;
    bool passed = false;
};

struct Scenario2Report
{
    std::vector<PhraseMetrics> interrupted_phrases {};
    std::vector<PhraseMetrics> full_phrases {};
    uint32_t interrupted_count = 0u;
    uint32_t full_after_audible = 0u;
    uint64_t write_busy_or_err = 0uLL;
    uint64_t barge_in_count_delta = 0uLL;
    uint64_t aec_desync_delta = 0uLL;
    uint64_t write_err_delta = 0uLL;
    uint64_t partial_write_err_delta = 0uLL;
    uint64_t playback_xrun_delta = 0uLL;
    uint64_t delay_err_delta = 0uLL;
    uint64_t reopen_delta = 0uLL;
    bool passed = false;
};

struct Scenario3Report
{
    uint64_t stall_actual_ms = 0uLL;
    uint64_t frames_written_during_stall = 0uLL;
    uint64_t expected_min_stall_frames = 0uLL;
    uint64_t write_busy_or_err = 0uLL;
    uint64_t playback_xrun_delta = 0uLL;
    uint64_t write_err_delta = 0uLL;
    uint64_t partial_write_err_delta = 0uLL;
    uint64_t delay_err_delta = 0uLL;
    uint64_t reopen_delta = 0uLL;
    PhraseMetrics post_stall_phrase {};
    bool passed = false;
};

struct Scenario4Report
{
    uint64_t self_barge_in_count = 0uLL;
    uint64_t aec_frames_processed = 0uLL;
    uint64_t aec_frames_bypassed = 0uLL;
    uint64_t capture_loss_count = 0uLL;
    uint64_t total_resync_epoch = 0uLL;
    float steady_delay_est_samples = 0.0f;
    float final_delay_est_samples = 0.0f;
    float final_erle_db = 0.0f;
    float final_gain_estimate = 0.0f;
    bool barge_in_armed = false;
    bool steady_delay_est_valid = false;
    bool delay_est_valid = false;
    bool lag_within_tolerance = false;
    bool passed = false;
};

struct VoiceProbeReport
{
    std::string resolved_capture_device {};
    std::string playback_device {};
    float baseline_mic_rms = 0.0f;
    uint32_t baseline_mic_frames = 0u;
    Scenario1Report s1 {};
    Scenario2Report s2 {};
    Scenario3Report s3 {};
    Scenario4Report s4 {};
    bool aborted_by_signal = false;
    bool all_passed = false;
};

struct ProbeClockOps
{
    const void* ctx = nullptr;
    int64_t ( *now_ns )( const void* ctx ) = nullptr;
    void ( *sleep_ms )( const void* ctx, uint32_t ms ) = nullptr;
};

struct ProbeRuntime
{
    VoiceProbeConfig cfg {};
    audio::VoiceDaemonConfig dcfg {};
    audio::AlsaCapture capture {};
    audio::VoiceS2sContext s2s {};
    ProbeClockOps clock {};
    const Log* log = nullptr;
    const StopFlag* stop = nullptr;
    float baseline_mic_rms = 0.0f;
    uint64_t self_barge_in_count = 0uLL;
    uint32_t phrase_seq = 0u;
    bool manual_feeder = false;
};

struct SinkErrorSnap
{
    uint64_t write_err = 0uLL;
    uint64_t partial_write_err = 0uLL;
    uint64_t xrun = 0uLL;
    uint64_t delay_err = 0uLL;
    uint64_t reopen = 0uLL;
    uint64_t barge_in = 0uLL;
    uint64_t resync = 0uLL;
};

inline uint64_t delta_u64( const uint64_t after, const uint64_t before ) noexcept
{
    return ( after >= before ) ? ( after - before ) : 0uLL;
}

inline int64_t probe_system_now_ns( const void* const /*ctx*/ ) noexcept
{
    struct timespec ts {};
    if ( ::clock_gettime( CLOCK_MONOTONIC, &ts ) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 )
        return 0LL;
    return static_cast<int64_t>( ts.tv_sec ) * kProbeNsPerSec + static_cast<int64_t>( ts.tv_nsec );
}

inline void probe_system_sleep_ms( const void* const /*ctx*/, const uint32_t ms ) noexcept
{
    std::this_thread::sleep_for( std::chrono::milliseconds( ms ) );
}

inline int64_t probe_now_ns( const ProbeRuntime& rt ) noexcept
{
    if ( rt.clock.now_ns != nullptr )
        return rt.clock.now_ns( rt.clock.ctx );
    return probe_system_now_ns( nullptr );
}

inline void probe_sleep_ms( const ProbeRuntime& rt, const uint32_t ms ) noexcept
{
    if ( rt.clock.sleep_ms != nullptr )
    {
        rt.clock.sleep_ms( rt.clock.ctx, ms );
        return;
    }
    probe_system_sleep_ms( nullptr, ms );
}

inline Status validate_probe_config( const VoiceProbeConfig& cfg ) noexcept
{
    if ( cfg.capture_device.empty() || cfg.playback_device.empty() )
        return make_status( Errc::Invalid, "capture and playback devices must be non-empty" );
    if ( cfg.phrase_ms < kProbeMinPhraseMs || cfg.phrase_ms > kProbeMaxPhraseMs )
        return make_status( Errc::Invalid, "phrase_ms out of [200, 5000]" );
    if ( cfg.pause_ms < kProbeMinPauseMs || cfg.pause_ms > kProbeMaxPauseMs )
        return make_status( Errc::Invalid, "pause_ms out of [100, 5000]" );
    if ( cfg.scenario1_phrases == 0u || cfg.scenario2_interrupted == 0u || cfg.scenario2_full_after == 0u )
        return make_status( Errc::Invalid, "scenario phrase counts must be > 0" );
    if ( cfg.scenario3_stall_ms < kProbeMinStallMs || cfg.scenario3_stall_ms > kProbeMaxStallMs )
        return make_status( Errc::Invalid, "scenario3_stall_ms out of [50, 500]" );
    if ( cfg.scenario3_prequeue_ms < cfg.scenario3_stall_ms + 100u || cfg.scenario3_prequeue_ms > 600u )
        return make_status( Errc::Invalid, "scenario3_prequeue_ms must exceed stall+100 ms and fit 600 ms" );
    if ( !std::isfinite( cfg.phrase_amplitude ) || cfg.phrase_amplitude <= 0.0f || cfg.phrase_amplitude > 0.90f )
        return make_status( Errc::Invalid, "phrase_amplitude must be in (0, 0.90]" );
    if ( !std::isfinite( cfg.lag_tolerance_samples ) || cfg.lag_tolerance_samples <= 0.0f )
        return make_status( Errc::Invalid, "lag_tolerance_samples must be positive" );
    return {};
}

// Generates a deterministic broadband speech-like 24 kHz float phrase with 5 ms raised-cosine edges.
// Broadband excitation (band-limited PRNG + harmonic formants) lets Speex NLMS AEC converge cleanly.
inline void generate_probe_phrase_24k( float* const out,
                                       const std::size_t count,
                                       const uint32_t phrase_index,
                                       const float amplitude ) noexcept
{
    if ( out == nullptr || count == 0u )
        return;
    const std::size_t fade_len = std::min<std::size_t>( 120u, count / 4u );  // 5 ms @ 24 kHz
    const float base_hz = 180.0f + static_cast<float>( ( phrase_index % 5u ) * 35u );
    uint32_t rng = 0x9E3779B9u ^ ( ( phrase_index + 1u ) * 0x85EBCA6Bu );
    float lp_state = 0.0f;

    for ( std::size_t i = 0u; i < count; ++i )
    {
        rng ^= rng << 13u;
        rng ^= rng >> 17u;
        rng ^= rng << 5u;
        const float white = ( static_cast<float>( rng & 0xFFFFu ) / 32767.5f ) - 1.0f;
        lp_state = 0.72f * lp_state + 0.28f * white;

        const float t = static_cast<float>( i ) / static_cast<float>( kProbeRate24kHz );
        const float f1 = std::sin( kProbeTwoPi * base_hz * t );
        const float f2 = 0.50f * std::sin( kProbeTwoPi * ( base_hz * 2.3f ) * t );
        const float f3 = 0.25f * std::sin( kProbeTwoPi * ( base_hz * 4.1f ) * t );
        const float env_mod = 0.70f + 0.30f * std::sin( kProbeTwoPi * 4.5f * t );

        float edge = 1.0f;
        if ( fade_len > 0u && i < fade_len )
        {
            const float u = static_cast<float>( i ) / static_cast<float>( fade_len );
            edge = 0.5f * ( 1.0f - std::cos( 3.14159265f * u ) );
        }
        if ( fade_len > 0u && i >= count - fade_len )
        {
            const float u = static_cast<float>( count - 1u - i ) / static_cast<float>( fade_len );
            edge = std::min( edge, 0.5f * ( 1.0f - std::cos( 3.14159265f * u ) ) );
        }

        const float raw = ( 0.45f * ( f1 + f2 + f3 ) + 0.55f * lp_state ) * env_mod * edge * amplitude;
        out[i] = std::clamp( raw, -0.95f, 0.95f );
    }
}

inline SinkErrorSnap take_sink_snap( const audio::VoiceS2sContext& s2s ) noexcept
{
    SinkErrorSnap snap {};
    snap.write_err = s2s.sink.write_error_count();
    snap.partial_write_err = s2s.sink.partial_write_error_count();
    snap.xrun = s2s.sink.xrun_count();
    snap.delay_err = s2s.sink.delay_error_count();
    snap.reopen = s2s.sink.reopen_epoch();
    snap.barge_in = s2s.sink.barge_in_count();
    snap.resync = s2s.aec_sync.resync_epoch;
    return snap;
}

inline bool is_phrase_audible( const VoiceProbeConfig& cfg,
                               const float baseline_mic_rms,
                               const uint64_t expected_min_frames_48k,
                               const PhraseMetrics& m ) noexcept
{
    if ( m.write_busy_or_err > 0uLL )
        return false;
    if ( m.frames_written_48k < expected_min_frames_48k )
        return false;
    if ( m.peak_ref_rms < cfg.min_ref_rms )
        return false;
    if ( !cfg.check_mic_audibility )
        return true;
    const float peak_thresh = std::max( cfg.min_mic_rms, baseline_mic_rms * cfg.min_mic_ratio );
    const float mean_thresh = std::max( cfg.min_mic_rms * 0.5f, baseline_mic_rms * 1.25f );
    return m.mic_frames > 0u && m.peak_mic_rms >= peak_thresh && m.mean_mic_rms >= mean_thresh;
}

inline void record_arbiter_status( const ProbeRuntime& rt,
                                   const Status& st,
                                   const char* const op_name,
                                   uint64_t& err_count ) noexcept
{
    if ( st.ok() )
        return;
    ++err_count;
    if ( rt.log != nullptr )
        rt.log->warn() << "voice_scenarios_probe: " << op_name << " failed: " << st << '\n';
}

inline void drain_probe_capture_tick( ProbeRuntime& rt,
                                      const bool speaking,
                                      PhraseMetrics* const phrase_out,
                                      double* const baseline_sum_out,
                                      uint32_t* const baseline_cnt_out ) noexcept
{
    audio::AudioFrame frame {};
    for ( std::size_t n = 0u; n < audio::kMaxCaptureDrainPerTick && rt.capture.pop_frame( frame ); ++n )
    {
        const float raw_mic_rms = audio::compute_rms_i16( frame.pcm.data(), audio::kAudioFrameSamples );
        bool clean_vad = false;
        const bool aec_ok = audio::process_voice_aec_frame( rt.s2s, rt.dcfg, frame, clean_vad, speaking, rt.log );
        const int64_t now_ns = probe_now_ns( rt );
        const bool triggered = audio::should_trigger_post_aec_barge_in(
            rt.s2s, speaking, aec_ok, clean_vad, rt.dcfg.barge_in, now_ns );
        if ( triggered )
        {
            ++rt.self_barge_in_count;
            if ( rt.log != nullptr )
            {
                rt.log->warn() << "voice_scenarios_probe: unexpected self_barge_in #" << rt.self_barge_in_count
                               << " residual_rms=" << rt.s2s.barge_in.last_telemetry.residual_rms
                               << " expected_echo=" << rt.s2s.barge_in.last_telemetry.expected_echo_rms << '\n';
            }
        }
        if ( phrase_out != nullptr )
        {
            phrase_out->peak_ref_rms = std::max( phrase_out->peak_ref_rms, rt.s2s.barge_in.last_ref_rms );
            phrase_out->peak_mic_rms = std::max( phrase_out->peak_mic_rms, raw_mic_rms );
            phrase_out->mean_mic_rms += raw_mic_rms;
            ++phrase_out->mic_frames;
        }
        if ( baseline_sum_out != nullptr && baseline_cnt_out != nullptr )
        {
            *baseline_sum_out += static_cast<double>( raw_mic_rms );
            ++( *baseline_cnt_out );
        }
    }
}

inline void step_probe_idle_window( ProbeRuntime& rt,
                                    const uint32_t duration_ms,
                                    double* const baseline_sum_out = nullptr,
                                    uint32_t* const baseline_cnt_out = nullptr ) noexcept
{
    const audio::CoreIpcVoiceTickState idle_ipc {};
    const uint32_t ticks = std::max<uint32_t>( 1u, duration_ms / kProbeTickMs );
    for ( uint32_t t = 0u; t < ticks && !rt.stop->requested(); ++t )
    {
        if ( rt.manual_feeder )
            static_cast<void>( rt.s2s.sink.step_continuous_feeder_once() );
        audio::sync_voice_arbiter_policy( rt.s2s, idle_ipc, false, probe_now_ns( rt ), *rt.log );
        drain_probe_capture_tick( rt, false, nullptr, baseline_sum_out, baseline_cnt_out );
        probe_sleep_ms( rt, kProbeTickMs );
    }
}

inline PhraseMetrics run_single_phrase( ProbeRuntime& rt,
                                        const uint32_t duration_ms,
                                        const bool interrupt_mid_phrase )
{
    PhraseMetrics m {};
    m.interrupted = interrupt_mid_phrase;
    const uint32_t total_ticks = std::max<uint32_t>( 1u, duration_ms / kProbeTickMs );
    const uint32_t cut_tick = interrupt_mid_phrase ? std::max<uint32_t>( 1u, total_ticks / 2u ) : total_ticks;
    const std::size_t total_samples = static_cast<std::size_t>( total_ticks ) * kProbeHop24k;
    std::vector<float> pcm( total_samples, 0.0f );
    generate_probe_phrase_24k( pcm.data(), total_samples, rt.phrase_seq++, rt.cfg.phrase_amplitude );

    const audio::CoreIpcVoiceTickState idle_ipc {};
    const uint64_t f0 = rt.s2s.sink.frames_written_48k();
    for ( uint32_t t = 0u; t < cut_tick && !rt.stop->requested(); ++t )
    {
        const int64_t now_ns = probe_now_ns( rt );
        audio::sync_voice_arbiter_policy( rt.s2s, idle_ipc, false, now_ns, *rt.log );
        const float* const chunk = pcm.data() + static_cast<std::size_t>( t ) * kProbeHop24k;
        const Status wst = rt.s2s.arbiter.write_producer_a( chunk, kProbeHop24k, now_ns );
        record_arbiter_status( rt, wst, "write_producer_a", m.write_busy_or_err );
        if ( rt.manual_feeder )
            static_cast<void>( rt.s2s.sink.step_continuous_feeder_once() );
        drain_probe_capture_tick( rt, true, &m, nullptr, nullptr );
        probe_sleep_ms( rt, kProbeTickMs );
    }

    if ( interrupt_mid_phrase )
    {
        audio::abort_s2s_on_barge_in( rt.s2s, probe_now_ns( rt ) );
    }
    else
    {
        const Status fst = rt.s2s.arbiter.finish_producer_a( probe_now_ns( rt ) );
        record_arbiter_status( rt, fst, "finish_producer_a", m.write_busy_or_err );
    }

    m.frames_written_48k = delta_u64( rt.s2s.sink.frames_written_48k(), f0 );
    if ( m.mic_frames > 0u )
        m.mean_mic_rms /= static_cast<float>( m.mic_frames );
    const uint64_t active_ms = static_cast<uint64_t>( cut_tick ) * kProbeTickMs;
    const uint64_t min_frames = static_cast<uint64_t>(
        static_cast<double>( active_ms ) * 48.0 * static_cast<double>( kProbeMinPhraseFramesRatio ) );
    m.audible = is_phrase_audible( rt.cfg, rt.baseline_mic_rms, min_frames, m );
    return m;
}

inline void run_scenario_1( ProbeRuntime& rt, Scenario1Report& out )
{
    const SinkErrorSnap s0 = take_sink_snap( rt.s2s );
    out.phrases.reserve( rt.cfg.scenario1_phrases );
    for ( uint32_t i = 0u; i < rt.cfg.scenario1_phrases && !rt.stop->requested(); ++i )
    {
        const PhraseMetrics m = run_single_phrase( rt, rt.cfg.phrase_ms, false );
        if ( m.audible )
            ++out.audible_phrases;
        out.write_busy_or_err += m.write_busy_or_err;
        out.phrases.push_back( m );
        step_probe_idle_window( rt, rt.cfg.pause_ms );
    }
    const SinkErrorSnap s1 = take_sink_snap( rt.s2s );
    out.write_err_delta = delta_u64( s1.write_err, s0.write_err );
    out.partial_write_err_delta = delta_u64( s1.partial_write_err, s0.partial_write_err );
    out.playback_xrun_delta = delta_u64( s1.xrun, s0.xrun );
    out.delay_err_delta = delta_u64( s1.delay_err, s0.delay_err );
    out.reopen_delta = delta_u64( s1.reopen, s0.reopen );
}

inline void run_scenario_2( ProbeRuntime& rt, Scenario2Report& out )
{
    const SinkErrorSnap s0 = take_sink_snap( rt.s2s );
    const uint32_t cooldown_pause = std::max<uint32_t>( rt.cfg.pause_ms, 340u );
    out.interrupted_phrases.reserve( rt.cfg.scenario2_interrupted );
    for ( uint32_t i = 0u; i < rt.cfg.scenario2_interrupted && !rt.stop->requested(); ++i )
    {
        const PhraseMetrics m = run_single_phrase( rt, rt.cfg.phrase_ms, true );
        ++out.interrupted_count;
        out.write_busy_or_err += m.write_busy_or_err;
        out.interrupted_phrases.push_back( m );
        step_probe_idle_window( rt, cooldown_pause );
    }
    out.full_phrases.reserve( rt.cfg.scenario2_full_after );
    for ( uint32_t i = 0u; i < rt.cfg.scenario2_full_after && !rt.stop->requested(); ++i )
    {
        const PhraseMetrics m = run_single_phrase( rt, rt.cfg.phrase_ms, false );
        if ( m.audible )
            ++out.full_after_audible;
        out.write_busy_or_err += m.write_busy_or_err;
        out.full_phrases.push_back( m );
        step_probe_idle_window( rt, rt.cfg.pause_ms );
    }
    const SinkErrorSnap s1 = take_sink_snap( rt.s2s );
    out.barge_in_count_delta = delta_u64( s1.barge_in, s0.barge_in );
    out.aec_desync_delta = delta_u64( s1.resync, s0.resync );
    out.write_err_delta = delta_u64( s1.write_err, s0.write_err );
    out.partial_write_err_delta = delta_u64( s1.partial_write_err, s0.partial_write_err );
    out.playback_xrun_delta = delta_u64( s1.xrun, s0.xrun );
    out.delay_err_delta = delta_u64( s1.delay_err, s0.delay_err );
    out.reopen_delta = delta_u64( s1.reopen, s0.reopen );
}

inline void run_scenario_3( ProbeRuntime& rt, Scenario3Report& out )
{
    const SinkErrorSnap s0 = take_sink_snap( rt.s2s );
    const uint32_t pre_ticks = std::max<uint32_t>( 1u, rt.cfg.scenario3_prequeue_ms / kProbeTickMs );
    const std::size_t pre_samples = static_cast<std::size_t>( pre_ticks ) * kProbeHop24k;
    std::vector<float> pcm( pre_samples, 0.0f );
    generate_probe_phrase_24k( pcm.data(), pre_samples, rt.phrase_seq++, rt.cfg.phrase_amplitude );

    const audio::CoreIpcVoiceTickState idle_ipc {};
    const int64_t t_pre = probe_now_ns( rt );
    audio::sync_voice_arbiter_policy( rt.s2s, idle_ipc, false, t_pre, *rt.log );
    for ( uint32_t t = 0u; t < pre_ticks; ++t )
    {
        const float* const chunk = pcm.data() + static_cast<std::size_t>( t ) * kProbeHop24k;
        const Status wst = rt.s2s.arbiter.write_producer_a( chunk, kProbeHop24k, t_pre );
        record_arbiter_status( rt, wst, "s3_prequeue_write", out.write_busy_or_err );
    }

    const uint64_t f_before = rt.s2s.sink.frames_written_48k();
    const int64_t t0 = probe_now_ns( rt );
    if ( rt.manual_feeder )
    {
        const uint32_t stall_ticks = std::max<uint32_t>( 1u, rt.cfg.scenario3_stall_ms / kProbeTickMs );
        for ( uint32_t t = 0u; t < stall_ticks; ++t )
            static_cast<void>( rt.s2s.sink.step_continuous_feeder_once() );
    }
    probe_sleep_ms( rt, rt.cfg.scenario3_stall_ms );
    const int64_t t1 = probe_now_ns( rt );
    const uint64_t f_after = rt.s2s.sink.frames_written_48k();
    const Status fst = rt.s2s.arbiter.finish_producer_a( t1 );
    record_arbiter_status( rt, fst, "s3_finish_producer_a", out.write_busy_or_err );

    out.stall_actual_ms = ( t1 > t0 ) ? static_cast<uint64_t>( ( t1 - t0 ) / kProbeNsPerMs ) : 0uLL;
    out.frames_written_during_stall = delta_u64( f_after, f_before );
    out.expected_min_stall_frames = static_cast<uint64_t>(
        static_cast<double>( rt.cfg.scenario3_stall_ms ) * 48.0 * static_cast<double>( kProbeMinStallFramesRatio ) );

    const uint32_t rem_ms = ( rt.cfg.scenario3_prequeue_ms > rt.cfg.scenario3_stall_ms )
                                ? ( rt.cfg.scenario3_prequeue_ms - rt.cfg.scenario3_stall_ms )
                                : 0u;
    step_probe_idle_window( rt, std::max<uint32_t>( rt.cfg.pause_ms, rem_ms + 100u ) );
    out.post_stall_phrase = run_single_phrase( rt, rt.cfg.phrase_ms, false );
    out.write_busy_or_err += out.post_stall_phrase.write_busy_or_err;
    step_probe_idle_window( rt, rt.cfg.pause_ms );

    const SinkErrorSnap s1 = take_sink_snap( rt.s2s );
    out.playback_xrun_delta = delta_u64( s1.xrun, s0.xrun );
    out.write_err_delta = delta_u64( s1.write_err, s0.write_err );
    out.partial_write_err_delta = delta_u64( s1.partial_write_err, s0.partial_write_err );
    out.delay_err_delta = delta_u64( s1.delay_err, s0.delay_err );
    out.reopen_delta = delta_u64( s1.reopen, s0.reopen );
}

inline void evaluate_probe_verdicts( const VoiceProbeConfig& cfg, VoiceProbeReport& report ) noexcept
{
    report.s1.passed = ( report.s1.audible_phrases == cfg.scenario1_phrases ) &&
                       ( report.s1.write_busy_or_err == 0uLL ) &&
                       ( report.s1.write_err_delta == 0uLL ) &&
                       ( report.s1.partial_write_err_delta == 0uLL ) &&
                       ( report.s1.playback_xrun_delta == 0uLL ) &&
                       ( report.s1.delay_err_delta == 0uLL ) &&
                       ( report.s1.reopen_delta == 0uLL );

    report.s2.passed = ( report.s2.interrupted_count == cfg.scenario2_interrupted ) &&
                       ( report.s2.barge_in_count_delta == cfg.scenario2_interrupted ) &&
                       ( report.s2.full_after_audible == cfg.scenario2_full_after ) &&
                       ( report.s2.write_busy_or_err == 0uLL ) &&
                       ( report.s2.aec_desync_delta == 0uLL ) &&
                       ( report.s2.write_err_delta == 0uLL ) &&
                       ( report.s2.partial_write_err_delta == 0uLL ) &&
                       ( report.s2.playback_xrun_delta == 0uLL ) &&
                       ( report.s2.delay_err_delta == 0uLL ) &&
                       ( report.s2.reopen_delta == 0uLL );

    report.s3.passed = ( report.s3.stall_actual_ms + 5uLL >= cfg.scenario3_stall_ms ) &&
                       ( report.s3.frames_written_during_stall >= report.s3.expected_min_stall_frames ) &&
                       ( report.s3.write_busy_or_err == 0uLL ) &&
                       ( report.s3.playback_xrun_delta == 0uLL ) &&
                       ( report.s3.write_err_delta == 0uLL ) &&
                       ( report.s3.partial_write_err_delta == 0uLL ) &&
                       ( report.s3.delay_err_delta == 0uLL ) &&
                       ( report.s3.reopen_delta == 0uLL ) &&
                       report.s3.post_stall_phrase.audible;

    const bool lag_valid = report.s4.steady_delay_est_valid || report.s4.delay_est_valid;
    const float lag_sample =
        report.s4.steady_delay_est_valid ? report.s4.steady_delay_est_samples : report.s4.final_delay_est_samples;
    const float lag_err = std::fabs( lag_sample - cfg.lag_target_samples );
    report.s4.lag_within_tolerance = lag_valid && ( lag_err <= cfg.lag_tolerance_samples );
    const bool armed_ok = !cfg.require_barge_in_armed || report.s4.barge_in_armed;
    report.s4.passed = ( report.s4.self_barge_in_count == 0uLL ) && armed_ok && report.s4.lag_within_tolerance;

    report.all_passed = !report.aborted_by_signal && report.s1.passed && report.s2.passed &&
                        report.s3.passed && report.s4.passed;
}

inline Status init_probe_runtime( const VoiceProbeConfig& cfg,
                                  const Log& log,
                                  const StopFlag& stop,
                                  ProbeRuntime& rt,
                                  const audio::PcmOps* const cap_ops,
                                  const audio::PlaybackPcmOps* const pb_ops,
                                  const audio::SpeexAecOps* const aec_ops,
                                  const ProbeClockOps* const clock_ops )
{
    rt.cfg = cfg;
    rt.log = &log;
    rt.stop = &stop;
    rt.manual_feeder = cfg.manual_feeder_step;
    if ( clock_ops != nullptr )
        rt.clock = *clock_ops;

    rt.dcfg.alsa.device_name = cfg.capture_device;
    rt.dcfg.alsa.proc_cards_path = cfg.proc_cards_path;
    rt.dcfg.playback.device = cfg.playback_device;
    rt.dcfg.playback.continuous_stream = true;
    rt.dcfg.playback.manual_feeder_step = cfg.manual_feeder_step;
    rt.dcfg.enable_companion_s2s = false;
    rt.dcfg.latent_bank_path = "probe";  // Activates Producer A playback + AEC without binding UDP port
    rt.dcfg.enable_aec = true;

    const Status cst = rt.capture.start( rt.dcfg.alsa, &log, nullptr, cap_ops, &stop );
    if ( !cst.ok() )
        return cst;

    const Status sst = audio::init_voice_s2s_context( rt.dcfg, rt.s2s, log, pb_ops, aec_ops );
    if ( !sst.ok() )
    {
        rt.capture.stop();
        return sst;
    }
    if ( !rt.s2s.aec.initialized() )
    {
        audio::shutdown_voice_s2s_context( rt.s2s );
        rt.capture.stop();
        return make_status( Errc::Failed, "Speex AEC failed to initialize; refusing vacuous probe" );
    }
    return {};
}

inline void populate_scenario4_report( const ProbeRuntime& rt, VoiceProbeReport& report ) noexcept
{
    report.s4.self_barge_in_count = rt.self_barge_in_count;
    report.s4.aec_frames_processed = rt.s2s.aec_frames_processed;
    report.s4.aec_frames_bypassed = rt.s2s.aec_frames_bypassed;
    report.s4.capture_loss_count = rt.s2s.aec_sync.capture_loss_count;
    report.s4.total_resync_epoch = rt.s2s.aec_sync.resync_epoch;
    report.s4.final_delay_est_samples = rt.s2s.aec_sync.delay_est_samples;
    report.s4.delay_est_valid = rt.s2s.aec_sync.delay_est_valid;
    report.s4.barge_in_armed = rt.s2s.barge_in.g_valid;
    report.s4.final_erle_db = rt.s2s.barge_in.erle_verified_ema_db;
    report.s4.final_gain_estimate = rt.s2s.barge_in.g_estimate;
}

inline Status run_voice_scenarios_probe( const VoiceProbeConfig& cfg,
                                         const Log& log,
                                         const StopFlag& stop,
                                         VoiceProbeReport& report,
                                         const audio::PcmOps* const cap_ops = nullptr,
                                         const audio::PlaybackPcmOps* const pb_ops = nullptr,
                                         const audio::SpeexAecOps* const aec_ops = nullptr,
                                         const ProbeClockOps* const clock_ops = nullptr )
{
    const Status vst = validate_probe_config( cfg );
    if ( !vst.ok() )
        return vst;

    ProbeRuntime rt {};
    const Status ist = init_probe_runtime( cfg, log, stop, rt, cap_ops, pb_ops, aec_ops, clock_ops );
    if ( !ist.ok() )
        return ist;

    VoiceProbeReport tmp {};
    tmp.playback_device = cfg.playback_device;
    tmp.resolved_capture_device = rt.capture.resolved_device();

    double base_sum = 0.0;
    uint32_t base_cnt = 0u;
    step_probe_idle_window( rt, cfg.baseline_ms, &base_sum, &base_cnt );
    rt.baseline_mic_rms = ( base_cnt > 0u ) ? static_cast<float>( base_sum / static_cast<double>( base_cnt ) ) : 0.0f;
    tmp.baseline_mic_rms = rt.baseline_mic_rms;
    tmp.baseline_mic_frames = base_cnt;

    if ( !stop.requested() )
        run_scenario_1( rt, tmp.s1 );
    if ( !stop.requested() )
        run_scenario_2( rt, tmp.s2 );
    tmp.s4.steady_delay_est_samples = rt.s2s.aec_sync.delay_est_samples;
    tmp.s4.steady_delay_est_valid = rt.s2s.aec_sync.delay_est_valid;
    if ( !stop.requested() )
        run_scenario_3( rt, tmp.s3 );

    tmp.aborted_by_signal = stop.requested();
    populate_scenario4_report( rt, tmp );

    audio::shutdown_voice_s2s_context( rt.s2s );
    rt.capture.stop();

    evaluate_probe_verdicts( cfg, tmp );
    report = std::move( tmp );
    return {};
}

}  // namespace light_ai::tools
