// SPDX-License-Identifier: MIT
// src/audio/voice_daemon_helpers.cpp
// SDK-free helpers for KWS wake threshold/debounce (Audit C-05) and Companion S2S wiring (Audit C-03).

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>

#include "audio/voice_daemon_helpers.hpp"
#include "core/fp16.hpp"
#include "core/ipc_contracts.hpp"
#include "platform/unique_fd.hpp"

namespace light_ai::audio
{

namespace
{

constexpr std::size_t kMaxFloatTextBytes = 63u;
constexpr std::size_t kCompanionS2sKeyHexChars = kCompanionS2sKeyBytes * 2u;
constexpr std::size_t kMaxS2sKeyFileBytes = 256u;
constexpr unsigned int kS2sKeyDisallowedModeMask = 07177u;
constexpr uint32_t kS2sKeyMaxEintrRetries = 64u;
constexpr std::size_t kMaxIpv4TextBytes = 15u;

void reset_barge_in_utterance_state( EchoRatioBargeInState& st ) noexcept
{
    st.ref_rms_ring.fill( 0.0f );
    st.rms_ring_head = 0u;
    st.rms_ring_count = 0u;
    st.consec_hits = 0u;
    st.last_mic_rms = 0.0f;
    st.last_ref_rms = 0.0f;
    st.last_clean_rms = 0.0f;
    st.last_clean_yhat_rho = 0.0f;
    st.rho_ema = 0.0f;
    st.last_rho_valid = false;
    st.speech_start_ns = 0LL;
    st.last_telemetry = {};
}

void reset_barge_in_gain_state( EchoRatioBargeInState& st ) noexcept
{
    st.mic_energy_ema = 0.0f;
    st.ref_energy_ema = 0.0f;
    st.active_ref_frames = 0u;
    st.consec_hits = 0u;
    st.g_estimate = 0.0f;
    st.last_clean_yhat_rho = 0.0f;
    st.rho_ema = 0.0f;
    st.erle_verified_ema_db = 0.0f;
    st.erle_ema_valid = false;
    st.last_rho_valid = false;
    st.g_valid = false;
}

void clear_barge_in_resync_transient_state( EchoRatioBargeInState& st ) noexcept
{
    st.consec_hits = 0u;
    st.last_clean_yhat_rho = 0.0f;
    st.rho_ema = 0.0f;
    st.erle_verified_ema_db = 0.0f;
    st.erle_ema_valid = false;
    st.last_rho_valid = false;
}

void ref_stage_push_frame( AecRefSampleFifo& fifo, const AudioFrame& frame ) noexcept
{
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        const std::size_t tail = ( fifo.head + fifo.count ) % kAecRefStageCapSamples;
        fifo.buf[tail] = frame.pcm[i];
        ++fifo.count;
    }
}

bool ref_stage_peek_all_zero( const AecRefSampleFifo& fifo, const std::size_t count ) noexcept
{
    for ( std::size_t i = 0u; i < count; ++i )
    {
        if ( fifo.buf[( fifo.head + i ) % kAecRefStageCapSamples] != 0 )
            return false;
    }
    return true;
}

void ref_stage_drop_n( AecRefSampleFifo& fifo, const std::size_t count ) noexcept
{
    const std::size_t n = std::min( count, fifo.count );
    fifo.head = ( fifo.head + n ) % kAecRefStageCapSamples;
    fifo.count -= n;
}

void ref_stage_prepend_zeros( AecRefSampleFifo& fifo, const std::size_t count ) noexcept
{
    const std::size_t room = kAecRefStageCapSamples - fifo.count;
    const std::size_t n = std::min( count, room );
    for ( std::size_t i = 0u; i < n; ++i )
    {
        fifo.head = ( fifo.head + kAecRefStageCapSamples - 1u ) % kAecRefStageCapSamples;
        fifo.buf[fifo.head] = 0;
        ++fifo.count;
    }
}

void ref_stage_pop_n( AecRefSampleFifo& fifo, int16_t* const dst, const std::size_t count ) noexcept
{
    for ( std::size_t i = 0u; i < count; ++i )
    {
        dst[i] = fifo.buf[fifo.head];
        fifo.head = ( fifo.head + 1u ) % kAecRefStageCapSamples;
        --fifo.count;
    }
}

void resync_voice_aec( VoiceS2sContext& ctx, const uint64_t pb_reopen_epoch ) noexcept
{
    ++ctx.aec_sync.resync_epoch;
    ctx.aec.reset();
    clear_barge_in_resync_transient_state( ctx.barge_in );
    ctx.aec_sync.ref_stage = AecRefSampleFifo {};
    ctx.aec_sync.delay_est_valid = false;
    ctx.aec_sync.initial_align_pending = true;
    ctx.aec_sync.delay_est_samples = 0.0f;
    ctx.aec_sync.consec_zero_ref_frames = 0u;
    ctx.aec_sync.initial_align_clamped_retries = 0u;
    uint64_t trimmed = 0uLL;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
        AudioFrame discard {};
        const int target_pre_pop =
            static_cast<int>( ctx.sink.is_continuous() ? ( kAecTargetRefQueueFrames + 1u ) : kAecTargetRefQueueFrames );
        while ( ctx.aec_ref_ring.size() > target_pre_pop && ctx.aec_ref_ring.pop( discard ) )
            ++trimmed;
        if ( ctx.sink.is_continuous() )
        {
            AudioFrame zero_ref {};
            zero_ref.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
            while ( ctx.aec_ref_ring.size() < target_pre_pop )
            {
                zero_ref.seq = ctx.aec_ref_ring.pushed_count();
                ctx.aec_ref_ring.push_overwrite( zero_ref );
            }
        }
    }
    ctx.aec_ref_dropped_slip += trimmed;
    if ( pb_reopen_epoch != 0uLL )
        ctx.aec_sync.last_pb_reopen_epoch = pb_reopen_epoch;
}

void update_aec_subframe_lag( VoiceS2sContext& ctx,
                              const AudioFrame& frame,
                              const PlaybackTimingSnapshot& pb_snap,
                              const std::size_t ring_frames ) noexcept
{
    if ( pb_snap.last_writei_ns <= 0LL || frame.timestamp_ns <= 0LL )
        return;
    // B4: Never update lag or trigger one-shot align while hardware delay is invalid (< 0) in continuous mode.
    if ( pb_snap.continuous && pb_snap.delay_frames_48k < 0LL )
        return;
    const int64_t dt_ns = frame.timestamp_ns - pb_snap.last_writei_ns;
    if ( dt_ns < -kAecMaxTimeDeltaNs || dt_ns > kAecMaxTimeDeltaNs )
        return;
    // Entry 111 B2 + NB2 + B3: in continuous mode, hold initial align on stale/lead backlog mic frames until
    // fresh, unless the bounded stale-bypass escape hatch has released the gate.
    if ( pb_snap.continuous && ctx.aec_sync.initial_align_pending &&
         !ctx.aec_sync.stale_post_resync_gate_released &&
         ( dt_ns < -kAecMaxInitialAlignStaleNs || dt_ns > kAecMaxInitialAlignStaleNs ) )
    {
        return;
    }
    // Sub-frame lag estimate (16 kHz samples, 1 sample = 62500 ns):
    //   raw_lag_samples = Q_16k + (frame.timestamp_ns - pb_snap.last_writei_ns) / 62500.0 - pb_delay_16k
    // Q_16k + dt_16k is continuous across 10 ms frame boundaries (+160 push cancels -160 dt jump).
    // Smoothed with EMA (alpha = kAecLagEmaAlpha) to suppress OS scheduler jitter.
    const double q_16k = static_cast<double>( ( ring_frames * kAudioFrameSamples ) + ctx.aec_sync.ref_stage.count ) -
                         static_cast<double>( kAudioFrameSamples );
    const double dt_16k = static_cast<double>( dt_ns ) / kAecSamplePeriodNs;
    const double pb_delay_16k =
        ( pb_snap.delay_frames_48k > 0LL )
            ? std::min( static_cast<double>( pb_snap.delay_frames_48k ) / 3.0, kAecMaxHwDelaySamples16k )
            : 0.0;
    const float raw_lag = static_cast<float>( q_16k + dt_16k - pb_delay_16k );
    if ( !std::isfinite( raw_lag ) )
        return;
    ctx.aec_sync.last_raw_q_16k = static_cast<float>( q_16k );
    ctx.aec_sync.last_raw_dt_16k = static_cast<float>( dt_16k );
    ctx.aec_sync.last_raw_pb_delay_16k = static_cast<float>( pb_delay_16k );
    if ( !ctx.aec_sync.delay_est_valid )
    {
        ctx.aec_sync.delay_est_samples = raw_lag;
        ctx.aec_sync.delay_est_valid = true;
        return;
    }
    ctx.aec_sync.delay_est_samples += kAecLagEmaAlpha * ( raw_lag - ctx.aec_sync.delay_est_samples );
}

void ref_stage_fill_to_min( VoiceS2sContext& ctx, const std::size_t min_samples ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
    AudioFrame pulled {};
    while ( ctx.aec_sync.ref_stage.count < min_samples &&
            ( ctx.aec_sync.ref_stage.count + kAudioFrameSamples ) <= kAecRefStageCapSamples &&
            ctx.aec_ref_ring.pop( pulled ) )
    {
        if ( pulled.sample_count == kAudioFrameSamples )
            ref_stage_push_frame( ctx.aec_sync.ref_stage, pulled );
    }
}

void log_aec_align_event( const VoiceS2sContext& ctx, const Log* const log ) noexcept
{
    if ( log == nullptr )
        return;
    try
    {
        log->info() << "light-ai-voice: aec_align shift=" << ctx.aec_sync.last_align_shift_samples
                    << " applied=" << ctx.aec_sync.last_align_applied_samples
                    << " clamped=" << ( ctx.aec_sync.last_align_clamped ? 1 : 0 )
                    << " delay_est=" << ctx.aec_sync.delay_est_samples
                    << " raw_q=" << ctx.aec_sync.last_raw_q_16k
                    << " raw_dt=" << ctx.aec_sync.last_raw_dt_16k
                    << " raw_delay=" << ctx.aec_sync.last_raw_pb_delay_16k << '\n';
    }
    catch ( const std::exception& )
    {
        // Preserve noexcept guarantee on test ostream failure.
    }
}

void log_aec_servo_step( const VoiceS2sContext& ctx, const int delta, const float lag_err, const Log* const log ) noexcept
{
    if ( log == nullptr )
        return;
    try
    {
        log->info() << "light-ai-voice: aec_servo step=" << delta
                    << " drift_total=" << ctx.aec_sync.drift_adjust_samples
                    << " lag_err=" << lag_err
                    << " delay_est=" << ctx.aec_sync.delay_est_samples
                    << " raw_q=" << ctx.aec_sync.last_raw_q_16k
                    << " raw_dt=" << ctx.aec_sync.last_raw_dt_16k
                    << " raw_delay=" << ctx.aec_sync.last_raw_pb_delay_16k << '\n';
    }
    catch ( const std::exception& )
    {
        // Preserve noexcept guarantee on test ostream failure.
    }
}

void log_aec_stale_gate_released( const VoiceS2sContext& ctx, const int64_t dt_ns, const Log* const log ) noexcept
{
    if ( log == nullptr )
        return;
    try
    {
        log->warn() << "light-ai-voice: aec_stale_gate_released bypassed="
                    << ctx.aec_sync.stale_post_resync_bypass_frames
                    << " dt_ns=" << dt_ns
                    << " resync_epoch=" << ctx.aec_sync.resync_epoch << '\n';
    }
    catch ( const std::exception& )
    {
        // Preserve noexcept guarantee on test ostream failure.
    }
}

std::size_t total_aec_ref_samples( VoiceS2sContext& ctx ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
    const std::size_t ring_frames = static_cast<std::size_t>( std::max( ctx.aec_ref_ring.size(), 0 ) );
    return ctx.aec_sync.ref_stage.count + ( ring_frames * kAudioFrameSamples );
}

std::size_t drain_aec_ref_samples( VoiceS2sContext& ctx, const std::size_t target_drop ) noexcept
{
    std::size_t dropped = 0u;
    if ( ctx.aec_sync.ref_stage.count > 0u )
    {
        const std::size_t from_stage = std::min( target_drop, ctx.aec_sync.ref_stage.count );
        ref_stage_drop_n( ctx.aec_sync.ref_stage, from_stage );
        dropped += from_stage;
    }
    if ( dropped < target_drop )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
        AudioFrame pulled {};
        while ( ( target_drop - dropped ) >= kAudioFrameSamples && ctx.aec_ref_ring.size() > 1 &&
                ctx.aec_ref_ring.pop( pulled ) )
        {
            if ( pulled.sample_count == kAudioFrameSamples )
                dropped += kAudioFrameSamples;
        }
    }
    if ( dropped < target_drop )
    {
        const std::size_t rem = target_drop - dropped;
        ref_stage_fill_to_min( ctx, rem + kAudioFrameSamples );
        const std::size_t stage_avail =
            ( ctx.aec_sync.ref_stage.count > kAudioFrameSamples )
                ? ( ctx.aec_sync.ref_stage.count - kAudioFrameSamples )
                : 0u;
        const std::size_t tail_drop = std::min( rem, stage_avail );
        ref_stage_drop_n( ctx.aec_sync.ref_stage, tail_drop );
        dropped += tail_drop;
    }
    ref_stage_fill_to_min( ctx, kAudioFrameSamples + 1u );
    return dropped;
}

bool apply_initial_align_pad( VoiceS2sContext& ctx,
                              const std::size_t want_pad,
                              const bool force_commit,
                              int64_t& applied_out ) noexcept
{
    const std::size_t room = kAecRefStageCapSamples - ctx.aec_sync.ref_stage.count;
    const std::size_t pad = std::min( want_pad, room );
    const bool clamped = ( pad < want_pad );
    if ( !clamped || force_commit )
    {
        ref_stage_prepend_zeros( ctx.aec_sync.ref_stage, pad );
        ctx.aec_sync.delay_est_samples += static_cast<float>( pad );
        applied_out = -static_cast<int64_t>( pad );
    }
    return clamped;
}

bool apply_initial_align_drop( VoiceS2sContext& ctx,
                               const std::size_t want_drop,
                               const bool force_commit,
                               int64_t& applied_out ) noexcept
{
    // Evaluate full ref_stage + aec_ref_ring availability before mutating (B1 Regime B + NB3).
    const std::size_t avail_total = total_aec_ref_samples( ctx );
    const std::size_t max_drop = ( avail_total > kAudioFrameSamples ) ? ( avail_total - kAudioFrameSamples ) : 0u;
    const std::size_t drop = std::min( want_drop, max_drop );
    const bool clamped = ( drop < want_drop );
    if ( !clamped || force_commit )
    {
        const std::size_t actual_drop = drain_aec_ref_samples( ctx, drop );
        ctx.aec_sync.delay_est_samples -= static_cast<float>( actual_drop );
        applied_out = static_cast<int64_t>( actual_drop );
    }
    return clamped;
}

void apply_one_shot_initial_align( VoiceS2sContext& ctx, const Log* const log ) noexcept
{
    // Filter is freshly reset on startup/resync: snap lag directly to kAecTargetLagSamples (-160 = -10 ms)
    // in one sample-accurate step instead of slewing +/-1 sample/frame over seconds.
    // Entry 112 B2 + B1: retry transient clamped frames without mutating ref_stage/ring, then force-commit
    // best-effort alignment after kAecMaxInitialAlignClampedRetries so low-delay sinks never starve.
    const float lag_err = ctx.aec_sync.delay_est_samples - kAecTargetLagSamples;
    const int64_t shift = static_cast<int64_t>( std::llround( static_cast<double>( lag_err ) ) );
    const bool force_commit = ( ctx.aec_sync.initial_align_clamped_retries >= kAecMaxInitialAlignClampedRetries );
    int64_t applied = 0LL;
    bool clamped = false;
    if ( shift < 0LL )
        clamped = apply_initial_align_pad( ctx, static_cast<std::size_t>( -shift ), force_commit, applied );
    if ( shift > 0LL )
        clamped = apply_initial_align_drop( ctx, static_cast<std::size_t>( shift ), force_commit, applied );
    ctx.aec_sync.last_align_shift_samples = shift;
    ctx.aec_sync.last_align_applied_samples = applied;
    ctx.aec_sync.last_align_clamped = clamped;
    if ( clamped && !force_commit )
    {
        ++ctx.aec_sync.initial_align_clamped_retries;
        ctx.aec_sync.delay_est_valid = false;
    }
    if ( !clamped || force_commit )
    {
        ctx.aec_sync.initial_align_pending = false;
        ctx.aec_sync.initial_align_clamped_retries = 0u;
        ++ctx.aec_sync.initial_align_count;
    }
    log_aec_align_event( ctx, log );
}

bool pop_aec_ref_with_servo( VoiceS2sContext& ctx,
                             std::array<int16_t, kAudioFrameSamples>& ref_pcm,
                             bool& is_zero_ref_out,
                             const Log* const log ) noexcept
{
    ref_stage_fill_to_min( ctx, kAudioFrameSamples + 1u );
    if ( ctx.aec_sync.ref_stage.count < kAudioFrameSamples )
    {
        is_zero_ref_out = false;
        return false;
    }
    if ( ctx.aec_sync.initial_align_pending && ctx.aec_sync.delay_est_valid )
    {
        apply_one_shot_initial_align( ctx, log );
    }
    is_zero_ref_out = ref_stage_peek_all_zero( ctx.aec_sync.ref_stage, kAudioFrameSamples );
    if ( is_zero_ref_out && ctx.aec_sync.delay_est_valid )
    {
        const float lag_err = ctx.aec_sync.delay_est_samples - kAecTargetLagSamples;
        if ( lag_err > kAecDriftDeadbandSamples && ctx.aec_sync.ref_stage.count >= ( kAudioFrameSamples + 1u ) &&
             ref_stage_peek_all_zero( ctx.aec_sync.ref_stage, kAudioFrameSamples + 1u ) )
        {
            ref_stage_drop_n( ctx.aec_sync.ref_stage, 1u );
            ref_stage_pop_n( ctx.aec_sync.ref_stage, ref_pcm.data(), kAudioFrameSamples );
            --ctx.aec_sync.drift_adjust_samples;
            ctx.aec_sync.delay_est_samples -= 1.0f;
            log_aec_servo_step( ctx, -1, lag_err, log );
            return true;
        }
        if ( lag_err < -kAecDriftDeadbandSamples )
        {
            ref_pcm[0] = 0;
            ref_stage_pop_n( ctx.aec_sync.ref_stage, ref_pcm.data() + 1u, kAudioFrameSamples - 1u );
            ++ctx.aec_sync.drift_adjust_samples;
            ctx.aec_sync.delay_est_samples += 1.0f;
            log_aec_servo_step( ctx, 1, lag_err, log );
            return true;
        }
    }
    ref_stage_pop_n( ctx.aec_sync.ref_stage, ref_pcm.data(), kAudioFrameSamples );
    return true;
}

float ring_peak_rms( const std::array<float, kBargeInRefPeakWindowFrames>& ring, const std::size_t count ) noexcept
{
    if ( count == 0u )
        return 0.0f;
    const std::size_t n = std::min( count, ring.size() );
    return *std::max_element( ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>( n ) );
}

void push_ref_rms_ring( EchoRatioBargeInState& st, const float ref_rms ) noexcept
{
    st.ref_rms_ring[st.rms_ring_head] = ref_rms;
    st.rms_ring_head = ( st.rms_ring_head + 1u ) % kBargeInRefPeakWindowFrames;
    if ( st.rms_ring_count < kBargeInRefPeakWindowFrames )
        ++st.rms_ring_count;
}

void update_clean_yhat_corr( EchoRatioBargeInState& st,
                             const std::array<int16_t, kAudioFrameSamples>& mic_pcm,
                             const std::array<int16_t, kAudioFrameSamples>& clean_pcm,
                             const BargeInEchoConfig& cfg ) noexcept
{
    if ( !std::isfinite( cfg.rho_ema_alpha ) || cfg.rho_ema_alpha <= 0.0f || cfg.rho_ema_alpha > 1.0f ||
         !std::isfinite( cfg.rho_min_yhat_rms ) || cfg.rho_min_yhat_rms <= 0.0f )
    {
        st.last_clean_yhat_rho = 0.0f;
        st.last_rho_valid = false;
        return;
    }
    double dot = 0.0;
    double e_clean = 0.0;
    double e_yhat = 0.0;
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        const double clean_s = static_cast<double>( clean_pcm[i] );
        const double yhat_s = static_cast<double>( mic_pcm[i] ) - clean_s;
        dot += clean_s * yhat_s;
        e_clean += clean_s * clean_s;
        e_yhat += yhat_s * yhat_s;
    }
    const double yhat_rms = std::sqrt( e_yhat / static_cast<double>( kAudioFrameSamples ) );
    const double denom = std::sqrt( e_clean * e_yhat );
    const bool valid =
        ( yhat_rms >= static_cast<double>( cfg.rho_min_yhat_rms ) ) && ( denom > 1e-6 ) && std::isfinite( denom );
    if ( !valid )
    {
        st.last_clean_yhat_rho = 0.0f;
        st.last_rho_valid = false;
        st.rho_ema *= ( 1.0f - cfg.rho_ema_alpha );
        return;
    }
    const float rho = std::clamp( static_cast<float>( dot / denom ), -1.0f, 1.0f );
    st.last_clean_yhat_rho = rho;
    st.last_rho_valid = true;
    st.rho_ema += cfg.rho_ema_alpha * ( rho - st.rho_ema );
}

void apply_energy_gain_ema( EchoRatioBargeInState& st, const BargeInEchoConfig& cfg, const float alpha ) noexcept
{
    const float decay = 1.0f - alpha;
    const float mic_e = st.last_mic_rms * st.last_mic_rms;
    const float ref_e = st.last_ref_rms * st.last_ref_rms;
    st.mic_energy_ema = decay * st.mic_energy_ema + alpha * mic_e;
    st.ref_energy_ema = decay * st.ref_energy_ema + alpha * ref_e;
    if ( st.ref_energy_ema <= kDefaultBargeInGainEnergyMinRefE )
        return;
    const float g_raw = std::sqrt( st.mic_energy_ema / st.ref_energy_ema );
    if ( !std::isfinite( g_raw ) )
        return;
    st.g_estimate = std::clamp( g_raw, cfg.gain_min_ratio, cfg.gain_max_ratio );
    st.g_valid = ( st.active_ref_frames >= cfg.warmup_frames );
}

void update_barge_in_gain_estimate( EchoRatioBargeInState& st,
                                    const BargeInEchoConfig& cfg,
                                    const float ref_peak_rms,
                                    const bool freeze_for_hit ) noexcept
{
    if ( st.last_ref_rms >= cfg.gain_min_ref_rms && st.active_ref_frames < std::numeric_limits<uint32_t>::max() )
        ++st.active_ref_frames;
    if ( ref_peak_rms < cfg.gain_min_ref_rms || freeze_for_hit || st.consec_hits > 0u )
        return;
    apply_energy_gain_ema( st, cfg, cfg.gain_energy_alpha );
}

bool try_suppress_gain_jump( EchoRatioBargeInState& st, const BargeInEchoConfig& cfg ) noexcept
{
    if ( !st.last_rho_valid || st.rho_ema < cfg.rho_echo_jump_thresh )
        return false;
    if ( st.last_ref_rms >= cfg.gain_min_ref_rms )
        apply_energy_gain_ema( st, cfg, cfg.rho_gain_alpha );
    st.consec_hits = 0u;
    return true;
}

uint64_t compute_speech_elapsed_ms( const int64_t speech_start_ns, const int64_t now_ns ) noexcept
{
    if ( speech_start_ns <= 0LL || now_ns <= speech_start_ns )
        return 0uLL;
    return static_cast<uint64_t>( ( now_ns - speech_start_ns ) / 1000000LL );
}

BargeInTelemetry make_barge_in_telemetry( const VoiceS2sContext& ctx,
                                          const float residual_rms,
                                          const float expected_echo_rms,
                                          const float gain_g,
                                          const float erle_db,
                                          const int64_t speech_start_ns,
                                          const int64_t now_ns ) noexcept
{
    BargeInTelemetry tel {};
    tel.residual_rms = residual_rms;
    tel.expected_echo_rms = expected_echo_rms;
    tel.gain_estimate = gain_g;
    tel.erle_db = erle_db;
    tel.speech_elapsed_ms = compute_speech_elapsed_ms( speech_start_ns, now_ns );
    tel.delay_est_samples = ctx.aec_sync.delay_est_samples;
    tel.drift_adjust_samples = ctx.aec_sync.drift_adjust_samples;
    tel.resync_epoch = ctx.aec_sync.resync_epoch;
    tel.playback_xrun = ctx.sink.xrun_count();
    tel.capture_loss = ctx.aec_sync.capture_loss_count;
    tel.valid = true;
    return tel;
}

bool is_low_erle_unverified( const VoiceS2sContext& ctx,
                             const BargeInEchoConfig& cfg,
                             const float expected_echo ) noexcept
{
    if ( !ctx.aec.converged() )
        return false;
    if ( ctx.barge_in.last_mic_rms > cfg.mic_echo_verify_ratio * expected_echo )
        return false;
    const bool history_unverified =
        !ctx.barge_in.erle_ema_valid || ( ctx.barge_in.erle_verified_ema_db < cfg.min_verified_erle_db );
    const bool erle_valid =
        ctx.last_erle.valid && ( ctx.barge_in.last_ref_rms >= cfg.gain_min_ref_rms ) &&
        std::isfinite( ctx.last_erle.last_erle_db );
    const bool erle_diverged = erle_valid && ( ctx.last_erle.last_erle_db <= 0.0f );
    return history_unverified || erle_diverged;
}

void update_verified_erle_ema( EchoRatioBargeInState& st,
                               const AecErleStats& erle,
                               const BargeInEchoConfig& cfg,
                               const bool freeze_for_hit ) noexcept
{
    if ( freeze_for_hit || st.consec_hits > 0u )
        return;
    if ( !erle.valid || st.last_ref_rms < cfg.gain_min_ref_rms || !std::isfinite( erle.last_erle_db ) )
        return;
    if ( !st.erle_ema_valid )
    {
        st.erle_verified_ema_db = erle.last_erle_db;
        st.erle_ema_valid = true;
        return;
    }
    st.erle_verified_ema_db += cfg.gain_energy_alpha * ( erle.last_erle_db - st.erle_verified_ema_db );
}

bool eval_aec_barge_in( VoiceS2sContext& ctx, const BargeInEchoConfig& cfg, const int64_t now_ns ) noexcept
{
    ctx.aec_consec_bypass_speaking = 0u;
    push_ref_rms_ring( ctx.barge_in, ctx.barge_in.last_ref_rms );
    const float ref_peak = ring_peak_rms( ctx.barge_in.ref_rms_ring, ctx.barge_in.rms_ring_count );
    if ( !ctx.barge_in.g_valid )
    {
        update_barge_in_gain_estimate( ctx.barge_in, cfg, ref_peak, false );
        update_verified_erle_ema( ctx.barge_in, ctx.last_erle, cfg, false );
        ctx.barge_in.consec_hits = 0u;
        return false;
    }
    const float expected_echo = ctx.barge_in.g_estimate * ref_peak;
    // Clamp residual by raw mic RMS so stale AEC delay-line phantom output on a quiet mic never self-triggers.
    const float effective_clean = std::min( ctx.barge_in.last_clean_rms, ctx.barge_in.last_mic_rms );
    const bool converged = ctx.aec.converged();
    const bool low_erle_unverified = is_low_erle_unverified( ctx, cfg, expected_echo );
    const float active_ratio = ( !converged || low_erle_unverified ) ? cfg.unconverged_echo_ratio : cfg.echo_ratio;
    const bool raw_hit = ( effective_clean >= cfg.min_clean_rms ) && ( effective_clean > cfg.echo_ratio * expected_echo );
    const bool hit = ( effective_clean >= cfg.min_clean_rms ) && ( effective_clean > active_ratio * expected_echo );
    update_barge_in_gain_estimate( ctx.barge_in, cfg, ref_peak, hit );
    update_verified_erle_ema( ctx.barge_in, ctx.last_erle, cfg, raw_hit );
    if ( hit && try_suppress_gain_jump( ctx.barge_in, cfg ) )
        return false;
    ctx.barge_in.consec_hits = hit ? ( ctx.barge_in.consec_hits + 1u ) : 0u;
    if ( ctx.barge_in.consec_hits >= cfg.consec_frames )
    {
        ctx.barge_in.last_telemetry =
            make_barge_in_telemetry( ctx, effective_clean, expected_echo, ctx.barge_in.g_estimate,
                                     ctx.last_erle.last_erle_db, ctx.barge_in.speech_start_ns, now_ns );
        ctx.barge_in.consec_hits = 0u;
        return true;
    }
    return false;
}

bool eval_raw_fallback_barge_in( VoiceS2sContext& ctx,
                                 const bool vad_active,
                                 const BargeInEchoConfig& cfg,
                                 const int64_t now_ns ) noexcept
{
    if ( ctx.aec_consec_bypass_speaking < kAecRawFallbackBypassFrames )
        ++ctx.aec_consec_bypass_speaking;
    if ( ctx.aec_consec_bypass_speaking < kAecRawFallbackBypassFrames )
    {
        ctx.barge_in.consec_hits = 0u;
        return false;
    }
    const float ref_peak = ring_peak_rms( ctx.barge_in.ref_rms_ring, ctx.barge_in.rms_ring_count );
    if ( !ctx.barge_in.g_valid || ref_peak < cfg.gain_min_ref_rms )
    {
        ctx.barge_in.consec_hits = 0u;
        return false;
    }
    const float expected_echo = ctx.barge_in.g_estimate * ref_peak;
    const float raw_thresh = cfg.raw_echo_ratio * expected_echo;
    const bool raw_hit = vad_active && ( ctx.barge_in.last_mic_rms >= cfg.min_clean_rms ) &&
                         ( ctx.barge_in.last_mic_rms > raw_thresh );
    ctx.barge_in.consec_hits = raw_hit ? ( ctx.barge_in.consec_hits + 1u ) : 0u;
    if ( ctx.barge_in.consec_hits >= kAecRawFallbackConsecFrames )
    {
        ctx.barge_in.last_telemetry =
            make_barge_in_telemetry( ctx, ctx.barge_in.last_mic_rms, expected_echo, ctx.barge_in.g_estimate,
                                     ctx.last_erle.last_erle_db, ctx.barge_in.speech_start_ns, now_ns );
        ctx.barge_in.consec_hits = 0u;
        return true;
    }
    return false;
}

int64_t saturating_add_i64( const int64_t base, const int64_t delta ) noexcept
{
    if ( delta <= 0LL )
        return base;
    if ( base > ( std::numeric_limits<int64_t>::max() - delta ) )
        return std::numeric_limits<int64_t>::max();
    return base + delta;
}

ipc::BioPhase decode_bio_phase( const uint32_t raw ) noexcept
{
    switch ( raw )
    {
        case static_cast<uint32_t>( ipc::BioPhase::Awake ):
            return ipc::BioPhase::Awake;
        case static_cast<uint32_t>( ipc::BioPhase::QuietWatch ):
            return ipc::BioPhase::QuietWatch;
        case static_cast<uint32_t>( ipc::BioPhase::SleepConsolidation ):
            return ipc::BioPhase::SleepConsolidation;
        case static_cast<uint32_t>( ipc::BioPhase::WakeOnDemand ):
            return ipc::BioPhase::WakeOnDemand;
        case static_cast<uint32_t>( ipc::BioPhase::DegradedFreeze ):
            return ipc::BioPhase::DegradedFreeze;
        case static_cast<uint32_t>( ipc::BioPhase::DegradedSlowTime ):
            return ipc::BioPhase::DegradedSlowTime;
        default:
            // Unknown phase fails closed to DegradedFreeze (suppresses Companion S2S).
            return ipc::BioPhase::DegradedFreeze;
    }
}

uint8_t clamp_thermal_u8( const uint32_t raw ) noexcept
{
    if ( raw > static_cast<uint32_t>( std::numeric_limits<uint8_t>::max() ) )
        return std::numeric_limits<uint8_t>::max();
    return static_cast<uint8_t>( raw );
}

bool can_play_producer_b( const ArbiterState st ) noexcept
{
    return st == ArbiterState::Idle || st == ArbiterState::PlayingB;
}

bool is_ascii_space( const char ch ) noexcept
{
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

std::string_view trim_ascii_whitespace( std::string_view sv ) noexcept
{
    while ( !sv.empty() && is_ascii_space( sv.front() ) )
        sv.remove_prefix( 1u );
    while ( !sv.empty() && is_ascii_space( sv.back() ) )
        sv.remove_suffix( 1u );
    return sv;
}

bool decode_hex_nibble( const char ch, uint8_t& out ) noexcept
{
    if ( ch >= '0' && ch <= '9' )
    {
        out = static_cast<uint8_t>( ch - '0' );
        return true;
    }
    if ( ch >= 'a' && ch <= 'f' )
    {
        out = static_cast<uint8_t>( 10 + ( ch - 'a' ) );
        return true;
    }
    if ( ch >= 'A' && ch <= 'F' )
    {
        out = static_cast<uint8_t>( 10 + ( ch - 'A' ) );
        return true;
    }
    return false;
}

bool read_fd_bounded_s2s( const int fd,
                          char* const dst,
                          const std::size_t cap,
                          std::size_t& out_read,
                          int& out_err ) noexcept
{
    out_read = 0u;
    out_err = 0;
    uint32_t eintr_count = 0u;
    while ( out_read < cap )
    {
        const ssize_t n = ::read( fd, dst + out_read, cap - out_read );
        if ( n > 0 )
        {
            out_read += static_cast<std::size_t>( n );
            eintr_count = 0u;
            continue;
        }
        if ( n == 0 )
            return true;
        if ( errno == EINTR && eintr_count < kS2sKeyMaxEintrRetries )
        {
            ++eintr_count;
            continue;
        }
        out_err = errno;
        return false;
    }
    return true;
}

Status validate_key_file_stat( const struct stat& st ) noexcept
{
    if ( !S_ISREG( st.st_mode ) )
        return make_status( Errc::Invalid, "s2s_key_file: must be a regular file" );
    if ( st.st_uid != ::geteuid() )
        return make_status( Errc::Invalid, "s2s_key_file: must be owned by current user" );
    if ( ( static_cast<unsigned int>( st.st_mode ) & kS2sKeyDisallowedModeMask ) != 0u )
        return make_status( Errc::Invalid, "s2s_key_file: mode must be 0600 or 0400" );
    if ( st.st_size <= 0 || st.st_size > static_cast<off_t>( kMaxS2sKeyFileBytes ) )
        return make_status( Errc::Invalid, "s2s_key_file: invalid file size" );
    return {};
}

bool parse_strict_ipv4( const std::string_view bind_ip, struct in_addr& out_addr ) noexcept
{
    if ( bind_ip.empty() || bind_ip.size() > kMaxIpv4TextBytes ||
         bind_ip.find( '\0' ) != std::string_view::npos )
    {
        return false;
    }
    std::array<char, kMaxIpv4TextBytes + 1u> ip_buf {};
    std::memcpy( ip_buf.data(), bind_ip.data(), bind_ip.size() );
    ip_buf[bind_ip.size()] = '\0';
    return ::inet_pton( AF_INET, ip_buf.data(), &out_addr ) == 1;
}

int64_t to_i64_ns_clamped( const uint64_t ns ) noexcept
{
    const uint64_t max_i64 = static_cast<uint64_t>( std::numeric_limits<int64_t>::max() );
    return static_cast<int64_t>( std::min( ns, max_i64 ) );
}

VoiceSuppressionPolicy make_suppression_policy( const CoreIpcVoiceTickState& ipc_st ) noexcept
{
    return VoiceSuppressionPolicy {
        clamp_thermal_u8( ipc_st.thermal_level ),
        ipc_st.pause_voice ? static_cast<uint8_t>( 1u ) : static_cast<uint8_t>( 0u ),
        decode_bio_phase( ipc_st.bio_phase ),
    };
}

Status open_voice_s2s_rx( const VoiceDaemonConfig& cfg, VoiceS2sContext& ctx ) noexcept
{
    if ( !cfg.enable_companion_s2s )
        return {};
    const Status jst = ctx.jitter.configure( cfg.s2s_jitter_depth );
    if ( !jst.ok() )
        return jst;
    const Status rst = ctx.rx.open( cfg.companion_rx );
    if ( !rst.ok() )
        return rst;
    ctx.s2s_rx_active = true;
    return {};
}

Status open_voice_aec( const VoiceDaemonConfig& cfg,
                       VoiceS2sContext& ctx,
                       const Log& log,
                       const SpeexAecOps* const aec_ops_override ) noexcept
{
    if ( !cfg.enable_aec )
        return {};
    const Status aec_st = ( aec_ops_override != nullptr )
                              ? ctx.aec.init( static_cast<uint32_t>( kAudioFrameSamples ), cfg.aec_filter_len,
                                              kAudioSampleRateHz, *aec_ops_override )
                              : ctx.aec.init_system( static_cast<uint32_t>( kAudioFrameSamples ),
                                                     cfg.aec_filter_len, kAudioSampleRateHz );
    if ( !aec_st.ok() )
    {
        if ( aec_st.code() != Errc::Absent )
            return aec_st;
        log.warn() << "light-ai-voice: SpeexAec unavailable (" << aec_st << "), continuing with raw bypass\n";
    }
    return {};
}

bool has_producer_a_synth( const VoiceLatentContext& ctx ) noexcept
{
    return ( ctx.window_synth_fn != nullptr && ctx.window_batch_frames > 0u ) || ( ctx.synth_fn != nullptr );
}

Status try_begin_producer_a_utterance( VoiceLatentContext& ctx,
                                       const CoreIpcVoiceTickState& ipc_st,
                                       const uint64_t now_ns,
                                       const Log& log ) noexcept
{
    if ( !has_producer_a_synth( ctx ) )
        return make_status( Errc::Absent, "vocos_synth_unavailable" );
    LatentSteerRequest req {};
    req.directive = ipc_st.curator_directive;
    req.bio_phase = decode_bio_phase( ipc_st.bio_phase );
    req.bg_directive = core::BgActionDirective::kNone;
    req.now_ns = now_ns;
    req.thermal_pause_voice = ipc_st.pause_voice ? static_cast<uint8_t>( 1u ) : static_cast<uint8_t>( 0u );
    req.barge_in_latched = 0u;

    LatentSteerDecision dec {};
    const Status bst = ctx.bank.steer_and_begin( req, dec );
    if ( !bst.ok() || dec.reason != LatentGateReason::Allowed )
    {
        log.debug() << "light-ai-voice: Producer A steer rejected reason=" << static_cast<uint32_t>( dec.reason )
                    << '\n';
        return {};
    }
    ctx.active_gen_id = ipc_st.curator_directive.gen_id;
    ctx.next_hop_ns = 0LL;
    ctx.batch_cache.reset();
    ctx.istft.reset();
    return {};
}

int64_t advance_fixed_grid_ns( const int64_t prev_next_ns,
                               const int64_t now_ns,
                               const int64_t interval_ns,
                               const int64_t max_lag_ns ) noexcept
{
    if ( now_ns <= 0LL )
        return 0LL;
    if ( prev_next_ns <= 0LL )
        return saturating_add_i64( now_ns, interval_ns );
    if ( now_ns < prev_next_ns )
        return prev_next_ns;
    if ( ( now_ns - prev_next_ns ) > max_lag_ns )
        return saturating_add_i64( now_ns, interval_ns );
    return saturating_add_i64( prev_next_ns, interval_ns );
}

Status run_producer_a_hop( VoiceLatentContext& ctx,
                           VoiceS2sContext& s2s,
                           const uint64_t now_ns,
                           const int64_t now_i64,
                           const Log& log ) noexcept
{
    if ( ctx.next_hop_ns != 0LL && now_i64 < ctx.next_hop_ns )
        return {};

    bool done = false;
    const bool use_window = ( ctx.window_synth_fn != nullptr && ctx.window_batch_frames > 0u );
    const Status hop_st =
        use_window ? synthesize_next_hop_window( ctx.bank, ctx.istft, ctx.batch_cache, ctx.active_gen_id,
                                                 ctx.window_batch_frames, ctx.window_synth_fn, ctx.synth_ctx,
                                                 ctx.hop_buf.data(), ctx.hop_buf.size(), done )
                   : synthesize_next_hop( ctx.bank, ctx.istft, ctx.active_gen_id, ctx.synth_fn, ctx.synth_ctx,
                                          ctx.hop_buf.data(), ctx.hop_buf.size(), done );
    if ( !hop_st.ok() )
    {
        abort_voice_latent_utterance( ctx, now_ns );
        static_cast<void>( s2s.arbiter.finish_producer_a( now_i64 ) );
        log.warn() << "light-ai-voice: Producer A hop synthesis failed: " << hop_st << '\n';
        return hop_st;
    }

    const Status wst = s2s.arbiter.write_producer_a( ctx.hop_buf.data(), kVocosHopSize, now_i64 );
    if ( !wst.ok() )
    {
        abort_voice_latent_utterance( ctx, now_ns );
        static_cast<void>( s2s.arbiter.finish_producer_a( now_i64 ) );
        log.warn() << "light-ai-voice: Producer A playback write failed: " << wst << '\n';
        return wst;
    }
    if ( done )
    {
        static_cast<void>( s2s.arbiter.finish_producer_a( now_i64 ) );
        ctx.batch_cache.reset();
        ctx.istft.reset();
        ctx.active_gen_id = 0u;
        ctx.next_hop_ns = 0LL;
        return {};
    }
    ctx.next_hop_ns = advance_vocos_hop_ns( ctx.next_hop_ns, now_i64 );
    return {};
}

bool write_s2s_playout_frame( VoiceS2sContext& ctx,
                              const std::size_t n_out,
                              const int64_t now_ns,
                              const Log& log ) noexcept
{
    if ( n_out == 0u )
        return true;
    const Status wst = ctx.arbiter.write_producer_b( ctx.pcm_buf.data(), n_out, now_ns );
    if ( wst.ok() )
        return true;
    if ( wst.code() == Errc::Busy )
    {
        ++ctx.s2s_frames_dropped_busy;
        return false;
    }
    log.warn() << "light-ai-voice: S2S playback write failed: " << wst << '\n';
    return false;
}

void play_one_s2s_frame( VoiceS2sContext& ctx, const int64_t now_ns, const Log& log ) noexcept
{
    if ( !can_play_producer_b( ctx.arbiter.state() ) )
    {
        ctx.next_playout_ns = 0LL;
        return;
    }
    if ( ctx.next_playout_ns != 0LL && now_ns < ctx.next_playout_ns )
        return;

    std::size_t n_out = 0u;
    const CompanionPopResult pop =
        ctx.jitter.pop_24k_float( ctx.pcm_buf.data(), ctx.pcm_buf.size(), n_out, now_ns );
    switch ( pop )
    {
        case CompanionPopResult::AudioFrame:
        case CompanionPopResult::UnderrunFade:
            if ( write_s2s_playout_frame( ctx, n_out, now_ns, log ) )
                ctx.next_playout_ns = advance_s2s_playout_ns( ctx.next_playout_ns, now_ns );
            return;
        case CompanionPopResult::EndOfStream:
        case CompanionPopResult::IdleTimeout:
            static_cast<void>( ctx.arbiter.finish_producer_b( now_ns ) );
            ctx.next_playout_ns = 0LL;
            return;
        case CompanionPopResult::Buffering:
            ctx.next_playout_ns = 0LL;
            return;
    }
}

}  // namespace

int64_t advance_s2s_playout_ns( const int64_t prev_next_ns, const int64_t now_ns ) noexcept
{
    return advance_fixed_grid_ns( prev_next_ns, now_ns, kVoiceS2sFrameIntervalNs, kVoiceS2sMaxCatchupLagNs );
}

int64_t advance_vocos_hop_ns( const int64_t prev_next_ns, const int64_t now_ns ) noexcept
{
    return advance_fixed_grid_ns( prev_next_ns, now_ns, kVoiceVocosHopIntervalNs, kVoiceVocosMaxCatchupLagNs );
}

void scrub_companion_s2s_auth_key( CompanionS2sAuthKey& key ) noexcept
{
    ::explicit_bzero( key.bytes.data(), key.bytes.size() );
    key.configured = false;
}

bool is_s2s_ipv4_loopback( const std::string_view bind_ip ) noexcept
{
    struct in_addr addr {};
    if ( !parse_strict_ipv4( bind_ip, addr ) )
        return false;
    return ( ::ntohl( addr.s_addr ) & 0xFF000000u ) == 0x7F000000u;
}

Status parse_companion_s2s_key_hex( const std::string_view raw, CompanionS2sAuthKey& out_key ) noexcept
{
    if ( raw.find( '\0' ) != std::string_view::npos )
        return make_status( Errc::Invalid, "s2s_key_file: key contains NUL byte" );

    const std::string_view trimmed = trim_ascii_whitespace( raw );
    if ( trimmed.size() != kCompanionS2sKeyHexChars )
        return make_status( Errc::Invalid, "s2s_key_file: key must be exactly 32 hex characters" );

    CompanionS2sAuthKey tmp {};
    for ( std::size_t i = 0u; i < kCompanionS2sKeyBytes; ++i )
    {
        uint8_t hi = 0u;
        uint8_t lo = 0u;
        if ( !decode_hex_nibble( trimmed[2u * i], hi ) || !decode_hex_nibble( trimmed[( 2u * i ) + 1u], lo ) )
        {
            scrub_companion_s2s_auth_key( tmp );
            return make_status( Errc::Invalid, "s2s_key_file: key contains non-hex character" );
        }
        tmp.bytes[i] = static_cast<uint8_t>( ( static_cast<unsigned int>( hi ) << 4u ) |
                                             static_cast<unsigned int>( lo ) );
    }
    tmp.configured = true;
    out_key = tmp;
    scrub_companion_s2s_auth_key( tmp );
    return {};
}

Status load_companion_s2s_key_file( const std::string_view path, CompanionS2sAuthKey& out_key ) noexcept
{
    if ( path.empty() || path.size() >= static_cast<std::size_t>( PATH_MAX ) ||
         path.find( '\0' ) != std::string_view::npos )
    {
        return make_status( Errc::Invalid, "s2s_key_file: invalid file path" );
    }

    std::array<char, PATH_MAX> path_buf {};
    std::memcpy( path_buf.data(), path.data(), path.size() );
    path_buf[path.size()] = '\0';

    const platform::UniqueFd fd( ::open( path_buf.data(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK ) );
    if ( !fd.valid() )
    {
        const int err = errno;
        const Errc code = ( err == ELOOP || err == EISDIR ) ? Errc::Invalid : Errc::Absent;
        return errno_status( code, "s2s_key_file: open failed", err );
    }

    struct stat st {};
    if ( ::fstat( fd.get(), &st ) != 0 )
        return errno_status( Errc::Failed, "s2s_key_file: fstat failed", errno );

    const Status vst = validate_key_file_stat( st );
    if ( !vst.ok() )
        return vst;

    std::array<char, kMaxS2sKeyFileBytes + 1u> buf {};
    std::size_t nread = 0u;
    int read_err = 0;
    if ( !read_fd_bounded_s2s( fd.get(), buf.data(), buf.size(), nread, read_err ) )
    {
        ::explicit_bzero( buf.data(), buf.size() );
        return errno_status( Errc::Failed, "s2s_key_file: read failed", read_err );
    }
    if ( nread == 0u || nread > kMaxS2sKeyFileBytes )
    {
        ::explicit_bzero( buf.data(), buf.size() );
        return make_status( Errc::Invalid, "s2s_key_file: invalid key payload length" );
    }

    const Status pst = parse_companion_s2s_key_hex( std::string_view( buf.data(), nread ), out_key );
    ::explicit_bzero( buf.data(), buf.size() );
    return pst;
}

Status configure_voice_s2s_auth( VoiceDaemonConfig& cfg ) noexcept
{
    if ( !cfg.s2s_key_file.empty() )
    {
        CompanionS2sAuthKey tmp {};
        const Status kst = load_companion_s2s_key_file( cfg.s2s_key_file, tmp );
        if ( !kst.ok() )
        {
            scrub_companion_s2s_auth_key( tmp );
            return kst;
        }
        if ( cfg.enable_companion_s2s )
        {
            struct in_addr addr {};
            if ( !parse_strict_ipv4( cfg.companion_rx.bind_ip, addr ) )
            {
                scrub_companion_s2s_auth_key( tmp );
                return make_status( Errc::Invalid, "s2s_bind: invalid IPv4 address" );
            }
        }
        cfg.companion_rx.auth_key = tmp;
        cfg.companion_rx.require_auth = true;
        scrub_companion_s2s_auth_key( tmp );
        return {};
    }

    if ( !cfg.enable_companion_s2s )
        return {};

    struct in_addr addr {};
    if ( !parse_strict_ipv4( cfg.companion_rx.bind_ip, addr ) )
        return make_status( Errc::Invalid, "s2s_bind: invalid IPv4 address" );

    if ( !is_s2s_ipv4_loopback( cfg.companion_rx.bind_ip ) && !cfg.companion_rx.auth_key.configured )
        return make_status( Errc::Invalid, "non-loopback --s2s-bind requires --s2s-key-file" );
    return {};
}

bool parse_voice_float_threshold( const std::string_view text, float& out ) noexcept
{
    if ( text.empty() || text.size() > kMaxFloatTextBytes )
        return false;
    if ( std::isspace( static_cast<unsigned char>( text.front() ) ) != 0 )
        return false;
    std::array<char, kMaxFloatTextBytes + 1u> buf {};
    std::memcpy( buf.data(), text.data(), text.size() );
    buf[text.size()] = '\0';

    errno = 0;
    char* end = nullptr;
    const float val = std::strtof( buf.data(), &end );
    if ( errno != 0 || end != buf.data() + text.size() )
        return false;
    if ( !std::isfinite( val ) || val <= 0.0f || val > 1.0f )
        return false;
    out = val;
    return true;
}

bool decode_kws_score( const uint8_t* const out_data,
                       const std::size_t out_bytes,
                       const rknn_tensor::TensorDType out_dtype,
                       float& out_score ) noexcept
{
    if ( out_data == nullptr )
        return false;
    switch ( out_dtype )
    {
        case rknn_tensor::TensorDType::Fp32:
        {
            if ( out_bytes != sizeof( float ) )
                return false;
            float score = 0.0f;
            std::memcpy( &score, out_data, sizeof( float ) );
            if ( !std::isfinite( score ) )
                return false;
            out_score = score;
            return true;
        }
        case rknn_tensor::TensorDType::Fp16:
        {
            if ( out_bytes != sizeof( uint16_t ) )
                return false;
            uint16_t raw = 0u;
            std::memcpy( &raw, out_data, sizeof( raw ) );
            const float score = fp16_to_float( raw );
            if ( !std::isfinite( score ) )
                return false;
            out_score = score;
            return true;
        }
        case rknn_tensor::TensorDType::Int8:
        case rknn_tensor::TensorDType::Uint8:
        case rknn_tensor::TensorDType::Unknown:
        default:
            return false;
    }
}

bool evaluate_kws_wake( const uint8_t* const out_data,
                        const std::size_t out_bytes,
                        const rknn_tensor::TensorDType out_dtype,
                        const KwsWakeConfig& cfg,
                        const uint64_t mono_ns,
                        KwsWakeState& state ) noexcept
{
    if ( mono_ns == 0uLL )
        return false;
    if ( !std::isfinite( cfg.threshold ) || cfg.threshold <= 0.0f || cfg.threshold > 1.0f )
        return false;

    float score = 0.0f;
    if ( !decode_kws_score( out_data, out_bytes, out_dtype, score ) )
        return false;
    if ( !std::isfinite( score ) || score < 0.0f || score > 1.0f || score < cfg.threshold )
        return false;

    if ( state.has_wake )
    {
        if ( mono_ns < state.last_wake_ns )
            return false;
        if ( ( mono_ns - state.last_wake_ns ) < cfg.cooldown_ns )
            return false;
    }

    state.last_wake_ns = mono_ns;
    state.has_wake = true;
    return true;
}

Status init_voice_s2s_context( const VoiceDaemonConfig& cfg,
                               VoiceS2sContext& ctx,
                               const Log& log,
                               const PlaybackPcmOps* const ops_override,
                               const SpeexAecOps* const aec_ops_override ) noexcept
{
    shutdown_voice_s2s_context( ctx );
    if ( !cfg.enable_companion_s2s && cfg.latent_bank_path.empty() )
        return {};

    const Status vst = ctx.clean_vad.configure( cfg.alsa.vad );
    if ( !vst.ok() )
        return vst;

    const Status sst = ( ops_override != nullptr )
                           ? ctx.sink.open( cfg.playback, *ops_override, &ctx.aec_ref_ring, &ctx.aec_ref_mu, &log )
                           : ctx.sink.open_system( cfg.playback, &ctx.aec_ref_ring, &ctx.aec_ref_mu,
                                                   "libasound.so.2", &log );
    if ( !sst.ok() )
    {
        shutdown_voice_s2s_context( ctx );
        return sst;
    }

    const Status ast = ctx.arbiter.attach_sink( &ctx.sink );
    if ( !ast.ok() )
    {
        shutdown_voice_s2s_context( ctx );
        return ast;
    }

    const Status rx_st = open_voice_s2s_rx( cfg, ctx );
    if ( !rx_st.ok() )
    {
        shutdown_voice_s2s_context( ctx );
        return rx_st;
    }

    const Status aec_st = open_voice_aec( cfg, ctx, log, aec_ops_override );
    if ( !aec_st.ok() )
    {
        shutdown_voice_s2s_context( ctx );
        return aec_st;
    }

    ctx.active = true;
    if ( ctx.s2s_rx_active )
    {
        log.info() << "light-ai-voice: Companion S2S active on " << cfg.companion_rx.bind_ip << ':'
                   << ctx.rx.bound_port() << " -> " << cfg.playback.device
                   << " (aec=" << ( ctx.aec.initialized() ? "on" : "off" ) << ")\n";
    }
    else
    {
        log.info() << "light-ai-voice: Producer A playback active -> " << cfg.playback.device
                   << " (aec=" << ( ctx.aec.initialized() ? "on" : "off" ) << ")\n";
    }
    return {};
}

void clear_voice_aec_ref( VoiceS2sContext& ctx ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
    ctx.aec_ref_ring.clear();
}

void shutdown_voice_s2s_context( VoiceS2sContext& ctx ) noexcept
{
    ctx.rx.close();
    ctx.arbiter.detach_sink();
    ctx.sink.close();
    clear_voice_aec_ref( ctx );
    ctx.aec.shutdown();
    ctx.clean_vad.reset();
    ctx.jitter.reset();
    ctx.last_erle = AecErleStats {};
    ctx.barge_in = EchoRatioBargeInState {};
    ctx.aec_sync = AecSyncState {};
    ctx.aec_ref_dropped_slip = 0uLL;
    ctx.aec_frames_processed = 0uLL;
    ctx.aec_frames_bypassed = 0uLL;
    ctx.s2s_frames_dropped_busy = 0uLL;
    ctx.aec_consec_bypass_speaking = 0u;
    ctx.barge_in_until_ns = 0LL;
    ctx.next_playout_ns = 0LL;
    ctx.s2s_rx_active = false;
    ctx.active = false;
}

bool detect_capture_discontinuity( VoiceS2sContext& ctx, const AudioFrame& frame ) noexcept
{
    const bool mic_xrun = ( frame.flags & kAudioFlagRecoveredXrun ) != 0u;
    const bool mic_seq_gap =
        ( frame.seq > 0uLL ) && ctx.aec_sync.has_last_mic_seq && ( frame.seq != ( ctx.aec_sync.last_mic_seq + 1uLL ) );
    if ( mic_seq_gap )
    {
        const uint64_t lost =
            ( frame.seq > ctx.aec_sync.last_mic_seq ) ? ( frame.seq - ctx.aec_sync.last_mic_seq - 1uLL ) : 1uLL;
        ctx.aec_sync.capture_loss_count += lost;
    }
    if ( mic_xrun && !mic_seq_gap )
        ++ctx.aec_sync.capture_loss_count;
    if ( frame.seq > 0uLL )
    {
        ctx.aec_sync.last_mic_seq = frame.seq;
        ctx.aec_sync.has_last_mic_seq = true;
    }
    return mic_xrun || mic_seq_gap;
}

std::size_t read_atomic_pb_snap_and_trim_ring( VoiceS2sContext& ctx,
                                               PlaybackTimingSnapshot& pb_snap_out,
                                               uint64_t& slipped_out ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
    pb_snap_out = ctx.sink.timing_snapshot_under_ref_lock();
    const std::size_t max_ref_q =
        pb_snap_out.continuous ? kAecMaxRefQueueFrames : kAecMaxNonContinuousRefQueueFrames;
    AudioFrame discard {};
    while ( ctx.aec_ref_ring.size() > static_cast<int>( max_ref_q ) && ctx.aec_ref_ring.pop( discard ) )
        ++slipped_out;
    return static_cast<std::size_t>( std::max( ctx.aec_ref_ring.size(), 0 ) );
}

std::size_t sync_aec_discontinuities( VoiceS2sContext& ctx,
                                      const AudioFrame& frame,
                                      PlaybackTimingSnapshot& pb_snap_out ) noexcept
{
    uint64_t slipped = 0uLL;
    std::size_t ring_frames = read_atomic_pb_snap_and_trim_ring( ctx, pb_snap_out, slipped );
    ctx.aec_ref_dropped_slip += slipped;

    const bool pb_reopened = pb_snap_out.continuous && ( pb_snap_out.reopen_epoch != 0uLL ) &&
                             ( ctx.aec_sync.last_pb_reopen_epoch != 0uLL ) &&
                             ( pb_snap_out.reopen_epoch != ctx.aec_sync.last_pb_reopen_epoch );
    if ( ctx.aec_sync.last_pb_reopen_epoch == 0uLL && pb_snap_out.reopen_epoch != 0uLL )
        ctx.aec_sync.last_pb_reopen_epoch = pb_snap_out.reopen_epoch;

    const bool capture_disc = detect_capture_discontinuity( ctx, frame );
    if ( pb_reopened || capture_disc || ( slipped > 0uLL ) )
    {
        resync_voice_aec( ctx, pb_snap_out.reopen_epoch );
        const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
        pb_snap_out = ctx.sink.timing_snapshot_under_ref_lock();
        ring_frames = static_cast<std::size_t>( std::max( ctx.aec_ref_ring.size(), 0 ) );
    }
    return ring_frames;
}

bool should_discard_stale_post_resync_mic_frame( VoiceS2sContext& ctx,
                                                 const AudioFrame& frame,
                                                 const PlaybackTimingSnapshot& pb_snap,
                                                 const Log* const log ) noexcept
{
    if ( !pb_snap.continuous || pb_snap.last_writei_ns <= 0LL || frame.timestamp_ns <= 0LL )
        return false;
    const int64_t dt_ns = frame.timestamp_ns - pb_snap.last_writei_ns;
    if ( dt_ns >= -kAecMaxInitialAlignStaleNs && dt_ns <= kAecMaxInitialAlignStaleNs )
    {
        ctx.aec_sync.stale_post_resync_bypass_frames = 0u;
        ctx.aec_sync.stale_post_resync_gate_released = false;
        return false;
    }
    if ( !ctx.aec_sync.initial_align_pending || ctx.aec_sync.delay_est_valid ||
         dt_ns >= -kAecMaxInitialAlignStaleNs )
    {
        return false;
    }
    if ( ctx.aec_sync.stale_post_resync_gate_released )
        return false;
    if ( ctx.aec_sync.stale_post_resync_bypass_frames >= kAecMaxStalePostResyncBypassFrames )
    {
        ctx.aec_sync.stale_post_resync_gate_released = true;
        log_aec_stale_gate_released( ctx, dt_ns, log );
        return false;
    }
    ++ctx.aec_sync.stale_post_resync_bypass_frames;
    ctx.aec_sync.last_bypass_was_stale_post_resync = true;
    return true;
}

bool should_bypass_silent_ref( VoiceS2sContext& ctx, const bool is_zero_ref, const bool speaking ) noexcept
{
    if ( !is_zero_ref )
    {
        ctx.aec_sync.consec_zero_ref_frames = 0u;
        return false;
    }
    if ( ctx.aec_sync.consec_zero_ref_frames < std::numeric_limits<uint32_t>::max() )
        ++ctx.aec_sync.consec_zero_ref_frames;
    return !speaking && ( ctx.aec_sync.consec_zero_ref_frames >= kAecSilentRefBypassFrames );
}

bool bypass_voice_aec_frame( VoiceS2sContext& ctx, const bool raw_vad, bool& out_clean_vad_active ) noexcept
{
    ++ctx.aec_frames_bypassed;
    out_clean_vad_active = raw_vad;
    return false;
}

bool process_voice_aec_frame( VoiceS2sContext& ctx,
                              const VoiceDaemonConfig& cfg,
                              AudioFrame& frame,
                              bool& out_clean_vad_active,
                              const bool speaking,
                              const Log* const log ) noexcept
{
    const bool raw_vad = ( frame.vad_active != 0u );
    const float raw_mic_rms = ( frame.sample_count == kAudioFrameSamples )
                                  ? compute_rms_i16( frame.pcm.data(), kAudioFrameSamples )
                                  : 0.0f;
    ctx.barge_in.last_mic_rms = raw_mic_rms;
    ctx.barge_in.last_clean_rms = raw_mic_rms;
    ctx.barge_in.last_ref_rms = 0.0f;
    ctx.aec_sync.last_bypass_was_stale_post_resync = false;

    if ( !ctx.active || !ctx.aec.initialized() || frame.sample_count != kAudioFrameSamples )
        return bypass_voice_aec_frame( ctx, raw_vad, out_clean_vad_active );

    PlaybackTimingSnapshot pb_snap {};
    const std::size_t ring_frames = sync_aec_discontinuities( ctx, frame, pb_snap );
    if ( should_discard_stale_post_resync_mic_frame( ctx, frame, pb_snap, log ) )
        return bypass_voice_aec_frame( ctx, false, out_clean_vad_active );
    update_aec_subframe_lag( ctx, frame, pb_snap, ring_frames );

    std::array<int16_t, kAudioFrameSamples> ref_pcm {};
    bool is_zero_ref = false;
    if ( !pop_aec_ref_with_servo( ctx, ref_pcm, is_zero_ref, log ) )
    {
        if ( speaking && !ctx.aec_sync.ref_underrun_resynced )
        {
            ctx.aec_sync.ref_underrun_resynced = true;
            resync_voice_aec( ctx, pb_snap.reopen_epoch );
        }
        return bypass_voice_aec_frame( ctx, raw_vad, out_clean_vad_active );
    }
    ctx.aec_sync.ref_underrun_resynced = false;

    if ( should_bypass_silent_ref( ctx, is_zero_ref, speaking ) )
        return bypass_voice_aec_frame( ctx, raw_vad, out_clean_vad_active );

    ctx.barge_in.last_ref_rms = is_zero_ref ? 0.0f : compute_rms_i16( ref_pcm.data(), kAudioFrameSamples );
    std::array<int16_t, kAudioFrameSamples> clean_pcm {};
    AecErleStats erle_stats {};
    const Status st = ctx.aec.cancel_monitored( frame.pcm.data(), ref_pcm.data(), clean_pcm.data(),
                                                kAudioFrameSamples, cfg.aec_erle, erle_stats );
    if ( !st.ok() )
        return bypass_voice_aec_frame( ctx, raw_vad, out_clean_vad_active );

    update_clean_yhat_corr( ctx.barge_in, frame.pcm, clean_pcm, cfg.barge_in );
    frame.pcm = clean_pcm;
    ctx.last_erle = erle_stats;
    if ( erle_stats.reset_triggered )
        reset_barge_in_gain_state( ctx.barge_in );
    ctx.barge_in.last_clean_rms = compute_rms_i16( frame.pcm.data(), kAudioFrameSamples );
    ++ctx.aec_frames_processed;

    VadDecision clean_dec {};
    if ( ctx.clean_vad.process_frame( frame.pcm.data(), kAudioFrameSamples, clean_dec ).ok() )
    {
        frame.energy_mean_sq = clean_dec.energy_mean_sq;
        frame.vad_active = clean_dec.speech_active ? static_cast<uint8_t>( 1u ) : static_cast<uint8_t>( 0u );
        out_clean_vad_active = clean_dec.speech_active;
        return true;
    }
    out_clean_vad_active = raw_vad;
    return true;
}

bool is_valid_barge_in_echo_config( const BargeInEchoConfig& cfg ) noexcept
{
    const bool floats_finite = std::isfinite( cfg.echo_ratio ) && std::isfinite( cfg.raw_echo_ratio ) &&
                               std::isfinite( cfg.unconverged_echo_ratio ) && std::isfinite( cfg.min_clean_rms ) &&
                               std::isfinite( cfg.gain_min_ref_rms ) && std::isfinite( cfg.gain_energy_alpha ) &&
                               std::isfinite( cfg.gain_min_ratio ) && std::isfinite( cfg.gain_max_ratio ) &&
                               std::isfinite( cfg.min_verified_erle_db ) &&
                               std::isfinite( cfg.mic_echo_verify_ratio ) &&
                               std::isfinite( cfg.rho_echo_jump_thresh ) && std::isfinite( cfg.rho_ema_alpha ) &&
                               std::isfinite( cfg.rho_gain_alpha ) && std::isfinite( cfg.rho_min_yhat_rms );
    if ( !floats_finite )
        return false;
    const bool ratios_ok = ( cfg.echo_ratio > 0.0f ) && ( cfg.echo_ratio < 1.0f ) && ( cfg.raw_echo_ratio > 1.0f ) &&
                           ( cfg.unconverged_echo_ratio > 1.0f ) && ( cfg.mic_echo_verify_ratio > 1.0f ) &&
                           ( cfg.min_verified_erle_db > 0.0f ) && ( cfg.min_clean_rms >= 0.0f ) &&
                           ( cfg.gain_min_ref_rms > 0.0f );
    const bool gain_ok = ( cfg.gain_min_ratio > 0.0f ) && ( cfg.gain_max_ratio >= cfg.gain_min_ratio ) &&
                         ( cfg.gain_energy_alpha > 0.0f ) && ( cfg.gain_energy_alpha <= 1.0f ) &&
                         ( cfg.consec_frames > 0u ) && ( cfg.warmup_frames > 0u );
    const bool rho_ok = ( cfg.rho_echo_jump_thresh > 0.0f ) && ( cfg.rho_echo_jump_thresh < 1.0f ) &&
                        ( cfg.rho_ema_alpha > 0.0f ) && ( cfg.rho_ema_alpha <= 1.0f ) &&
                        ( cfg.rho_gain_alpha > 0.0f ) && ( cfg.rho_gain_alpha <= 1.0f ) &&
                        ( cfg.rho_min_yhat_rms >= 0.0f );
    return ratios_ok && gain_ok && rho_ok;
}

bool should_trigger_post_aec_barge_in( VoiceS2sContext& ctx,
                                       const bool speaking,
                                       const bool aec_processed,
                                       const bool vad_active,
                                       const BargeInEchoConfig& cfg,
                                       const int64_t now_ns ) noexcept
{
    if ( !speaking )
    {
        ctx.aec_consec_bypass_speaking = 0u;
        reset_barge_in_utterance_state( ctx.barge_in );
        return false;
    }
    if ( ctx.barge_in.speech_start_ns == 0LL && now_ns > 0LL )
    {
        ctx.barge_in.speech_start_ns = now_ns;
        ctx.barge_in.last_telemetry = {};
    }
    if ( !ctx.active || !ctx.aec.initialized() || !is_valid_barge_in_echo_config( cfg ) )
    {
        ctx.aec_consec_bypass_speaking = 0u;
        ctx.barge_in.consec_hits = 0u;
        ctx.barge_in.last_telemetry = {};
        return false;
    }
    if ( aec_processed )
        return eval_aec_barge_in( ctx, cfg, now_ns );
    if ( ctx.aec_sync.last_bypass_was_stale_post_resync )
    {
        ctx.barge_in.consec_hits = 0u;
        return false;
    }
    return eval_raw_fallback_barge_in( ctx, vad_active, cfg, now_ns );
}

void note_speech_aec_unavailable_once( const bool speaking,
                                       const VoiceS2sContext& ctx,
                                       bool& warned_for_utterance,
                                       const Log& log ) noexcept
{
    if ( !speaking )
    {
        warned_for_utterance = false;
        return;
    }
    if ( ( ctx.active && ctx.aec.initialized() ) || warned_for_utterance )
        return;
    warned_for_utterance = true;
    log.warn() << "light-ai-voice: AEC unavailable during speech; barge-in suppressed\n";
}

bool handle_voice_vad_wake_event( const bool speaking,
                                  CuriosityClient& curio,
                                  const platform::EventFd& vad_wake_efd,
                                  const uint64_t mono_ns ) noexcept
{
    vad_wake_efd.drain();
    if ( speaking )
        return false;
    static_cast<void>( curio.send_abort_all( mono_ns, CurioAbortReason::VadSpeech ) );
    return true;
}

void abort_s2s_on_barge_in( VoiceS2sContext& ctx, const int64_t now_ns ) noexcept
{
    if ( !ctx.active )
        return;
    const ArbiterState st = ctx.arbiter.state();
    if ( st != ArbiterState::Suppressed && st != ArbiterState::BargeInCooldown )
        static_cast<void>( ctx.arbiter.trigger_barge_in( now_ns ) );
    if ( !ctx.sink.is_continuous() )
        clear_voice_aec_ref( ctx );
    ctx.clean_vad.reset();
    ctx.aec_consec_bypass_speaking = 0u;
    reset_barge_in_utterance_state( ctx.barge_in );
    ctx.jitter.reset();
    ctx.next_playout_ns = 0LL;
    ctx.barge_in_until_ns = saturating_add_i64( now_ns, kVoiceBargeInCooldownNs );
}

void sync_voice_arbiter_policy( VoiceS2sContext& ctx,
                                const CoreIpcVoiceTickState& ipc_st,
                                const bool barge_in_event,
                                const int64_t now_ns,
                                const Log& log ) noexcept
{
    if ( !ctx.active )
        return;

    // Expire barge-in cooldown BEFORE applying suppression so suppression always dominates playout.
    if ( !barge_in_event && ctx.arbiter.state() == ArbiterState::BargeInCooldown &&
         now_ns >= ctx.barge_in_until_ns )
    {
        ctx.arbiter.clear_barge_in();
        ctx.barge_in_until_ns = 0LL;
    }

    const VoiceSuppressionPolicy policy = make_suppression_policy( ipc_st );
    const Status sup_st = ctx.arbiter.update_suppression( policy, now_ns );
    if ( !sup_st.ok() )
        log.warn() << "light-ai-voice: S2S suppression update failed: " << sup_st << '\n';

    if ( barge_in_event && ctx.arbiter.state() != ArbiterState::BargeInCooldown &&
         ctx.arbiter.state() != ArbiterState::Suppressed )
        abort_s2s_on_barge_in( ctx, now_ns );
}

void step_companion_s2s( VoiceS2sContext& ctx,
                         const CoreIpcVoiceTickState& ipc_st,
                         const bool barge_in_event,
                         const int64_t now_ns,
                         const Log& log,
                         const bool sync_policy ) noexcept
{
    if ( !ctx.active )
        return;

    // Drain socket first so stale pre-barge-in / pre-suppression datagrams are discarded cleanly.
    if ( ctx.rx.is_open() )
    {
        const Status rx_st = ctx.rx.poll_receive( ctx.jitter, now_ns );
        if ( !rx_st.ok() )
            log.warn() << "light-ai-voice: S2S UDP receive error: " << rx_st << '\n';
    }

    if ( sync_policy )
        sync_voice_arbiter_policy( ctx, ipc_st, barge_in_event, now_ns, log );

    const VoiceSuppressionPolicy policy = make_suppression_policy( ipc_st );
    const ArbiterState st = ctx.arbiter.state();
    if ( is_companion_suppressed( policy ) || st == ArbiterState::BargeInCooldown ||
         st == ArbiterState::Suppressed )
    {
        if ( !ctx.sink.is_continuous() )
            clear_voice_aec_ref( ctx );
        ctx.clean_vad.reset();
        ctx.aec_consec_bypass_speaking = 0u;
        reset_barge_in_utterance_state( ctx.barge_in );
        ctx.jitter.reset();
        ctx.next_playout_ns = 0LL;
        return;
    }
    if ( ctx.s2s_rx_active )
        play_one_s2s_frame( ctx, now_ns, log );
}

Status init_voice_latent_context( const VoiceDaemonConfig& cfg,
                                  VoiceLatentContext& ctx,
                                  const Log& log ) noexcept
{
    if ( cfg.latent_bank_path.empty() )
    {
        shutdown_voice_latent_context( ctx, 0uLL );
        return {};
    }
    try
    {
        const Status st = ctx.bank.load_from_file( cfg.latent_bank_path );
        if ( !st.ok() )
            return st;
        ctx.batch_cache.reset();
        ctx.istft.reset();
        ctx.hop_buf.fill( 0.0f );
        ctx.next_hop_ns = 0LL;
        ctx.active_gen_id = 0u;
        log.info() << "light-ai-voice: VoiceLatentBank loaded from " << cfg.latent_bank_path
                   << " (slots=" << ctx.bank.slot_count() << ")\n";
        ctx.active = true;
        return {};
    }
    catch ( const std::exception& )
    {
        return make_status( Errc::Failed, "latent_bank_load_exception" );
    }
}

void abort_voice_latent_utterance( VoiceLatentContext& ctx, const uint64_t now_ns ) noexcept
{
    ctx.bank.abort_utterance( now_ns );
    ctx.batch_cache.reset();
    ctx.istft.reset();
    ctx.next_hop_ns = 0LL;
    ctx.active_gen_id = 0u;
}

void shutdown_voice_latent_context( VoiceLatentContext& ctx, const uint64_t now_ns ) noexcept
{
    abort_voice_latent_utterance( ctx, now_ns );
    ctx.hop_buf.fill( 0.0f );
    ctx.synth_fn = nullptr;
    ctx.window_synth_fn = nullptr;
    ctx.window_batch_frames = 0u;
    ctx.synth_ctx = nullptr;
    ctx.active = false;
}

Status step_voice_latent_bank( VoiceLatentContext& ctx,
                               VoiceS2sContext& s2s,
                               const CoreIpcVoiceTickState& ipc_st,
                               const bool barge_in_event,
                               const uint64_t now_ns,
                               const Log& log ) noexcept
{
    if ( !ctx.active || !ctx.bank.loaded() || !s2s.active )
        return {};

    const int64_t now_i64 = to_i64_ns_clamped( now_ns );
    const VoiceSuppressionPolicy policy = make_suppression_policy( ipc_st );
    const ArbiterState arb_st = s2s.arbiter.state();
    const bool blocked = barge_in_event || is_companion_suppressed( policy ) ||
                         arb_st == ArbiterState::Suppressed || arb_st == ArbiterState::BargeInCooldown;
    if ( blocked )
    {
        abort_voice_latent_utterance( ctx, now_ns );
        if ( barge_in_event && arb_st != ArbiterState::BargeInCooldown && arb_st != ArbiterState::Suppressed )
            abort_s2s_on_barge_in( s2s, now_i64 );
        if ( !barge_in_event && arb_st == ArbiterState::PlayingA )
            static_cast<void>( s2s.arbiter.finish_producer_a( now_i64 ) );
        return {};
    }

    if ( !ctx.bank.utterance_active() && ipc_st.has_curator_directive )
    {
        const Status beg_st = try_begin_producer_a_utterance( ctx, ipc_st, now_ns, log );
        if ( !beg_st.ok() )
            return beg_st;
    }
    if ( !ctx.bank.utterance_active() )
        return {};
    if ( !has_producer_a_synth( ctx ) )
    {
        abort_voice_latent_utterance( ctx, now_ns );
        static_cast<void>( s2s.arbiter.finish_producer_a( now_i64 ) );
        return make_status( Errc::Absent, "vocos_synth_unavailable" );
    }
    return run_producer_a_hop( ctx, s2s, now_ns, now_i64, log );
}

bool validate_voice_backup_config( const VoiceDaemonConfig& cfg, const Log& log ) noexcept
{
    const bool has_state = !cfg.bion_state_dir.empty();
    const bool has_backup = !cfg.emmc_backup_dir.empty();
    const bool has_episodic = !cfg.episodic_db_path.empty();
    if ( has_state && has_backup && has_episodic )
    {
        return true;
    }
    log.warn() << "light-ai-voice: eMMC backup worker disabled (missing"
               << ( has_state ? "" : " --bio-state-dir" )
               << ( has_backup ? "" : " --bio-backup-dir" )
               << ( has_episodic ? "" : " --episodic-db" ) << ")\n";
    return false;
}

bool apply_voice_kws_model_option( const std::string_view value, VoiceNpuConfig& cfg )
{
    if ( value.empty() )
        return false;
    cfg.kws_model_path = std::string( value );
    return true;
}

}  // namespace light_ai::audio
