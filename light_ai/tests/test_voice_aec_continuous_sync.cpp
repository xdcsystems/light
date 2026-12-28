// SPDX-License-Identifier: MIT
// tests/test_voice_aec_continuous_sync.cpp
// PR-FIX-08b tests: continuous ALSA playback feeder, sub-frame lag estimator, +/-1 sample zero-ref
// drift servo, 16-phrase <= 0.25 ms parabolic cross-correlation SLA, unified resync epoch,
// 200 ms main-loop stall immunity, B5 silent-ref tail bypass, and Entry 083 telemetry counters.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <poll.h>
#include <sstream>
#include <vector>

#include "audio/alsa_playback.hpp"
#include "audio/voice_daemon_config.hpp"
#include "audio/voice_daemon_helpers.hpp"
#include "check.hpp"
#include "core/audio_ring.hpp"
#include "core/log.hpp"
#include "core/spsc_ring.hpp"
#include "platform/event_fd.hpp"
#include "platform/pi_mutex.hpp"
#include "suites.hpp"

namespace
{

using light_ai::audio::AlsaPlaybackConfig;
using light_ai::audio::AlsaPlaybackSink;
using light_ai::audio::AudioFrame;
using light_ai::audio::AudioRing;
using light_ai::audio::FadeCurve;
using light_ai::audio::kAecMaxRefQueueFrames;
using light_ai::audio::kAecSilentRefBypassFrames;
using light_ai::audio::kAecTargetRefQueueFrames;
using light_ai::audio::kAudioFlagRecoveredXrun;
using light_ai::audio::kAudioFrameSamples;
using light_ai::audio::kPlaybackFeederChunk24k;
using light_ai::audio::kPlaybackFeederChunk48k;
using light_ai::audio::PlaybackPcmOps;
using light_ai::audio::SpeexAecOps;
using light_ai::audio::VoiceDaemonConfig;
using light_ai::audio::VoiceS2sContext;

constexpr int64_t kFrameNs = 10000000LL;  // 10 ms

struct MockContinuousPcm
{
    mutable light_ai::platform::PiMutex mu {};
    std::atomic<int64_t> now_ns { 1000000000LL };
    std::atomic<uint64_t> open_calls { 0uLL };
    std::atomic<uint64_t> close_calls { 0uLL };
    std::atomic<uint64_t> drop_calls { 0uLL };
    std::atomic<uint64_t> drain_calls { 0uLL };
    std::atomic<uint64_t> write_calls { 0uLL };
    std::atomic<long> delay_frames_48k { 480 };
    std::atomic<int> delay_rc { 0 };
    std::atomic<int> inject_epipe_once { 0 };
    std::atomic<int> inject_write_error { 0 };
    std::atomic<long> partial_write_once { 0 };
    std::atomic<int> after_partial_error { 0 };
    std::atomic<bool> fail_open { false };
    std::atomic<int> inject_estrpipe_once { 0 };
    std::atomic<uint64_t> resume_calls { 0uLL };
    std::atomic<uint64_t> notify_at_writes { 0uLL };
    void ( *on_post_reopen_write )( void* user_ctx ) = nullptr;
    void* on_post_reopen_user = nullptr;
    bool post_reopen_armed = false;
    light_ai::platform::EventFd* notify_efd = nullptr;
    bool record_samples = true;
    bool advance_clock_on_write = false;
    std::vector<int16_t> played_48k {};
    int dummy_handle = 1;
};

struct MockContinuousPcmCtx
{
    MockContinuousPcm* dev = nullptr;
};

MockContinuousPcm* as_pcm( const void* const ctx ) noexcept
{
    return static_cast<const MockContinuousPcmCtx*>( ctx )->dev;
}

int mp_open( const void* const ctx, void** const pcm_out, const char*, const int, const int ) noexcept
{
    MockContinuousPcm* const dev = as_pcm( ctx );
    dev->open_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    if ( dev->fail_open.load( std::memory_order_acquire ) )
    {
        return -ENODEV;
    }
    *pcm_out = &dev->dummy_handle;
    return 0;
}

int mp_close( const void* const ctx, void* ) noexcept
{
    as_pcm( ctx )->close_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    return 0;
}

int mp_set_params( const void*, void*, const int, const int, const unsigned int, const unsigned int, const int,
                   const unsigned int ) noexcept
{
    return 0;
}

int mp_prepare( const void*, void* ) noexcept
{
    return 0;
}

long mp_writei( const void* const ctx, void*, const void* const buf, const unsigned long frames ) noexcept
{
    MockContinuousPcm* const dev = as_pcm( ctx );
    if ( dev->post_reopen_armed && frames == kPlaybackFeederChunk48k && dev->on_post_reopen_write != nullptr )
    {
        dev->post_reopen_armed = false;
        dev->on_post_reopen_write( dev->on_post_reopen_user );
    }
    int expected = 1;
    if ( dev->inject_epipe_once.compare_exchange_strong( expected, 0, std::memory_order_acq_rel ) )
    {
        if ( dev->on_post_reopen_write != nullptr )
            dev->post_reopen_armed = true;
        return -EPIPE;
    }
    int exp_strpipe = 1;
    if ( dev->inject_estrpipe_once.compare_exchange_strong( exp_strpipe, 0, std::memory_order_acq_rel ) )
    {
        return -ESTRPIPE;
    }
    const long partial = dev->partial_write_once.exchange( 0, std::memory_order_acq_rel );
    if ( partial > 0 && static_cast<unsigned long>( partial ) < frames )
    {
        const int next_err = dev->after_partial_error.exchange( 0, std::memory_order_acq_rel );
        if ( next_err != 0 )
            dev->inject_write_error.store( next_err, std::memory_order_release );
        dev->write_calls.fetch_add( 1uLL, std::memory_order_acq_rel );
        return partial;
    }
    const int err = dev->inject_write_error.load( std::memory_order_acquire );
    if ( err != 0 )
    {
        return err;
    }
    if ( dev->advance_clock_on_write )
    {
        dev->now_ns.fetch_add( kFrameNs, std::memory_order_relaxed );
    }
    if ( dev->record_samples && buf != nullptr )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( dev->mu );
        const int16_t* const s = static_cast<const int16_t*>( buf );
        dev->played_48k.insert( dev->played_48k.end(), s, s + frames );
    }
    const uint64_t total_w = dev->write_calls.fetch_add( 1uLL, std::memory_order_acq_rel ) + 1uLL;
    const uint64_t target = dev->notify_at_writes.load( std::memory_order_acquire );
    if ( target > 0uLL && total_w >= target && dev->notify_efd != nullptr )
    {
        dev->notify_efd->signal();
    }
    return static_cast<long>( frames );
}

int mp_drop( const void* const ctx, void* ) noexcept
{
    as_pcm( ctx )->drop_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    return 0;
}

int mp_drain( const void* const ctx, void* ) noexcept
{
    as_pcm( ctx )->drain_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    return 0;
}

int mp_resume( const void* const ctx, void* ) noexcept
{
    as_pcm( ctx )->resume_calls.fetch_add( 1uLL, std::memory_order_relaxed );
    return 0;
}

int mp_delay( const void* const ctx, void*, long* const delayp ) noexcept
{
    const MockContinuousPcm* const dev = as_pcm( ctx );
    const int rc = dev->delay_rc.load( std::memory_order_acquire );
    if ( rc != 0 )
        return rc;
    *delayp = dev->delay_frames_48k.load( std::memory_order_relaxed );
    return 0;
}

int64_t mp_now_ns( const void* const ctx ) noexcept
{
    return as_pcm( ctx )->now_ns.load( std::memory_order_relaxed );
}

PlaybackPcmOps make_continuous_ops( const MockContinuousPcmCtx& ctx ) noexcept
{
    PlaybackPcmOps ops {};
    ops.ctx = &ctx;
    ops.open = &mp_open;
    ops.close = &mp_close;
    ops.set_params = &mp_set_params;
    ops.prepare = &mp_prepare;
    ops.writei = &mp_writei;
    ops.drop = &mp_drop;
    ops.drain = &mp_drain;
    ops.delay = &mp_delay;
    ops.resume = &mp_resume;
    ops.now_ns = &mp_now_ns;
    return ops;
}

struct MockAecRecorder
{
    uint64_t cancel_calls = 0uLL;
    uint64_t reset_calls = 0uLL;
    bool capture_streams = false;
    std::vector<int16_t> mic_log {};
    std::vector<int16_t> ref_log {};
    int dummy_state = 1;
};

struct MockAecCtx
{
    MockAecRecorder* rec = nullptr;
};

const MockAecCtx* as_aec( const void* const ctx ) noexcept
{
    return static_cast<const MockAecCtx*>( ctx );
}

void* ma_init( const void* const ctx, const int, const int ) noexcept
{
    return &as_aec( ctx )->rec->dummy_state;
}

void ma_destroy( const void*, void* ) noexcept
{
}

void ma_cancel( const void* const ctx,
                void*,
                const int16_t* const rec,
                const int16_t* const play,
                int16_t* const out ) noexcept
{
    MockAecRecorder* const r = as_aec( ctx )->rec;
    ++r->cancel_calls;
    if ( r->capture_streams )
    {
        r->mic_log.insert( r->mic_log.end(), rec, rec + kAudioFrameSamples );
        r->ref_log.insert( r->ref_log.end(), play, play + kAudioFrameSamples );
    }
    for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
    {
        out[i] = static_cast<int16_t>( rec[i] / 4 );
    }
}

void ma_reset( const void* const ctx, void* ) noexcept
{
    ++as_aec( ctx )->rec->reset_calls;
}

int ma_ctl( const void*, void*, const int, void* ) noexcept
{
    return 0;
}

SpeexAecOps make_mock_aec_ops( const MockAecCtx& ctx ) noexcept
{
    SpeexAecOps ops {};
    ops.ctx = &ctx;
    ops.state_init = &ma_init;
    ops.state_destroy = &ma_destroy;
    ops.cancellation = &ma_cancel;
    ops.state_reset = &ma_reset;
    ops.ctl = &ma_ctl;
    return ops;
}

VoiceDaemonConfig make_continuous_cfg( const bool manual_step ) noexcept
{
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.companion_rx.port = 0u;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = manual_step;
    cfg.playback.fade_samples = 360u;
    cfg.playback.fade_curve = FadeCurve::RaisedCosine;
    return cfg;
}

struct LagEstimate
{
    double lag = 0.0;
    double peak = 0.0;
};

// Sub-sample cross-correlation lag estimator with parabolic peak interpolation (< 1 sample precision).
// Returns lag L such that mic[n] ~= ref[n - L], along with the peak correlation value.
LagEstimate estimate_subsample_lag_samples( const std::vector<int16_t>& mic,
                                            const std::vector<int16_t>& ref,
                                            const std::size_t start,
                                            const std::size_t len,
                                            const int min_lag,
                                            const int max_lag ) noexcept
{
    double best_val = -1e30;
    int best_lag = min_lag;
    const std::size_t n_lags =
        static_cast<std::size_t>( static_cast<int64_t>( max_lag ) - static_cast<int64_t>( min_lag ) + 1LL );
    std::vector<double> corr( n_lags, 0.0 );
    for ( int lag = min_lag; lag <= max_lag; ++lag )
    {
        double sum = 0.0;
        for ( std::size_t i = 0u; i < len; ++i )
        {
            const int ref_idx = static_cast<int>( start + i ) - lag;
            if ( ref_idx < 0 || static_cast<std::size_t>( ref_idx ) >= ref.size() )
                continue;
            sum += static_cast<double>( mic[start + i] ) * static_cast<double>( ref[static_cast<std::size_t>( ref_idx )] );
        }
        const std::size_t k = static_cast<std::size_t>( lag - min_lag );
        corr[k] = sum;
        if ( sum > best_val )
        {
            best_val = sum;
            best_lag = lag;
        }
    }
    const std::size_t k_best = static_cast<std::size_t>( best_lag - min_lag );
    if ( k_best == 0u || ( k_best + 1u ) >= corr.size() )
    {
        return { static_cast<double>( best_lag ), best_val };
    }
    const double y0 = corr[k_best - 1u];
    const double y1 = corr[k_best];
    const double y2 = corr[k_best + 1u];
    const double denom = y0 - ( 2.0 * y1 ) + y2;
    if ( std::abs( denom ) < 1e-9 )
    {
        return { static_cast<double>( best_lag ), best_val };
    }
    const double delta = std::clamp( 0.5 * ( y0 - y2 ) / denom, -0.5, 0.5 );
    return { static_cast<double>( best_lag ) + delta, best_val };
}

float lcg_speech_sample( uint32_t& state ) noexcept
{
    state = ( state * 1664525u ) + 1013904223u;
    const int32_t centered = static_cast<int32_t>( ( state >> 16u ) & 0xFFFFu ) - 32768;
    return static_cast<float>( centered ) / 65536.0f;
}

void test_spsc_ring_and_continuous_barge_in_zero_reopen( TestRun& t )
{
    SpscRing<float, 16u> ring {};
    std::array<float, 10u> in {};
    std::array<float, 10u> out {};
    for ( std::size_t i = 0u; i < in.size(); ++i )
        in[i] = static_cast<float>( i + 1u );
    CHECK_EQ( t, ring.push_n( in.data(), 10u ), 10u );
    CHECK_EQ( t, ring.push_n( in.data(), 10u ), 6u );
    CHECK_EQ( t, ring.pop_n( out.data(), 10u ), 10u );
    CHECK_EQ( t, out[0], 1.0f );
    CHECK_EQ( t, out[9], 10.0f );
    ring.discard_all();
    CHECK_EQ( t, ring.size_approx(), 0u );

    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.advance_clock_on_write = true;
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackConfig cfg {};
    cfg.continuous_stream = true;
    cfg.manual_feeder_step = true;
    cfg.fade_samples = 360u;

    AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_continuous_ops( pcm_ctx ), &ref_ring, &ref_mu ).ok() );
    CHECK( t, sink.is_continuous() );
    CHECK_EQ( t, dev.open_calls.load(), 1uLL );

    std::array<float, kPlaybackFeederChunk24k * 3u> tone {};
    tone.fill( 0.5f );
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, sink.drain().ok() );
    CHECK_EQ( t, dev.open_calls.load(), 1uLL );
    CHECK_EQ( t, dev.close_calls.load(), 0uLL );
    CHECK_EQ( t, dev.drain_calls.load(), 0uLL );

    CHECK( t, sink.barge_in_abort().ok() );
    CHECK_EQ( t, dev.open_calls.load(), 1uLL );
    CHECK_EQ( t, dev.drop_calls.load(), 0uLL );
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, sink.step_continuous_feeder_once() );

    // After in-stream fade (360 samples < 480 chunk), next chunk must be exact zeros.
    const std::size_t n = dev.played_48k.size();
    CHECK( t, n >= ( kPlaybackFeederChunk48k * 3u ) );
    bool tail_all_zero = true;
    for ( std::size_t i = n - kPlaybackFeederChunk48k; i < n; ++i )
    {
        if ( dev.played_48k[i] != 0 )
            tail_all_zero = false;
    }
    CHECK( t, tail_all_zero );
    sink.close();
}

bool verify_stall_silence_range( const std::vector<int16_t>& played,
                                 const std::size_t begin_idx,
                                 const std::size_t end_idx ) noexcept
{
    if ( end_idx <= begin_idx || end_idx > played.size() )
        return false;
    for ( std::size_t i = begin_idx; i < end_idx; ++i )
    {
        if ( played[i] != 0 )
            return false;
    }
    return true;
}

void test_200ms_main_loop_stall_real_feeder_thread( TestRun& t )
{
    light_ai::platform::EventFd done_efd {};
    CHECK( t, done_efd.open() );
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.record_samples = true;
    dev.played_48k.reserve( 65536u );
    dev.advance_clock_on_write = true;
    dev.notify_efd = &done_efd;
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackConfig cfg {};
    cfg.continuous_stream = true;
    cfg.manual_feeder_step = false;

    AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_continuous_ops( pcm_ctx ), &ref_ring, &ref_mu ).ok() );

    // Main loop writes phrase 1 (20 ms), then "stalls" (stops writing) for >= 30 feeder ticks (>= 300 ms).
    std::array<float, kPlaybackFeederChunk24k * 2u> phrase {};
    phrase.fill( 0.25f );
    CHECK( t, sink.write_24k_float( phrase.data(), phrase.size() ).ok() );
    CHECK( t, sink.drain().ok() );
    const uint64_t start_writes = dev.write_calls.load( std::memory_order_acquire );
    dev.notify_at_writes.store( start_writes + 32uLL, std::memory_order_release );
    if ( dev.write_calls.load( std::memory_order_acquire ) < ( start_writes + 32uLL ) )
    {
        pollfd pfd {};
        pfd.fd = done_efd.fd();
        pfd.events = POLLIN;
        static_cast<void>( ::poll( &pfd, 1u, 5000 ) );
    }
    dev.notify_at_writes.store( 0uLL, std::memory_order_release );
    const uint64_t end_writes = dev.write_calls.load( std::memory_order_acquire );
    CHECK( t, ( end_writes - start_writes ) >= 30uLL );
    CHECK_EQ( t, sink.xrun_count(), 0uLL );
    CHECK_EQ( t, dev.open_calls.load(), 1uLL );

    // Verify exact zeros written to ALSA during >= 200 ms of the stall (after phrase + filter tail).
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( dev.mu );
        const std::size_t stall_begin = static_cast<std::size_t>( start_writes + 6uLL ) * kPlaybackFeederChunk48k;
        const std::size_t stall_end = stall_begin + ( 20u * kPlaybackFeederChunk48k );
        CHECK( t, verify_stall_silence_range( dev.played_48k, stall_begin, stall_end ) );
    }

    // Verify matching silence frames pushed into AEC ref ring during the stall.
    uint64_t pushed_refs = 0uLL;
    uint32_t zero_ref_frames = 0u;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ref_mu );
        pushed_refs = ref_ring.pushed_count();
        AudioFrame rf {};
        while ( ref_ring.pop( rf ) )
        {
            const bool all_zero = std::all_of( rf.pcm.begin(), rf.pcm.end(),
                                               []( const int16_t s ) noexcept { return s == 0; } );
            if ( all_zero )
                ++zero_ref_frames;
        }
    }
    CHECK( t, pushed_refs >= 30uLL );
    CHECK( t, zero_ref_frames >= 20u );

    // Concurrent barge-in abort while feeder thread is running.
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK_EQ( t, dev.open_calls.load(), 1uLL );
    CHECK_EQ( t, dev.drop_calls.load(), 0uLL );
    sink.clear_barge_in();
    CHECK( t, sink.write_24k_float( phrase.data(), phrase.size() ).ok() );
    sink.close();
}

void test_subframe_3ms_phase_shift_unchanged_frame_count( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.record_samples = false;
    dev.delay_frames_48k.store( 1920, std::memory_order_relaxed );
    MockAecRecorder rec {};
    const MockAecCtx aec_ctx { &rec };
    const PlaybackPcmOps pb_ops = make_continuous_ops( pcm_ctx );
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream oss {};
    const Log log( oss, oss, Log::Level::Error );

    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    // Pre-fill 2 target ref frames (320 samples).
    int64_t t_ns = 1000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    t_ns += kFrameNs;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );

    uint64_t mic_seq = 1uLL;
    bool clean_vad = false;
    // Stabilize at 0 ms phase shift.
    for ( int i = 0; i < 10; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    }
    CHECK_EQ( t, ctx.aec_sync.drift_adjust_samples, 0LL );

    // Inject artificial +3.0 ms (+48 samples) phase shift with UNCHANGED ref queue frame count!
    constexpr int64_t shift_3ms_ns = 3000000LL;
    // Short pause of 20 frames -> at most 20 samples adjusted (max +-1/frame), remainder carried.
    for ( int i = 0; i < 20; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns + shift_3ms_ns;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    }
    const int64_t after_short_pause = ctx.aec_sync.drift_adjust_samples;
    CHECK( t, after_short_pause < 0LL && after_short_pause >= -20LL );

    // Speech burst (non-zero ref): zero servo adjustments allowed once first non-zero ref exits queue!
    std::array<float, kPlaybackFeederChunk24k> speech {};
    speech.fill( 0.4f );
    bool seen_nonzero_ref = false;
    int64_t adj_at_first_speech = after_short_pause;
    for ( int i = 0; i < 10; ++i )
    {
        CHECK( t, ctx.sink.write_24k_float( speech.data(), speech.size() ).ok() );
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns + shift_3ms_ns;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true ) );
        if ( !seen_nonzero_ref && ctx.barge_in.last_ref_rms > 100.0f )
        {
            seen_nonzero_ref = true;
            adj_at_first_speech = ctx.aec_sync.drift_adjust_samples;
        }
        if ( seen_nonzero_ref )
            CHECK_EQ( t, ctx.aec_sync.drift_adjust_samples, adj_at_first_speech );
    }
    CHECK( t, seen_nonzero_ref );

    // Next pause (80 frames): finishes removing remainder of 48-sample shift to within <= 2 samples (0.125 ms).
    for ( int i = 0; i < 80; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns + shift_3ms_ns;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    }
    CHECK( t, std::abs( ctx.aec_sync.drift_adjust_samples + 48LL ) <= 2LL );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

constexpr double kRoomDelaySamples = 80.0;  // 5 ms acoustic + capture delay

struct DualClockSim
{
    MockContinuousPcm& dev;
    VoiceS2sContext& ctx;
    const VoiceDaemonConfig& cfg;
    std::vector<double> spk_16k {};
    std::size_t played_cursor_48k = 0u;
    double pb_time_ns = 1000000000.0;
    double cap_time_ns = 1000000000.0;
    double pb_sample_pos = 0.0;
    uint64_t mic_seq = 1uLL;
    uint32_t rng = 0x13579BDFu;

    void sync_spk_16k() noexcept
    {
        while ( played_cursor_48k + 3u <= dev.played_48k.size() )
        {
            const double avg = ( static_cast<double>( dev.played_48k[played_cursor_48k] ) +
                                 static_cast<double>( dev.played_48k[played_cursor_48k + 1u] ) +
                                 static_cast<double>( dev.played_48k[played_cursor_48k + 2u] ) ) /
                               3.0;
            spk_16k.push_back( avg );
            played_cursor_48k += 3u;
        }
        pb_sample_pos = static_cast<double>( spk_16k.size() );
    }

    bool prefill_two_frames() noexcept
    {
        spk_16k.reserve( 400000u );
        for ( int k = 0; k < 2; ++k )
        {
            pb_time_ns += static_cast<double>( kFrameNs );
            dev.now_ns.store( static_cast<int64_t>( std::llround( pb_time_ns ) ), std::memory_order_relaxed );
            if ( !ctx.sink.step_continuous_feeder_once() )
                return false;
            sync_spk_16k();
        }
        cap_time_ns = pb_time_ns;
        return true;
    }

    void step_pair( const bool speaking, const double drift_ppm ) noexcept
    {
        cap_time_ns += static_cast<double>( kFrameNs ) * ( 1.0 + ( drift_ppm * 1e-6 ) );
        while ( pb_time_ns + static_cast<double>( kFrameNs ) <= cap_time_ns + 1.0 )
        {
            pb_time_ns += static_cast<double>( kFrameNs );
            dev.now_ns.store( static_cast<int64_t>( std::llround( pb_time_ns ) ), std::memory_order_relaxed );
            static_cast<void>( ctx.sink.step_continuous_feeder_once() );
            sync_spk_16k();
        }
        const double pb_delay_16k = static_cast<double>( dev.delay_frames_48k.load( std::memory_order_relaxed ) ) / 3.0;
        const double end_pos = pb_sample_pos + ( ( cap_time_ns - pb_time_ns ) / 62500.0 ) - pb_delay_16k - kRoomDelaySamples;
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.seq = mic_seq++;
        mic.timestamp_ns = static_cast<int64_t>( std::llround( cap_time_ns ) );
        for ( std::size_t i = 0u; i < kAudioFrameSamples; ++i )
        {
            const double pos = end_pos - static_cast<double>( kAudioFrameSamples - 1u - i );
            if ( pos < 0.0 || ( pos + 1.0 ) >= static_cast<double>( spk_16k.size() ) )
                continue;
            const std::size_t idx = static_cast<std::size_t>( pos );
            const double frac = pos - static_cast<double>( idx );
            const double v = ( spk_16k[idx] * ( 1.0 - frac ) ) + ( spk_16k[idx + 1u] * frac );
            mic.pcm[i] = static_cast<int16_t>( std::clamp( std::lrint( v * 0.6 ), -32767L, 32767L ) );
        }
        bool clean_vad = false;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, speaking ) );
    }
};

void run_phrase_and_verify_lag( TestRun& t,
                                DualClockSim& sim,
                                const MockAecRecorder& rec,
                                const std::size_t phrase_idx,
                                const int pause_len,
                                double& phrase1_lag,
                                bool& have_phrase1_lag ) noexcept
{
    const double drift_ppm = ( phrase_idx < 8u ) ? 80.0 : -80.0;
    if ( phrase_idx == 8u )
    {
        sim.dev.inject_epipe_once.store( 1, std::memory_order_release );
        for ( int w = 0; w < 12; ++w )
            sim.step_pair( false, drift_ppm );
    }
    for ( int k = 0; k < pause_len; ++k )
        sim.step_pair( false, drift_ppm );

    const std::size_t log_start = rec.mic_log.size();
    const int64_t adj_before = sim.ctx.aec_sync.drift_adjust_samples;
    const bool do_barge_in = ( phrase_idx == 3u || phrase_idx == 7u || phrase_idx == 11u );
    for ( int f = 0; f < 60; ++f )
    {
        std::array<float, kPlaybackFeederChunk24k> chunk {};
        for ( float& s : chunk )
            s = lcg_speech_sample( sim.rng );
        if ( !sim.ctx.sink.barge_in_latched() )
            static_cast<void>( sim.ctx.sink.write_24k_float( chunk.data(), chunk.size() ) );
        sim.step_pair( true, drift_ppm );
        if ( do_barge_in && f == 45 )
        {
            light_ai::audio::abort_s2s_on_barge_in( sim.ctx, static_cast<int64_t>( std::llround( sim.cap_time_ns ) ) );
            sim.ctx.sink.clear_barge_in();
        }
    }
    CHECK( t, std::abs( sim.ctx.aec_sync.drift_adjust_samples - adj_before ) <= 3LL );
    CHECK( t, ( rec.mic_log.size() - log_start ) >= ( 40u * kAudioFrameSamples ) );
    const LagEstimate est1 = estimate_subsample_lag_samples( rec.mic_log, rec.ref_log,
                                                             log_start + ( 5u * kAudioFrameSamples ),
                                                             18u * kAudioFrameSamples, -400, 600 );
    const LagEstimate est2 = estimate_subsample_lag_samples( rec.mic_log, rec.ref_log,
                                                             log_start + ( 22u * kAudioFrameSamples ),
                                                             18u * kAudioFrameSamples, -400, 600 );
    CHECK( t, est1.peak > 0.0 );
    CHECK( t, est2.peak > 0.0 );
    CHECK( t, est1.lag > 0.0 );
    CHECK( t, est2.lag > 0.0 );
    CHECK( t, std::abs( est2.lag - est1.lag ) <= 1.5 );
    if ( !have_phrase1_lag )
    {
        phrase1_lag = est1.lag;
        have_phrase1_lag = true;
        return;
    }
    // Entry 083 Fix 1: <= 0.25 ms (<= 4.0 samples @ 16 kHz) vs phrase 1.
    CHECK( t, std::abs( est1.lag - phrase1_lag ) <= 4.0 );
}

void test_16_phrases_drift_barge_in_epipe_025ms_tolerance( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.record_samples = true;
    dev.delay_frames_48k.store( 1920, std::memory_order_relaxed );
    MockAecRecorder rec {};
    rec.capture_streams = true;
    const MockAecCtx aec_ctx { &rec };
    const PlaybackPcmOps pb_ops = make_continuous_ops( pcm_ctx );
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream oss {};
    const Log log( oss, oss, Log::Level::Error );

    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );
    DualClockSim sim { dev, ctx, cfg };
    CHECK( t, sim.prefill_two_frames() );

    double phrase1_lag = 0.0;
    bool have_phrase1_lag = false;
    const std::array<int, 16u> pause_frames = { 40, 50, 35, 60, 45, 70, 40, 80, 90, 55, 45, 65, 50, 75, 40, 60 };
    for ( std::size_t p = 0u; p < pause_frames.size(); ++p )
    {
        run_phrase_and_verify_lag( t, sim, rec, p, pause_frames[p], phrase1_lag, have_phrase1_lag );
    }
    CHECK_EQ( t, dev.open_calls.load(), 2uLL );
    CHECK_EQ( t, ctx.sink.xrun_count(), 1uLL );
    CHECK( t, ctx.aec_sync.resync_epoch >= 1uLL );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_unified_resync_epoch_all_four_discontinuities( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.record_samples = false;
    MockAecRecorder rec {};
    const MockAecCtx aec_ctx { &rec };
    const PlaybackPcmOps pb_ops = make_continuous_ops( pcm_ctx );
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream oss {};
    const Log log( oss, oss, Log::Level::Error );

    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    const auto arm_state = [&]() noexcept
    {
        ctx.barge_in.g_estimate = 0.42f;
        ctx.barge_in.g_valid = true;
        ctx.barge_in.erle_ema_valid = true;
        ctx.barge_in.last_rho_valid = true;
        ctx.barge_in.consec_hits = 3u;
    };
    const auto check_preserved_and_cleared = [&]( const uint64_t expected_epoch ) noexcept
    {
        CHECK_EQ( t, ctx.aec_sync.resync_epoch, expected_epoch );
        CHECK_EQ( t, rec.reset_calls, expected_epoch );
        CHECK( t, ctx.barge_in.g_valid );
        CHECK( t, std::abs( ctx.barge_in.g_estimate - 0.42f ) < 1e-5f );
        CHECK( t, !ctx.barge_in.erle_ema_valid );
        CHECK( t, !ctx.barge_in.last_rho_valid );
        CHECK_EQ( t, ctx.barge_in.consec_hits, 0u );
    };

    bool clean_vad = false;
    // Initial frame to anchor epochs.
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame mic {};
    mic.sample_count = kAudioFrameSamples;
    mic.seq = 1uLL;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );

    // 1. Emergency playback -EPIPE reopen.
    arm_state();
    dev.inject_epipe_once.store( 1, std::memory_order_release );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    mic.seq = 2uLL;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    check_preserved_and_cleared( 1uLL );

    // 2a. Capture frame loss via mic_seq gap alone.
    arm_state();
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    mic.seq = 5uLL;
    mic.flags = 0u;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    check_preserved_and_cleared( 2uLL );
    CHECK_EQ( t, ctx.aec_sync.capture_loss_count, 2uLL );

    // 2b. Capture frame loss via kAudioFlagRecoveredXrun with contiguous mic_seq.
    arm_state();
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    mic.seq = 6uLL;
    mic.flags = kAudioFlagRecoveredXrun;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    check_preserved_and_cleared( 3uLL );
    CHECK_EQ( t, ctx.aec_sync.capture_loss_count, 3uLL );
    mic.flags = 0u;

    // 3. kAecMaxRefQueueFrames trim.
    arm_state();
    AudioFrame ref {};
    ref.sample_count = kAudioFrameSamples;
    for ( std::size_t i = 0u; i < ( kAecMaxRefQueueFrames + 3u ); ++i )
        static_cast<void>( ctx.aec_ref_ring.push_overwrite( ref ) );
    mic.seq = 7uLL;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    check_preserved_and_cleared( 4uLL );
    CHECK( t, ctx.aec_ref_ring.size() <= static_cast<int>( kAecTargetRefQueueFrames ) );

    // 4. Empty ref ring during active speech.
    arm_state();
    light_ai::audio::clear_voice_aec_ref( ctx );
    ctx.aec_sync.ref_stage = {};
    mic.seq = 8uLL;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true ) );
    check_preserved_and_cleared( 5uLL );

    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_silent_ref_tail_bypass_b5_and_telemetry_p6( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    dev.record_samples = false;
    MockAecRecorder rec {};
    const MockAecCtx aec_ctx { &rec };
    const PlaybackPcmOps pb_ops = make_continuous_ops( pcm_ctx );
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream oss {};
    const Log log( oss, oss, Log::Level::Error );

    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );
    ctx.barge_in.g_estimate = 0.5f;
    ctx.barge_in.g_valid = true;

    // First 19 zero-ref frames (!speaking): cancel_monitored still runs (200 ms tail).
    bool clean_vad = false;
    for ( uint32_t i = 0u; i < ( kAecSilentRefBypassFrames - 1u ); ++i )
    {
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.pcm.fill( 1000 );
        mic.vad_active = 1u;
        CHECK( t, light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
    }
    CHECK_EQ( t, rec.cancel_calls, static_cast<uint64_t>( kAecSilentRefBypassFrames - 1u ) );

    // Frame 20+ zero-ref (!speaking): bypasses cancel_monitored, preserves mic PCM/VAD/G/ERLE, drains ref.
    for ( uint32_t i = 0u; i < 5u; ++i )
    {
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = kAudioFrameSamples;
        mic.pcm.fill( 1234 );
        mic.vad_active = 1u;
        CHECK( t, !light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false ) );
        CHECK_EQ( t, mic.pcm[0], static_cast<int16_t>( 1234 ) );
        CHECK_EQ( t, mic.vad_active, static_cast<uint8_t>( 1u ) );
        CHECK( t, clean_vad );
    }
    CHECK_EQ( t, rec.cancel_calls, static_cast<uint64_t>( kAecSilentRefBypassFrames - 1u ) );
    CHECK_EQ( t, rec.reset_calls, 0uLL );
    CHECK( t, ctx.barge_in.g_valid );
    CHECK( t, std::abs( ctx.barge_in.g_estimate - 0.5f ) < 1e-5f );

    // Verify Entry 083 Fix 6 telemetry fields (including playback_xrun) are populated on barge-in trigger.
    dev.inject_epipe_once.store( 1, std::memory_order_release );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    ctx.aec_sync.delay_est_samples = 319.5f;
    ctx.aec_sync.drift_adjust_samples = -7LL;
    ctx.aec_sync.resync_epoch = 2uLL;
    ctx.aec_sync.capture_loss_count = 3uLL;
    ctx.barge_in.last_mic_rms = 6000.0f;
    ctx.barge_in.last_clean_rms = 6000.0f;
    ctx.barge_in.last_ref_rms = 500.0f;
    ctx.barge_in.g_estimate = 0.5f;
    ctx.barge_in.g_valid = true;
    ctx.barge_in.last_rho_valid = false;
    ctx.barge_in.rho_ema = 0.0f;
    bool triggered = false;
    for ( uint32_t i = 0u; i < 12u; ++i )
    {
        if ( light_ai::audio::should_trigger_post_aec_barge_in( ctx, true, true, true, cfg.barge_in,
                                                                1000000000LL + ( i * kFrameNs ) ) )
        {
            triggered = true;
            break;
        }
    }
    CHECK( t, triggered );
    CHECK( t, ctx.barge_in.last_telemetry.valid );
    CHECK( t, std::abs( ctx.barge_in.last_telemetry.delay_est_samples - 319.5f ) < 1e-4f );
    CHECK_EQ( t, ctx.barge_in.last_telemetry.drift_adjust_samples, -7LL );
    CHECK_EQ( t, ctx.barge_in.last_telemetry.resync_epoch, 2uLL );
    CHECK_EQ( t, ctx.barge_in.last_telemetry.playback_xrun, 1uLL );
    CHECK_EQ( t, ctx.barge_in.last_telemetry.capture_loss, 3uLL );

    light_ai::audio::shutdown_voice_s2s_context( ctx );
}


struct RealisticAlsaDev
{
    std::vector<int16_t> written {};
    double t_sec = 1.0;
    double t0_sec = -1.0;
    long base = 0L;
    long buf_frames = 1920L;
    int opens = 0;
    int xruns = 0;

    double pos() const noexcept { return ( t0_sec < 0.0 ) ? 0.0 : ( ( t_sec - t0_sec ) * 48000.0 ); }
    long delay() const noexcept
    {
        return static_cast<long>( written.size() ) - base - static_cast<long>( pos() );
    }
};

struct RealisticAlsaCtx
{
    RealisticAlsaDev* dev = nullptr;
};

int real_open( const void* const raw, void** const handle, const char*, const int, const int ) noexcept
{
    const auto* const c = static_cast<const RealisticAlsaCtx*>( raw );
    *handle = c->dev;
    ++c->dev->opens;
    c->dev->base = static_cast<long>( c->dev->written.size() );
    c->dev->t0_sec = -1.0;
    return 0;
}

int real_close( const void*, void* ) noexcept { return 0; }

int real_set_params( const void*, void*, const int, const int, const unsigned int, const unsigned int, const int,
                     const unsigned int ) noexcept
{
    return 0;
}

int real_noop( const void*, void* ) noexcept { return 0; }

long real_writei( const void* const raw, void*, const void* const buf, const unsigned long frames ) noexcept
{
    const auto* const c = static_cast<const RealisticAlsaCtx*>( raw );
    RealisticAlsaDev& d = *c->dev;
    if ( d.t0_sec >= 0.0 && d.delay() < 0L )
    {
        ++d.xruns;
        return -EPIPE;
    }
    const auto* const pcm = static_cast<const int16_t*>( buf );
    d.written.insert( d.written.end(), pcm, pcm + frames );
    if ( d.t0_sec < 0.0 && d.delay() >= d.buf_frames )
        d.t0_sec = d.t_sec;
    return static_cast<long>( frames );
}

int real_delay( const void* const raw, void*, long* const delay_out ) noexcept
{
    const auto* const c = static_cast<const RealisticAlsaCtx*>( raw );
    *delay_out = c->dev->delay();
    return 0;
}

int64_t real_now_ns( const void* const raw ) noexcept
{
    const auto* const c = static_cast<const RealisticAlsaCtx*>( raw );
    return static_cast<int64_t>( c->dev->t_sec * 1e9 );
}

double sample_real_dev_16k( const RealisticAlsaDev& d, const double tt ) noexcept
{
    if ( d.t0_sec < 0.0 )
        return 0.0;
    const double p = ( ( tt - d.t0_sec ) * 48000.0 ) + static_cast<double>( d.base );
    const long k = static_cast<long>( std::floor( p ) );
    if ( k < 1L || ( k + 2L ) >= static_cast<long>( d.written.size() ) )
        return 0.0;
    const std::size_t idx = static_cast<std::size_t>( k );
    return ( static_cast<double>( d.written[idx - 1u] ) + static_cast<double>( d.written[idx] ) +
             static_cast<double>( d.written[idx + 1u] ) ) /
           3.0;
}

void step_real_dev_frame( RealisticAlsaDev& d,
                          VoiceS2sContext& ctx,
                          const VoiceDaemonConfig& cfg,
                          const double hw_delay_sec,
                          const std::size_t frame_idx,
                          uint64_t& mic_seq,
                          const bool speaking )
{
    d.t_sec = 1.0 + ( static_cast<double>( frame_idx ) * 0.01 );
    while ( d.t0_sec < 0.0 || d.delay() <= ( d.buf_frames - 480L ) )
    {
        if ( !ctx.sink.step_continuous_feeder_once() )
            break;
    }
    AudioFrame mic {};
    mic.sample_count = kAudioFrameSamples;
    mic.seq = ++mic_seq;
    mic.timestamp_ns = static_cast<int64_t>( d.t_sec * 1e9 );
    for ( std::size_t j = 0u; j < kAudioFrameSamples; ++j )
    {
        const double sample_t =
            d.t_sec - hw_delay_sec - ( static_cast<double>( kAudioFrameSamples - 1u - j ) / 16000.0 );
        const double y = 0.5 * sample_real_dev_16k( d, sample_t );
        const double clamped = std::max( -32768.0, std::min( 32767.0, y ) );
        mic.pcm[j] = static_cast<int16_t>( std::llround( clamped ) );
    }
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, speaking ) );
}

void run_realistic_hw_delay_case( TestRun& t, const double hw_delay_ms )
{
    RealisticAlsaDev dev {};
    const RealisticAlsaCtx dev_ctx { &dev };
    PlaybackPcmOps pb_ops {};
    pb_ops.open = real_open;
    pb_ops.close = real_close;
    pb_ops.set_params = real_set_params;
    pb_ops.prepare = real_noop;
    pb_ops.writei = real_writei;
    pb_ops.drop = real_noop;
    pb_ops.drain = real_noop;
    pb_ops.delay = real_delay;
    pb_ops.now_ns = real_now_ns;
    pb_ops.ctx = &dev_ctx;

    MockAecRecorder rec {};
    rec.capture_streams = true;
    const MockAecCtx aec_ctx { &rec };
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream oss {};
    const Log log( oss, oss, Log::Level::Error );

    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &pb_ops, &aec_ops ).ok() );

    const double hw_delay_sec = hw_delay_ms * 1e-3;
    uint64_t mic_seq = 0uLL;
    std::size_t f = 0u;

    // Frame 0: buffer fills to 1920 frames and starts playback; one-shot align must snap lag to -160 immediately.
    step_real_dev_frame( dev, ctx, cfg, hw_delay_sec, f++, mic_seq, false );
    CHECK( t, ctx.aec_sync.delay_est_valid );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );

    // Run 30 frames of broadband phrase and verify causal lag (> 0: echo strictly after ref).
    const std::size_t log_start = rec.mic_log.size();
    uint32_t rng = 0x2468ACE1u;
    for ( std::size_t k = 0u; k < 35u; ++k )
    {
        if ( k < 30u )
        {
            std::array<float, kPlaybackFeederChunk24k> blk {};
            for ( float& sample : blk )
            {
                rng = ( rng * 1664525u ) + 1013904223u;
                const float n = ( static_cast<float>( ( rng >> 8u ) & 0xFFFFu ) / 32768.0f ) - 1.0f;
                sample = 0.45f * n;
            }
            CHECK( t, ctx.sink.write_24k_float( blk.data(), blk.size() ).ok() );
        }
        step_real_dev_frame( dev, ctx, cfg, hw_delay_sec, f++, mic_seq, true );
    }
    const LagEstimate est = estimate_subsample_lag_samples( rec.mic_log, rec.ref_log,
                                                            log_start + ( 6u * kAudioFrameSamples ),
                                                            20u * kAudioFrameSamples, -400, 800 );
    CHECK( t, est.peak > 0.0 );
    // Strict causality: echo MUST arrive AFTER ref (lag > 0) even at 0 ms HW delay.
    CHECK( t, est.lag > 0.0 );
    const double expected_lag = 160.0 + ( hw_delay_ms * 16.0 );
    CHECK( t, std::abs( est.lag - expected_lag ) <= 12.0 );

    // Force an -EPIPE underrun by advancing clock by 60 ms without feeding; verify one-shot re-alignment after resync.
    f += 6u;
    step_real_dev_frame( dev, ctx, cfg, hw_delay_sec, f++, mic_seq, false );
    CHECK( t, dev.xruns >= 1 );
    CHECK( t, ctx.aec_sync.resync_epoch >= 1uLL );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );

    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_realistic_40ms_alsa_buffer_causal_lag_0_5_20ms( TestRun& t )
{
    run_realistic_hw_delay_case( t, 0.0 );
    run_realistic_hw_delay_case( t, 5.0 );
    run_realistic_hw_delay_case( t, 20.0 );
}

void test_continuous_enqueue_all_or_nothing_on_full_ring( TestRun& t )
{
    // Direct SpscRing::push_all atomicity check.
    SpscRing<float, 16u> small_ring {};
    std::array<float, 12u> init_vals {};
    init_vals.fill( 1.0f );
    CHECK( t, small_ring.push_all( init_vals.data(), init_vals.size() ) );
    CHECK_EQ( t, small_ring.size_approx(), 12u );
    std::array<float, 6u> too_big {};
    too_big.fill( 2.0f );
    CHECK( t, !small_ring.push_all( too_big.data(), too_big.size() ) );
    // Must remain 12 (zero partial write).
    CHECK_EQ( t, small_ring.size_approx(), 12u );

    // AlsaPlaybackSink::write_24k_float continuous path all-or-nothing check.
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    // Fill ring leaving exactly 100 free slots (< 240).
    constexpr std::size_t fill_total = light_ai::audio::kPlaybackTxRingSamples - 100u;
    std::vector<float> fill_buf( fill_total, 0.1f );
    CHECK( t, sink.write_24k_float( fill_buf.data(), fill_buf.size() ).ok() );

    // Attempt to enqueue 240 samples: must fail with Busy and push 0 samples.
    std::array<float, 240u> sentinel {};
    sentinel.fill( 0.75f );
    const Status st_busy = sink.write_24k_float( sentinel.data(), sentinel.size() );
    CHECK( t, !st_busy.ok() );
    CHECK_EQ( t, st_busy.code(), Errc::Busy );

    // Drain exactly 100 slots (still < 240 free -> 200 free) -> still Busy, still 0 pushed!
    // One feeder step consumes 240 samples -> now 340 free slots -> retry must succeed completely.
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, sink.write_24k_float( sentinel.data(), sentinel.size() ).ok() );

    // Drain remaining ring: total fed samples must equal fill_total + 240 (zero partial duplicate).
    std::size_t total_steps = 1u;
    const std::size_t expected_steps = ( fill_total + sentinel.size() + kPlaybackFeederChunk24k - 1u ) / kPlaybackFeederChunk24k;
    while ( total_steps < expected_steps )
    {
        CHECK( t, sink.step_continuous_feeder_once() );
        ++total_steps;
    }
    // Next step must be pure silence (ring empty; no leftover partial chunk from rejected write).
    const std::size_t before_silent_48k = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    bool tail_silent = true;
    for ( std::size_t i = before_silent_48k + 64u; i < dev.played_48k.size(); ++i )
    {
        if ( std::abs( static_cast<int>( dev.played_48k[i] ) ) > 4 )
            tail_silent = false;
    }
    CHECK( t, tail_silent );
    sink.close();
}


void test_b1_step_companion_s2s_barge_in_preserves_continuous_ref( TestRun& t )
{
    MockContinuousPcm dev {};
    dev.delay_frames_48k.store( 1920, std::memory_order_relaxed );  // 40 ms @ 48 kHz = 640 @ 16 kHz
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );

    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;

    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Warn );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Pre-fill 2 silent ref frames and run 6 aligned ticks so one-shot initial align settles at -160.
    int64_t now_ns = 1000000000LL;
    dev.now_ns.store( now_ns, std::memory_order_relaxed );
    for ( int i = 0; i < 3; ++i )
    {
        dev.now_ns.store( now_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        now_ns += kFrameNs;
    }

    uint64_t mic_seq = 1uLL;
    const light_ai::audio::CoreIpcVoiceTickState ipc_st {};
    for ( int i = 0; i < 6; ++i )
    {
        dev.now_ns.store( now_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = now_ns;
        bool clean_vad = false;
        CHECK( t, light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true ) );
        now_ns += kFrameNs;
    }
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 5.0f );
    const uint64_t epoch_before = ctx.aec_sync.resync_epoch;

    // Trigger barge-in via step_companion_s2s and step through 300 ms cooldown (30 ticks).
    light_ai::audio::step_companion_s2s( ctx, ipc_st, true, now_ns, log );
    uint64_t bypassed_during_cooldown = 0uLL;
    const uint64_t bypassed_start = ctx.aec_frames_bypassed;
    for ( int i = 0; i < 32; ++i )
    {
        now_ns += kFrameNs;
        dev.now_ns.store( now_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        light_ai::audio::step_companion_s2s( ctx, ipc_st, false, now_ns, log );
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = now_ns;
        bool clean_vad = false;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true ) );
    }
    bypassed_during_cooldown = ctx.aec_frames_bypassed - bypassed_start;
    // B1: continuous ref must NOT be cleared during cooldown -> 0 bypasses, 0 resync, lag still near -160.
    CHECK_EQ( t, bypassed_during_cooldown, 0uLL );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, epoch_before );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 8.0f );

    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_b2_unrecoverable_writei_error_routes_to_reopen( TestRun& t )
{
    for ( const int err_code : { -EIO, -ENODEV } )
    {
        MockContinuousPcm dev {};
        const MockContinuousPcmCtx pcm_ctx { &dev };
        const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
        AudioRing ref_ring {};
        light_ai::platform::PiMutex ref_mu {};
        std::ostringstream log_oss;
        const Log log( log_oss, log_oss, Log::Level::Warn );
        AlsaPlaybackSink sink {};
        AlsaPlaybackConfig pcfg {};
        pcfg.continuous_stream = true;
        pcfg.manual_feeder_step = true;
        CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu, &log ).ok() );
        CHECK( t, sink.step_continuous_feeder_once() );

        dev.inject_write_error.store( err_code, std::memory_order_release );
        CHECK( t, !sink.step_continuous_feeder_once() );
        // B2: handle_write_error_locked must close pcm_ and set reopen_pending_.
        CHECK( t, sink.reopen_pending() );
        CHECK( t, dev.close_calls.load( std::memory_order_acquire ) >= 1uLL );
        CHECK( t, !log_oss.str().empty() );

        // Clear error, advance past backoff, verify recovery.
        dev.inject_write_error.store( 0, std::memory_order_release );
        dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
        CHECK( t, sink.step_continuous_feeder_once() );
        CHECK( t, !sink.reopen_pending() );
        CHECK( t, dev.open_calls.load( std::memory_order_acquire ) >= 2uLL );
        sink.close();
    }
}

void test_b3_partial_write_then_error_triggers_resync_epoch( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Warn );
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu, &log ).ok() );
    CHECK( t, sink.step_continuous_feeder_once() );
    const uint64_t epoch_before = sink.reopen_epoch();

    // Write 48 of 480 frames (16 samples @ 16 kHz), then fail with -EIO.
    dev.partial_write_once.store( 48, std::memory_order_release );
    dev.after_partial_error.store( -EIO, std::memory_order_release );
    CHECK( t, !sink.step_continuous_feeder_once() );
    // B3: epoch MUST bump so AEC resyncs, and reopen must be pending.
    CHECK( t, sink.reopen_epoch() > epoch_before );
    CHECK( t, sink.reopen_pending() );
    sink.close();
}

struct B4WindowHookCtx
{
    VoiceS2sContext* ctx = nullptr;
    const VoiceDaemonConfig* cfg = nullptr;
    MockContinuousPcm* dev = nullptr;
    uint64_t mic_seq = 100uLL;
    int64_t observed_delay_48k = -999LL;
    bool fired = false;
};

void b4_window_hook( void* const user ) noexcept
{
    auto* const h = static_cast<B4WindowHookCtx*>( user );
    h->fired = true;
    h->observed_delay_48k = h->ctx->sink.timing_snapshot().delay_frames_48k;
    AudioFrame mic {};
    mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic.seq = h->mic_seq++;
    mic.timestamp_ns = h->dev->now_ns.load( std::memory_order_acquire );
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( *h->ctx, *h->cfg, mic, clean_vad, true ) );
}

void test_b4_mic_frame_between_reopen_warmup_and_first_delay( TestRun& t )
{
    MockContinuousPcm dev {};
    dev.delay_frames_48k.store( 1920, std::memory_order_relaxed );  // 40 ms @ 48 kHz = 640 @ 16 kHz
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );

    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );

    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;

    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Warn );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Part 1: When delay() fails (delay_frames_48k < 0), lag estimator MUST NOT validate or align.
    dev.delay_rc.store( -EIO, std::memory_order_release );
    dev.now_ns.store( 1000000000LL, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame mic0 {};
    mic0.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic0.seq = 1uLL;
    mic0.timestamp_ns = 1000000000LL;
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic0, clean_vad, true ) );
    CHECK( t, !ctx.aec_sync.delay_est_valid );
    CHECK( t, ctx.aec_sync.initial_align_pending );

    // Part 2: Restore valid delay(), settle, then inject -EPIPE and fire mic frame immediately after warmup silence.
    dev.delay_rc.store( 0, std::memory_order_release );
    for ( uint64_t s = 2uLL; s <= 5uLL; ++s )
    {
        dev.now_ns.fetch_add( kFrameNs, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = s;
        mic.timestamp_ns = dev.now_ns.load( std::memory_order_relaxed );
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true ) );
    }
    CHECK( t, !ctx.aec_sync.initial_align_pending );

    B4WindowHookCtx hook {};
    hook.ctx = &ctx;
    hook.cfg = &cfg;
    hook.dev = &dev;
    hook.mic_seq = 6uLL;
    dev.on_post_reopen_write = &b4_window_hook;
    dev.on_post_reopen_user = &hook;
    dev.inject_epipe_once.store( 1, std::memory_order_release );
    dev.now_ns.fetch_add( kFrameNs, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    CHECK( t, hook.fired );
    // B4: reopen_pcm_locked must have called delay() immediately after warmup silence!
    CHECK_EQ( t, hook.observed_delay_48k, 1920LL );
    CHECK( t, std::abs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 8.0f );

    dev.on_post_reopen_write = nullptr;
    dev.on_post_reopen_user = nullptr;
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}


void test_n2_resume_bumps_reopen_epoch( TestRun& t )
{
    // N2: successful snd_pcm_resume after -ESTRPIPE bumps reopen_epoch so AEC resyncs.
    {
        MockContinuousPcm dev {};
        const MockContinuousPcmCtx pcm_ctx { &dev };
        const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
        AudioRing ref_ring {};
        light_ai::platform::PiMutex ref_mu {};
        AlsaPlaybackSink sink {};
        AlsaPlaybackConfig pcfg {};
        pcfg.continuous_stream = true;
        pcfg.manual_feeder_step = true;
        CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );
        CHECK( t, sink.step_continuous_feeder_once() );
        const uint64_t ep0 = sink.reopen_epoch();
        dev.inject_estrpipe_once.store( 1, std::memory_order_release );
        CHECK( t, sink.step_continuous_feeder_once() );
        CHECK( t, dev.resume_calls.load( std::memory_order_acquire ) >= 1uLL );
        CHECK( t, sink.reopen_epoch() > ep0 );
        sink.close();
    }
}

void test_n3_n6_drain_budget_reset_and_late_barge_in( TestRun& t )
{
    // N3 + N6: after 3 failed reopens, continuous drain() resets reopen budget, reopen discards stale TX audio,
    // and a barge-in during reopen does not clip a newly started phrase after recovery.
    {
        MockContinuousPcm dev {};
        const MockContinuousPcmCtx pcm_ctx { &dev };
        const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
        AudioRing ref_ring {};
        light_ai::platform::PiMutex ref_mu {};
        AlsaPlaybackSink sink {};
        AlsaPlaybackConfig pcfg {};
        pcfg.continuous_stream = true;
        pcfg.manual_feeder_step = true;
        pcfg.startup_prebuffer_samples_24k = 0u;
        CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

        // Enqueue stale phrase audio, then fail writei + exhaust 3 reopen attempts.
        std::array<float, 240u> stale_pcm {};
        stale_pcm.fill( 0.8f );
        CHECK( t, sink.write_24k_float( stale_pcm.data(), stale_pcm.size() ).ok() );
        dev.fail_open.store( true, std::memory_order_release );
        dev.inject_write_error.store( -EIO, std::memory_order_release );
        CHECK( t, !sink.step_continuous_feeder_once() );
        CHECK( t, sink.reopen_pending() );
        CHECK_EQ( t, sink.write_error_count(), 1uLL );
        for ( int i = 0; i < 4; ++i )
        {
            dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
            CHECK( t, !sink.step_continuous_feeder_once() );
        }

        // Barge-in arrives during failed reopen (N6), then clears; drain() resets reopen budget (N3).
        CHECK( t, sink.barge_in_abort().ok() );
        sink.clear_barge_in();
        dev.fail_open.store( false, std::memory_order_release );
        dev.inject_write_error.store( 0, std::memory_order_release );
        CHECK( t, sink.drain().ok() );
        dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
        const std::size_t before_rec = dev.played_48k.size();
        CHECK( t, sink.step_continuous_feeder_once() );
        CHECK( t, !sink.reopen_pending() );
        // Stale 0.8f audio must have been discarded on reopen (played chunk after warmup is silence).
        bool stale_discarded = true;
        for ( std::size_t i = before_rec; i < dev.played_48k.size(); ++i )
        {
            if ( std::abs( static_cast<int>( dev.played_48k[i] ) ) > 4 )
                stale_discarded = false;
        }
        CHECK( t, stale_discarded );

        // New phrase enqueued after recovery must NOT be clipped by the earlier barge-in epoch (N6).
        std::array<float, 240u> fresh_pcm {};
        fresh_pcm.fill( 0.5f );
        CHECK( t, sink.write_24k_float( fresh_pcm.data(), fresh_pcm.size() ).ok() );
        const std::size_t before_fresh = dev.played_48k.size();
        CHECK( t, sink.step_continuous_feeder_once() );
        int max_fresh = 0;
        for ( std::size_t i = before_fresh; i < dev.played_48k.size(); ++i )
            max_fresh = std::max( max_fresh, std::abs( static_cast<int>( dev.played_48k[i] ) ) );
        CHECK( t, max_fresh > 4000 );
        sink.close();
    }
}

void test_n5_and_section4_diagnostic_counters( TestRun& t )
{
    // Section 4 + N5: partial_write_count, partial_write_error_count, delay_error_count, align log, silent-ref bypass count.
    {
        MockContinuousPcm dev {};
        dev.delay_frames_48k.store( 1920, std::memory_order_relaxed );
        const MockContinuousPcmCtx pcm_ctx { &dev };
        const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
        MockAecRecorder aec_rec {};
        const MockAecCtx aec_ctx { &aec_rec };
        const SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
        VoiceDaemonConfig cfg {};
        cfg.enable_companion_s2s = true;
        cfg.enable_aec = true;
        cfg.playback.continuous_stream = true;
        cfg.playback.manual_feeder_step = true;
        cfg.companion_rx.bind_ip = "127.0.0.1";
        cfg.companion_rx.port = 0u;
        std::ostringstream log_oss;
        const Log log( log_oss, log_oss, Log::Level::Info );
        VoiceS2sContext ctx {};
        CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

        dev.delay_rc.store( -EIO, std::memory_order_release );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        CHECK_EQ( t, ctx.sink.delay_error_count(), 1uLL );
        dev.delay_rc.store( 0, std::memory_order_release );

        dev.partial_write_once.store( 48, std::memory_order_release );
        dev.after_partial_error.store( -EIO, std::memory_order_release );
        CHECK( t, !ctx.sink.step_continuous_feeder_once() );
        CHECK_EQ( t, ctx.sink.partial_write_count(), 1uLL );
        CHECK_EQ( t, ctx.sink.partial_write_error_count(), 1uLL );

        // Recover and run silent ref frames past kAecSilentRefBypassFrames -> verify align log + aec_frames_bypassed.
        dev.inject_write_error.store( 0, std::memory_order_release );
        dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
        for ( uint64_t s = 1uLL; s <= static_cast<uint64_t>( kAecSilentRefBypassFrames ) + 4uLL; ++s )
        {
            dev.now_ns.fetch_add( kFrameNs, std::memory_order_relaxed );
            CHECK( t, ctx.sink.step_continuous_feeder_once() );
            AudioFrame mic {};
            mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
            mic.seq = s;
            mic.timestamp_ns = dev.now_ns.load( std::memory_order_relaxed );
            bool clean_vad = false;
            static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false, &log ) );
        }
        CHECK( t, ctx.aec_sync.initial_align_count >= 1uLL );
        CHECK( t, ctx.aec_frames_bypassed >= 1uLL );
        CHECK( t, log_oss.str().find( "aec_align shift=" ) != std::string::npos );
        light_ai::audio::shutdown_voice_s2s_context( ctx );
    }
}

void test_m1_non_continuous_publishes_timing_snapshot( TestRun& t )
{
    MockContinuousPcm dev {};
    dev.now_ns.store( 500000000LL, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = false;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    std::array<float, 240u> chunk {};
    chunk.fill( 0.25f );
    CHECK( t, sink.write_24k_float( chunk.data(), chunk.size() ).ok() );

    light_ai::audio::PlaybackTimingSnapshot snap {};
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ref_mu );
        snap = sink.timing_snapshot_under_ref_lock();
    }
    CHECK( t, !snap.continuous );
    CHECK_EQ( t, snap.last_writei_ns, 500000000LL );
    CHECK_EQ( t, snap.delay_frames_48k, -1LL );

    // Sub-frame write (100 samples at 24 kHz -> <160 samples at 16 kHz, !published fallback path).
    dev.now_ns.store( 600000000LL, std::memory_order_relaxed );
    std::array<float, 100u> sub_chunk {};
    sub_chunk.fill( 0.15f );
    CHECK( t, sink.write_24k_float( sub_chunk.data(), sub_chunk.size() ).ok() );
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ref_mu );
        snap = sink.timing_snapshot_under_ref_lock();
    }
    CHECK( t, !snap.continuous );
    CHECK_EQ( t, snap.last_writei_ns, 600000000LL );
    CHECK_EQ( t, snap.delay_frames_48k, -1LL );

    // Zero-length write (!have_pcm path) must preserve non-continuous snapshot invariants.
    CHECK( t, sink.write_24k_float( sub_chunk.data(), 0u ).ok() );
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ref_mu );
        snap = sink.timing_snapshot_under_ref_lock();
    }
    CHECK( t, !snap.continuous );
    CHECK_EQ( t, snap.delay_frames_48k, -1LL );
    sink.close();
}

void test_m2_slow_reopen_probe_recovers_in_silence( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    pcfg.startup_prebuffer_samples_24k = 0u;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    const uint64_t opens_initial = dev.open_calls.load( std::memory_order_acquire );
    dev.fail_open.store( true, std::memory_order_release );
    dev.inject_write_error.store( -EIO, std::memory_order_release );
    CHECK( t, !sink.step_continuous_feeder_once() );
    for ( int i = 0; i < 3; ++i )
    {
        dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
        CHECK( t, !sink.step_continuous_feeder_once() );
    }
    const uint64_t opens_after_fast = dev.open_calls.load( std::memory_order_acquire );
    CHECK_EQ( t, opens_after_fast, opens_initial + 3uLL );

    // Two consecutive failed slow probes at 1.5 s intervals verify saturated repeat cadence (N5).
    for ( int p = 0; p < 2; ++p )
    {
        dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenSlowBackoffNs, std::memory_order_relaxed );
        CHECK( t, !sink.step_continuous_feeder_once() );
    }
    const uint64_t opens_after_slow_fails = dev.open_calls.load( std::memory_order_acquire );
    CHECK_EQ( t, opens_after_slow_fails, opens_after_fast + 2uLL );

    // Card returns during silence (no drain() call): still throttled during < 1.5 s slow backoff.
    dev.fail_open.store( false, std::memory_order_release );
    dev.inject_write_error.store( 0, std::memory_order_release );
    dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs, std::memory_order_relaxed );
    CHECK( t, !sink.step_continuous_feeder_once() );
    CHECK( t, sink.reopen_pending() );
    CHECK_EQ( t, dev.open_calls.load( std::memory_order_acquire ), opens_after_slow_fails );

    // After slow backoff (>= 1.5 s), feeder recovers automatically without drain(); first phrase is audible.
    dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenSlowBackoffNs, std::memory_order_relaxed );
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, !sink.reopen_pending() );
    std::array<float, 240u> phrase {};
    phrase.fill( 0.5f );
    CHECK( t, sink.write_24k_float( phrase.data(), phrase.size() ).ok() );
    const std::size_t before_play = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    int peak = 0;
    for ( std::size_t i = before_play; i < dev.played_48k.size(); ++i )
    {
        peak = std::max( peak, std::abs( static_cast<int>( dev.played_48k[i] ) ) );
    }
    CHECK( t, peak > 4000 );

    // Reopen budget was reset on recovery: a subsequent -EIO recovers at fast 200 ms backoff (NB-6).
    dev.inject_write_error.store( -EIO, std::memory_order_release );
    CHECK( t, !sink.step_continuous_feeder_once() );
    CHECK( t, sink.reopen_pending() );
    dev.inject_write_error.store( 0, std::memory_order_release );
    dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, !sink.reopen_pending() );
    sink.close();
}

void test_m3_post_reopen_align_waits_for_paired_feeder_tick( TestRun& t )
{
    MockContinuousPcm dev {};
    dev.now_ns.store( 700000000LL, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 1920LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Steady-state tick + initial align.
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame mic {};
    mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic.seq = 1uLL;
    mic.timestamp_ns = dev.now_ns.load( std::memory_order_relaxed );
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false, &log ) );
    const uint64_t aligns_before = ctx.aec_sync.initial_align_count;
    CHECK( t, aligns_before >= 1uLL );

    // Trigger -EIO -> timing snapshot must stay invalid until paired feeder tick (B1 + B2).
    const int64_t pre_eio_ns = dev.now_ns.load( std::memory_order_relaxed );
    dev.inject_write_error.store( -EIO, std::memory_order_release );
    CHECK( t, !ctx.sink.step_continuous_feeder_once() );
    dev.now_ns.fetch_add( kFrameNs, std::memory_order_relaxed );
    {
        std::array<float, 240u> pending_audio {};
        pending_audio.fill( 0.2f );
        const Status wr_st = ctx.sink.write_24k_float( pending_audio.data(), pending_audio.size() );
        CHECK( t, wr_st.ok() );
        light_ai::audio::PlaybackTimingSnapshot mid_snap {};
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( ctx.aec_ref_mu );
            mid_snap = ctx.sink.timing_snapshot_under_ref_lock();
        }
        CHECK( t, mid_snap.continuous );
        CHECK_EQ( t, mid_snap.last_writei_ns, pre_eio_ns );
        CHECK( t, mid_snap.last_writei_ns != dev.now_ns.load( std::memory_order_relaxed ) );
        CHECK_EQ( t, mid_snap.delay_frames_48k, light_ai::audio::kTimingDelayUnknown );
        mic.seq = 2uLL;
        mic.timestamp_ns = dev.now_ns.load( std::memory_order_relaxed );
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false, &log ) );
        CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before );
    }
    dev.inject_write_error.store( 0, std::memory_order_release );
    dev.now_ns.fetch_add( light_ai::audio::kPlaybackReopenBackoffNs + kFrameNs, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );

    // Paired feeder_tick() ran inside step_continuous_feeder_once(); next capture frame snaps accurately to -160.
    mic.seq = 3uLL;
    mic.timestamp_ns = dev.now_ns.load( std::memory_order_relaxed );
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false, &log ) );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before + 1uLL );
    CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 1.0f );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

int max_abs_s16_range( const std::vector<int16_t>& buf, const std::size_t begin_idx ) noexcept
{
    int peak = 0;
    for ( std::size_t i = begin_idx; i < buf.size(); ++i )
    {
        peak = std::max( peak, std::abs( static_cast<int>( buf[i] ) ) );
    }
    return peak;
}

void test_111_b1_startup_prebuffer_3_chunks_and_zero_gaps( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    CHECK_EQ( t, pcfg.startup_prebuffer_samples_24k, light_ai::audio::kPlaybackDefaultPrebufferSamples24k );
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    std::array<float, light_ai::audio::kPlaybackMaxChunk24k> hop {};
    hop.fill( 0.45f );

    // Chunk 1 (256 < 768): feeder holds silence and still publishes AEC ref 1:1.
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    std::size_t pos = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, max_abs_s16_range( dev.played_48k, pos ) == 0 );
    CHECK_EQ( t, ref_ring.size(), 1 );

    // Chunk 2 (512 < 768): still prebuffering cleanly.
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    pos = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, max_abs_s16_range( dev.played_48k, pos ) == 0 );
    CHECK_EQ( t, ref_ring.size(), 2 );

    // Chunk 3 (768 >= 768): playout begins immediately with zero mid-phrase silence across 10 hops.
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    int silent_ticks_mid_phrase = 0;
    for ( int h = 0; h < 10; ++h )
    {
        pos = dev.played_48k.size();
        CHECK( t, sink.step_continuous_feeder_once() );
        if ( max_abs_s16_range( dev.played_48k, pos ) < 2000 )
        {
            ++silent_ticks_mid_phrase;
        }
        if ( h < 7 )
        {
            CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
        }
    }
    CHECK_EQ( t, silent_ticks_mid_phrase, 0 );
    CHECK_EQ( t, sink.frames_written_48k(), 12uLL * light_ai::audio::kPlaybackFeederChunk48k );
    CHECK_EQ( t, ref_ring.size(), 12 );
    sink.close();
}

void test_111_b1_startup_prebuffer_short_phrase_drain_and_stall( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};
    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    std::array<float, light_ai::audio::kPlaybackMaxChunk24k> hop {};
    hop.fill( 0.5f );

    // (a) Short 1-chunk phrase flushed immediately by drain().
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    CHECK( t, sink.drain().ok() );
    std::size_t pos = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, max_abs_s16_range( dev.played_48k, pos ) > 4000 );
    // Drain trailing 16 samples so prebuffer re-arms.
    CHECK( t, sink.step_continuous_feeder_once() );

    // (b) Undrained 1-chunk phrase flushes after kPlaybackPrebufferMaxWaitTicks (never hangs).
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    int first_audible_tick = -1;
    for ( int tick = 0; tick < 8; ++tick )
    {
        pos = dev.played_48k.size();
        CHECK( t, sink.step_continuous_feeder_once() );
        if ( first_audible_tick < 0 && max_abs_s16_range( dev.played_48k, pos ) > 4000 )
        {
            first_audible_tick = tick;
        }
    }
    CHECK_EQ( t, first_audible_tick, static_cast<int>( light_ai::audio::kPlaybackPrebufferMaxWaitTicks ) );
    sink.close();
}

void test_111_b1_startup_prebuffer_barge_in_rearms_and_validation( TestRun& t )
{
    MockContinuousPcm dev {};
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    AlsaPlaybackSink sink {};

    // Reject threshold > ring half-capacity.
    AlsaPlaybackConfig bad_cfg {};
    bad_cfg.continuous_stream = true;
    bad_cfg.manual_feeder_step = true;
    bad_cfg.startup_prebuffer_samples_24k = light_ai::audio::kPlaybackTxRingSamples;
    CHECK( t, !sink.open( bad_cfg, ops, &ref_ring, &ref_mu ).ok() );

    AlsaPlaybackConfig pcfg {};
    pcfg.continuous_stream = true;
    pcfg.manual_feeder_step = true;
    CHECK( t, sink.open( pcfg, ops, &ref_ring, &ref_mu ).ok() );

    std::array<float, light_ai::audio::kPlaybackMaxChunk24k> hop {};
    hop.fill( 0.5f );
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    CHECK( t, sink.drain().ok() );
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK( t, sink.step_continuous_feeder_once() );  // Consumes abort + runs fade.
    sink.clear_barge_in();

    // Phrase 2 with only 1 chunk must NOT bypass prebuffer from the pre-barge-in drain().
    CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    const std::size_t pos = dev.played_48k.size();
    CHECK( t, sink.step_continuous_feeder_once() );
    CHECK( t, max_abs_s16_range( dev.played_48k, pos ) == 0 );
    sink.close();
}

std::size_t find_first_pulse_ge( const std::vector<int16_t>& pcm,
                                 const std::size_t start_idx,
                                 const int16_t threshold ) noexcept
{
    for ( std::size_t i = start_idx; i < pcm.size(); ++i )
    {
        if ( pcm[i] >= threshold )
            return i;
    }
    return pcm.size();
}

void push_paired_stall_frame( TestRun& t,
                              VoiceS2sContext& ctx,
                              const VoiceDaemonConfig& cfg,
                              MockContinuousPcm& dev,
                              int64_t& t_ns,
                              uint64_t& mic_seq,
                              const int16_t pulse_val,
                              const Log& log )
{
    if ( pulse_val != 0 )
    {
        std::array<float, 240u> pulse_24k {};
        pulse_24k.fill( static_cast<float>( pulse_val ) / 32768.0f );
        CHECK( t, ctx.sink.write_24k_float( pulse_24k.data(), pulse_24k.size() ).ok() );
    }
    t_ns += kFrameNs;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame mic {};
    mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic.seq = mic_seq++;
    mic.timestamp_ns = t_ns;
    if ( pulse_val != 0 )
        mic.pcm.fill( pulse_val );
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
}

std::size_t check_pulse_alignment_after( TestRun& t,
                                         const MockAecRecorder& rec,
                                         const std::size_t start_idx,
                                         const int64_t expected_offset )
{
    const std::size_t mic_idx = find_first_pulse_ge( rec.mic_log, start_idx, 8000 );
    const std::size_t ref_idx = find_first_pulse_ge( rec.ref_log, start_idx, 8000 );
    CHECK( t, mic_idx < rec.mic_log.size() );
    CHECK( t, ref_idx < rec.ref_log.size() );
    const int64_t offset = static_cast<int64_t>( ref_idx ) - static_cast<int64_t>( mic_idx );
    CHECK( t, std::llabs( offset - expected_offset ) <= 2LL );
    return std::max( mic_idx, ref_idx ) + ( kAudioFrameSamples * 3u );
}

void test_111_b2_200ms_main_loop_stall_zero_resync_and_zero_ref_shift( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 1000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );  // 20 ms @ 48 kHz = 320 @ 16 kHz
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    aec_rec.capture_streams = true;
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Pre-fill 4 low-level warmup chunks (compatible with 3-chunk startup prebuffer) and warm up 15 frames.
    std::array<float, 960u> low_24k {};
    low_24k.fill( 0.004f );
    CHECK( t, ctx.sink.write_24k_float( low_24k.data(), low_24k.size() ).ok() );
    uint64_t mic_seq = 1uLL;
    for ( int i = 0; i < 15; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, ( i == 8 ) ? 16000 : 0, log );

    const uint64_t resync_before = ctx.aec_sync.resync_epoch;
    const uint64_t aligns_before = ctx.aec_sync.initial_align_count;
    const uint64_t slip_before = ctx.aec_ref_dropped_slip;
    const std::size_t pre_mic_idx = find_first_pulse_ge( aec_rec.mic_log, 0u, 8000 );
    const std::size_t pre_ref_idx = find_first_pulse_ge( aec_rec.ref_log, 0u, 8000 );
    CHECK( t, pre_mic_idx < aec_rec.mic_log.size() );
    CHECK( t, pre_ref_idx < aec_rec.ref_log.size() );
    const int64_t pre_offset = static_cast<int64_t>( pre_ref_idx ) - static_cast<int64_t>( pre_mic_idx );
    const std::size_t post_start = std::max( pre_mic_idx, pre_ref_idx ) + ( kAudioFrameSamples * 3u );

    // Simulate a 200 ms main-loop stall: feeder produces 20 ref frames while 20 mic frames queue up.
    std::array<float, 240u> pulse_24k {};
    pulse_24k.fill( 0.5f );
    std::array<int64_t, 20u> stalled_mic_ts {};
    for ( std::size_t i = 0u; i < stalled_mic_ts.size(); ++i )
    {
        if ( i == 6u || i == 17u )
            CHECK( t, ctx.sink.write_24k_float( pulse_24k.data(), pulse_24k.size() ).ok() );
        t_ns += kFrameNs;
        stalled_mic_ts[i] = t_ns;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }

    // Wake up: drain kMaxCaptureDrainPerTick (16) frames on Tick 1, 1 feeder push, then 4 frames on Tick 2.
    bool clean_vad = false;
    for ( std::size_t i = 0u; i < stalled_mic_ts.size(); ++i )
    {
        if ( i == light_ai::audio::kMaxCaptureDrainPerTick )
        {
            t_ns += kFrameNs;
            dev.now_ns.store( t_ns, std::memory_order_relaxed );
            CHECK( t, ctx.sink.step_continuous_feeder_once() );
        }
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = stalled_mic_ts[i];
        if ( i == 6u || i == 17u )
            mic.pcm.fill( 16000 );
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
        CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );
    }

    // Drain 5 steady post-stall frames so pulse 17 exits ref_stage into ref_log.
    for ( int i = 0; i < 5; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );

    const std::size_t p2_start = check_pulse_alignment_after( t, aec_rec, post_start, pre_offset );
    static_cast<void>( check_pulse_alignment_after( t, aec_rec, p2_start, pre_offset ) );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, resync_before );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before );
    CHECK_EQ( t, ctx.aec_ref_dropped_slip, slip_before );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_111_b2_resync_ignores_stale_mic_burst_until_fresh_frame( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 2000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Overflow kAecMaxRefQueueFrames (32) with 36 feeder ticks to trigger a single genuine slip resync.
    for ( std::size_t i = 0u; i < ( kAecMaxRefQueueFrames + 4u ); ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }

    // Drain 5 stale mic frames (-150 ms .. -110 ms behind pb_snap): must bypass without consuming ref or re-resyncing.
    uint64_t mic_seq = 1uLL;
    bool clean_vad = false;
    for ( int i = 0; i < 5; ++i )
    {
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns - ( static_cast<int64_t>( 15 - i ) * kFrameNs );
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
    }
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, 1uLL );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 0uLL );
    CHECK_EQ( t, ctx.aec_frames_bypassed, 5uLL );
    CHECK_EQ( t, ctx.aec_ref_ring.size(), static_cast<int>( light_ai::audio::kAecTargetRefQueueFrames + 1u ) );
    CHECK( t, ctx.aec_sync.initial_align_pending );
    CHECK( t, !ctx.aec_sync.delay_est_valid );

    // Next fresh paired tick + mic frame aligns accurately to -160 with no clamping and no extra resync.
    t_ns += kFrameNs;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame fresh_mic {};
    fresh_mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    fresh_mic.seq = mic_seq++;
    fresh_mic.timestamp_ns = t_ns;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, fresh_mic, clean_vad, true, &log ) );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, 1uLL );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, !ctx.aec_sync.last_align_clamped );
    CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 1.0f );
    // Over-limit stall must not leave the ref queue permanently deep after resync + fresh frame.
    CHECK( t, ctx.aec_ref_ring.size() <= static_cast<int>( light_ai::audio::kAecTargetRefQueueFrames + 1u ) );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_112_b2_real_mic_seq_gap_and_clamped_align_retries( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 3000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    VoiceDaemonConfig cfg {};
    cfg.enable_companion_s2s = true;
    cfg.enable_aec = true;
    cfg.playback.continuous_stream = true;
    cfg.playback.manual_feeder_step = true;
    cfg.companion_rx.bind_ip = "127.0.0.1";
    cfg.companion_rx.port = 0u;
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    uint64_t mic_seq = 1uLL;
    for ( int i = 0; i < 10; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
    const uint64_t resync_before = ctx.aec_sync.resync_epoch;

    // Real microphone frame loss (mic_seq gap of 3) must still trigger exactly one resync.
    mic_seq += 3uLL;
    push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, resync_before + 1uLL );
    CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );

    // Trigger another resync, then feed a +45 ms positive dt_ns frame that requires dropping > available samples
    // (clamped == true): Entry 112 B2 requires initial_align_pending to stay true until an unclamped frame aligns.
    mic_seq += 3uLL;
    const uint64_t aligns_before = ctx.aec_sync.initial_align_count;
    t_ns += kFrameNs;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame clamped_mic {};
    clamped_mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    clamped_mic.seq = mic_seq++;
    clamped_mic.timestamp_ns = t_ns + 45000000LL;  // +45 ms -> shift > available ref_stage + ring samples -> clamped
    bool clean_vad = false;
    static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, clamped_mic, clean_vad, true, &log ) );
    CHECK( t, ctx.aec_sync.last_align_clamped );
    CHECK( t, ctx.aec_sync.initial_align_pending );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before );

    // Subsequent fresh paired frames succeed without clamping and complete initial align.
    for ( int i = 0; i < 3 && ctx.aec_sync.initial_align_pending; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, !ctx.aec_sync.last_align_clamped );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before + 1uLL );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_112_b2_260ms_stall_verifies_350ms_guard( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 4000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    aec_rec.capture_streams = true;
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    std::array<float, 960u> low_24k {};
    low_24k.fill( 0.004f );
    CHECK( t, ctx.sink.write_24k_float( low_24k.data(), low_24k.size() ).ok() );
    uint64_t mic_seq = 1uLL;
    for ( int i = 0; i < 15; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, ( i == 8 ) ? 16000 : 0, log );

    const uint64_t resync_before = ctx.aec_sync.resync_epoch;
    const uint64_t aligns_before = ctx.aec_sync.initial_align_count;
    const uint64_t slip_before = ctx.aec_ref_dropped_slip;
    const std::size_t pre_mic_idx = find_first_pulse_ge( aec_rec.mic_log, 0u, 8000 );
    const std::size_t pre_ref_idx = find_first_pulse_ge( aec_rec.ref_log, 0u, 8000 );
    CHECK( t, pre_mic_idx < aec_rec.mic_log.size() );
    CHECK( t, pre_ref_idx < aec_rec.ref_log.size() );
    const int64_t pre_offset = static_cast<int64_t>( pre_ref_idx ) - static_cast<int64_t>( pre_mic_idx );
    const std::size_t post_start = std::max( pre_mic_idx, pre_ref_idx ) + ( kAudioFrameSamples * 3u );

    // 260 ms stall (26 frames): oldest frame has dt_ns = -250 ms (> old 200 ms guard, inside new 350 ms guard).
    std::array<float, 240u> pulse_24k {};
    pulse_24k.fill( 0.5f );
    std::array<int64_t, 26u> stalled_mic_ts {};
    for ( std::size_t i = 0u; i < stalled_mic_ts.size(); ++i )
    {
        if ( i == 10u )
            CHECK( t, ctx.sink.write_24k_float( pulse_24k.data(), pulse_24k.size() ).ok() );
        t_ns += kFrameNs;
        stalled_mic_ts[i] = t_ns;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }

    bool clean_vad = false;
    for ( std::size_t i = 0u; i < stalled_mic_ts.size(); ++i )
    {
        if ( i == light_ai::audio::kMaxCaptureDrainPerTick )
        {
            t_ns += kFrameNs;
            dev.now_ns.store( t_ns, std::memory_order_relaxed );
            CHECK( t, ctx.sink.step_continuous_feeder_once() );
        }
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = stalled_mic_ts[i];
        if ( i == 10u )
            mic.pcm.fill( 16000 );
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
        CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 2.0f );
    }
    for ( int i = 0; i < 5; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );

    static_cast<void>( check_pulse_alignment_after( t, aec_rec, post_start, pre_offset ) );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, resync_before );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, aligns_before );
    CHECK_EQ( t, ctx.aec_ref_dropped_slip, slip_before );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void check_b1_startup_15_frame_deep_ring( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 5000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );  // 20 ms
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Regime B: 15 feeder frames queued (2400 samples > kAecRefStageCapSamples=1600) before first mic frame.
    for ( int i = 0; i < 15; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }
    AudioFrame mic {};
    mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic.seq = 1uLL;
    mic.timestamp_ns = t_ns;
    bool clean_vad = false;
    CHECK( t, light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, false, &log ) );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, !ctx.aec_sync.last_align_clamped );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    CHECK( t, std::fabs( ctx.aec_sync.delay_est_samples - light_ai::audio::kAecTargetLagSamples ) <= 1.0f );
    const std::size_t rem_samples =
        ctx.aec_sync.ref_stage.count + ( static_cast<std::size_t>( std::max( ctx.aec_ref_ring.size(), 0 ) ) *
                                         kAudioFrameSamples );
    CHECK( t, rem_samples <= ( 2u * kAudioFrameSamples ) );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void check_b1_low_hw_delay_clamped_retry_commit( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 5500000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 240LL, std::memory_order_relaxed );  // 5 ms (< 10 ms target -> Regime A)
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    for ( int i = 0; i < 3; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }

    uint64_t mic_seq = 1uLL;
    for ( uint32_t attempt = 0u; attempt < light_ai::audio::kAecMaxInitialAlignClampedRetries; ++attempt )
    {
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
        CHECK( t, ctx.aec_sync.initial_align_pending );
        CHECK( t, ctx.aec_sync.last_align_clamped );
        CHECK_EQ( t, ctx.aec_sync.initial_align_count, 0uLL );
    }

    // Retry ceiling reached: next frame force-commits best-effort causal align and stops starving.
    push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    CHECK( t, ctx.aec_sync.delay_est_valid );
    CHECK( t, ctx.aec_sync.delay_est_samples < 0.0f );

    // Subsequent frames remain converged without spamming additional aligns.
    for ( int i = 0; i < 5; ++i )
        push_paired_stall_frame( t, ctx, cfg, dev, t_ns, mic_seq, 0, log );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_112_b2_b1_startup_deep_ring_and_low_hw_delay( TestRun& t )
{
    check_b1_startup_15_frame_deep_ring( t );
    check_b1_low_hw_delay_clamped_retry_commit( t );
}

void check_b2_stale_echo_suppresses_raw_barge_in( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 6000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Arm barge-in gain state so raw fallback WOULD fire after 15 bypasses if stale frames counted.
    ctx.barge_in.g_valid = true;
    ctx.barge_in.g_estimate = 0.5f;
    ctx.barge_in.ref_rms_ring[0] = 2000.0f;
    ctx.barge_in.rms_ring_count = 1u;

    for ( std::size_t i = 0u; i < ( kAecMaxRefQueueFrames + 4u ); ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
    }

    // 30 stale echo frames (-350 ms .. -60 ms) with raw_vad=1 during speaking=true must NEVER trigger barge-in.
    uint64_t mic_seq = 1uLL;
    for ( int i = 0; i < 30; ++i )
    {
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns - ( static_cast<int64_t>( 35 - i ) * kFrameNs );
        mic.vad_active = 1u;
        mic.pcm.fill( 12000 );
        bool clean_vad = true;
        const bool aec_proc = light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log );
        CHECK( t, !aec_proc );
        CHECK( t, !clean_vad );
        CHECK( t, !light_ai::audio::should_trigger_post_aec_barge_in( ctx, true, aec_proc, clean_vad, cfg.barge_in,
                                                                      t_ns ) );
    }
    CHECK_EQ( t, ctx.aec_consec_bypass_speaking, 0u );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 0uLL );

    // Fresh frame resets stale counter and aligns cleanly.
    t_ns += kFrameNs;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    CHECK( t, ctx.sink.step_continuous_feeder_once() );
    AudioFrame fresh_mic {};
    fresh_mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    fresh_mic.seq = mic_seq++;
    fresh_mic.timestamp_ns = t_ns;
    bool clean_vad = false;
    CHECK( t, light_ai::audio::process_voice_aec_frame( ctx, cfg, fresh_mic, clean_vad, true, &log ) );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    CHECK_EQ( t, ctx.aec_sync.stale_post_resync_bypass_frames, 0u );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void check_b3_standing_stale_offset_escape_hatch( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 7000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    const VoiceDaemonConfig cfg = make_continuous_cfg( true );
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Permanent -70 ms capture offset on every 1:1 tick: must release gate after ceiling instead of livelocking.
    uint64_t mic_seq = 1uLL;
    bool clean_vad = false;
    for ( uint32_t i = 0u; i < ( light_ai::audio::kAecMaxStalePostResyncBypassFrames + 12u ); ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.step_continuous_feeder_once() );
        AudioFrame mic {};
        mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
        mic.seq = mic_seq++;
        mic.timestamp_ns = t_ns - 70000000LL;
        static_cast<void>( light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
        if ( i < light_ai::audio::kAecMaxStalePostResyncBypassFrames )
            CHECK_EQ( t, ctx.aec_frames_processed, 0uLL );
    }
    CHECK( t, ctx.aec_sync.stale_post_resync_gate_released );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK( t, ctx.aec_frames_processed >= 10uLL );
    CHECK( t, log_oss.str().find( "aec_stale_gate_released" ) != std::string::npos );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

void test_112_b2_b2_b3_stale_echo_no_false_barge_in_and_escape_hatch( TestRun& t )
{
    check_b2_stale_echo_suppresses_raw_barge_in( t );
    check_b3_standing_stale_offset_escape_hatch( t );
}

void test_112_b2_non_continuous_8_frame_cap_and_align( TestRun& t )
{
    MockContinuousPcm dev {};
    int64_t t_ns = 8000000000LL;
    dev.now_ns.store( t_ns, std::memory_order_relaxed );
    dev.delay_frames_48k.store( 960LL, std::memory_order_relaxed );
    const MockContinuousPcmCtx pcm_ctx { &dev };
    const PlaybackPcmOps ops = make_continuous_ops( pcm_ctx );
    MockAecRecorder aec_rec {};
    const MockAecCtx aec_ctx { &aec_rec };
    const light_ai::audio::SpeexAecOps aec_ops = make_mock_aec_ops( aec_ctx );
    VoiceDaemonConfig cfg = make_continuous_cfg( true );
    cfg.playback.continuous_stream = false;
    std::ostringstream log_oss;
    const Log log( log_oss, log_oss, Log::Level::Info );
    VoiceS2sContext ctx {};
    CHECK( t, light_ai::audio::init_voice_s2s_context( cfg, ctx, log, &ops, &aec_ops ).ok() );

    // Push 12 frames (120 ms) in non-continuous mode -> exceeds 8-frame (80 ms) cap by 4 frames.
    std::array<float, 240u> tone {};
    tone.fill( 0.25f );
    for ( int i = 0; i < 12; ++i )
    {
        t_ns += kFrameNs;
        dev.now_ns.store( t_ns, std::memory_order_relaxed );
        CHECK( t, ctx.sink.write_24k_float( tone.data(), tone.size() ).ok() );
    }

    // NB2: non-continuous frame at dt_ns = -65 ms (inside (50, 80] ms) triggers 8-frame slip resync and aligns.
    AudioFrame mic {};
    mic.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    mic.seq = 1uLL;
    mic.timestamp_ns = t_ns - 65000000LL;
    bool clean_vad = false;
    CHECK( t, light_ai::audio::process_voice_aec_frame( ctx, cfg, mic, clean_vad, true, &log ) );
    CHECK( t, ctx.aec_ref_dropped_slip >= 4uLL );
    CHECK_EQ( t, ctx.aec_sync.resync_epoch, 1uLL );
    CHECK( t, ctx.aec_sync.delay_est_valid );
    CHECK( t, !ctx.aec_sync.initial_align_pending );
    CHECK_EQ( t, ctx.aec_sync.initial_align_count, 1uLL );
    light_ai::audio::shutdown_voice_s2s_context( ctx );
}

}  // namespace

void test_voice_aec_continuous_sync( TestRun& t )
{
    test_spsc_ring_and_continuous_barge_in_zero_reopen( t );
    test_200ms_main_loop_stall_real_feeder_thread( t );
    test_subframe_3ms_phase_shift_unchanged_frame_count( t );
    test_16_phrases_drift_barge_in_epipe_025ms_tolerance( t );
    test_unified_resync_epoch_all_four_discontinuities( t );
    test_silent_ref_tail_bypass_b5_and_telemetry_p6( t );
    test_realistic_40ms_alsa_buffer_causal_lag_0_5_20ms( t );
    test_continuous_enqueue_all_or_nothing_on_full_ring( t );
    test_b1_step_companion_s2s_barge_in_preserves_continuous_ref( t );
    test_b2_unrecoverable_writei_error_routes_to_reopen( t );
    test_b3_partial_write_then_error_triggers_resync_epoch( t );
    test_b4_mic_frame_between_reopen_warmup_and_first_delay( t );
    test_n2_resume_bumps_reopen_epoch( t );
    test_n3_n6_drain_budget_reset_and_late_barge_in( t );
    test_n5_and_section4_diagnostic_counters( t );
    test_m1_non_continuous_publishes_timing_snapshot( t );
    test_m2_slow_reopen_probe_recovers_in_silence( t );
    test_m3_post_reopen_align_waits_for_paired_feeder_tick( t );
    test_111_b1_startup_prebuffer_3_chunks_and_zero_gaps( t );
    test_111_b1_startup_prebuffer_short_phrase_drain_and_stall( t );
    test_111_b1_startup_prebuffer_barge_in_rearms_and_validation( t );
    test_111_b2_200ms_main_loop_stall_zero_resync_and_zero_ref_shift( t );
    test_111_b2_resync_ignores_stale_mic_burst_until_fresh_frame( t );
    test_112_b2_real_mic_seq_gap_and_clamped_align_retries( t );
    test_112_b2_260ms_stall_verifies_350ms_guard( t );
    test_112_b2_b1_startup_deep_ring_and_low_hw_delay( t );
    test_112_b2_b2_b3_stale_echo_no_false_barge_in_and_escape_hatch( t );
    test_112_b2_non_continuous_8_frame_cap_and_align( t );
}
