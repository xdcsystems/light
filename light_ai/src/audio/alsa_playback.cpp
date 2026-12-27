// SPDX-License-Identifier: MIT
// src/audio/alsa_playback.cpp
// ALSA playback sink for light-ai-voice (plughw:2,0, 24->48 kHz playback, 16 kHz AEC efference copy,
// click-free 5-10 ms rewind+fade-out+drain barge-in abort with bounded latency).

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <mutex>
#include <poll.h>
#include <utility>

#include "audio/alsa_playback.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"

namespace light_ai::audio
{
namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxXrunRetries = 2;
constexpr int kMaxTransientRetries = 8;
constexpr int kMaxResumePolls = 16;
constexpr int kMaxReopenRetries = 3;

int64_t reopen_backoff_interval_ns( const int reopen_failures ) noexcept
{
    return ( reopen_failures >= kMaxReopenRetries ) ? kPlaybackReopenSlowBackoffNs : kPlaybackReopenBackoffNs;
}

template <typename Fn>
bool load_sym( void* const handle, const char* const name, Fn& out ) noexcept
{
    const void* const sym = ::dlsym( handle, name );
    if ( sym == nullptr )
    {
        return false;
    }
    std::memcpy( &out, &sym, sizeof( out ) );
    return true;
}

const AlsaPlaybackLibHandle* as_lib( const void* const ctx ) noexcept
{
    return static_cast<const AlsaPlaybackLibHandle*>( ctx );
}

int dl_open( const void* const ctx, void** const pcm_out, const char* const name, const int stream, const int mode )
{
    return as_lib( ctx )->open_fn( pcm_out, name, stream, mode );
}

int dl_close( const void* const ctx, void* const pcm )
{
    return as_lib( ctx )->close_fn( pcm );
}

int dl_set_params( const void* const ctx,
                   void* const pcm,
                   const int format,
                   const int access,
                   const unsigned int channels,
                   const unsigned int rate,
                   const int soft_resample,
                   const unsigned int latency_us )
{
    return as_lib( ctx )->set_params_fn( pcm, format, access, channels, rate, soft_resample, latency_us );
}

int dl_prepare( const void* const ctx, void* const pcm )
{
    return as_lib( ctx )->prepare_fn( pcm );
}

long dl_writei( const void* const ctx, void* const pcm, const void* const buffer, const unsigned long size )
{
    return as_lib( ctx )->writei_fn( pcm, buffer, size );
}

int dl_drop( const void* const ctx, void* const pcm )
{
    return as_lib( ctx )->drop_fn( pcm );
}

int dl_drain( const void* const ctx, void* const pcm )
{
    return as_lib( ctx )->drain_fn( pcm );
}

int dl_delay( const void* const ctx, void* const pcm, long* const delayp )
{
    return as_lib( ctx )->delay_fn( pcm, delayp );
}

long dl_rewind( const void* const ctx, void* const pcm, const unsigned long frames )
{
    return as_lib( ctx )->rewind_fn( pcm, frames );
}

int dl_resume( const void* const ctx, void* const pcm )
{
    return as_lib( ctx )->resume_fn( pcm );
}

bool ops_valid( const PlaybackPcmOps& ops ) noexcept
{
    return ops.open != nullptr && ops.close != nullptr && ops.set_params != nullptr &&
           ops.prepare != nullptr && ops.writei != nullptr && ops.drop != nullptr && ops.drain != nullptr;
}

const char* open_and_configure_pcm( const PlaybackPcmOps& ops,
                                    const AlsaPlaybackConfig& cfg,
                                    const uint32_t req_channels,
                                    const bool allow_stereo_fallback,
                                    const bool do_prepare,
                                    void*& pcm_out,
                                    uint32_t& ch_out,
                                    int& rc_out ) noexcept
{
    pcm_out = nullptr;
    ch_out = req_channels;
    rc_out = ops.open( ops.ctx, &pcm_out, cfg.device.c_str(), kSndPcmStreamPlayback, 0 );
    if ( rc_out < 0 || pcm_out == nullptr )
    {
        pcm_out = nullptr;
        return "snd_pcm_open";
    }

    uint32_t chosen_ch = req_channels;
    int params_rc = ops.set_params( ops.ctx, pcm_out, kPlaybackFormatS16Le, kPlaybackAccessRwInterleaved, chosen_ch,
                                    cfg.rate_hz, 1, cfg.latency_us );
    if ( params_rc < 0 && chosen_ch == 1u && allow_stereo_fallback )
    {
        chosen_ch = 2u;
        params_rc = ops.set_params( ops.ctx, pcm_out, kPlaybackFormatS16Le, kPlaybackAccessRwInterleaved, chosen_ch,
                                    cfg.rate_hz, 1, cfg.latency_us );
    }
    if ( params_rc < 0 )
    {
        ops.close( ops.ctx, pcm_out );
        pcm_out = nullptr;
        rc_out = params_rc;
        return "snd_pcm_set_params";
    }
    if ( do_prepare )
    {
        const int prep_rc = ops.prepare( ops.ctx, pcm_out );
        if ( prep_rc < 0 )
        {
            ops.close( ops.ctx, pcm_out );
            pcm_out = nullptr;
            rc_out = prep_rc;
            return "snd_pcm_prepare";
        }
    }
    ch_out = chosen_ch;
    rc_out = 0;
    return nullptr;
}

Status validate_config( const AlsaPlaybackConfig& cfg ) noexcept
{
    if ( cfg.device.empty() || cfg.rate_hz != kPlaybackRateHz || ( cfg.channels != 1u && cfg.channels != 2u ) )
    {
        return make_status( Errc::Invalid, "alsa_playback: invalid device, rate (48000), or channels (1/2)" );
    }
    if ( cfg.fade_samples < kPlaybackMinFadeSamples || cfg.fade_samples > kPlaybackMaxFadeSamples )
    {
        return make_status( Errc::Invalid, "alsa_playback: fade_samples out of [240, 480]" );
    }
    if ( cfg.latency_us == 0u || cfg.latency_us > kPlaybackMaxLatencyUs )
    {
        return make_status( Errc::Invalid, "alsa_playback: latency_us out of [1, 42666]" );
    }
    if ( cfg.startup_prebuffer_samples_24k > ( kPlaybackTxRingSamples / 2u ) )
    {
        return make_status( Errc::Invalid, "alsa_playback: startup_prebuffer_samples_24k exceeds ring half-capacity" );
    }
    return {};
}

double fade_gain( const uint32_t idx, const uint32_t fade_samples, const FadeCurve curve ) noexcept
{
    if ( fade_samples <= 1u )
    {
        return 0.0;
    }
    const double denom = static_cast<double>( fade_samples - 1u );
    const double t = static_cast<double>( idx ) / denom;
    return ( curve == FadeCurve::RaisedCosine ) ? ( 0.5 * ( 1.0 + std::cos( kPi * t ) ) ) : ( 1.0 - t );
}

void build_fade_ramp( const int16_t start_sample,
                      const uint32_t fade_samples,
                      const FadeCurve curve,
                      int16_t* const out_buf ) noexcept
{
    for ( uint32_t i = 0u; i < fade_samples; ++i )
    {
        const double gain = fade_gain( i, fade_samples, curve );
        out_buf[i] = static_cast<int16_t>( std::lrint( static_cast<double>( start_sample ) * gain ) );
    }
}

}  // namespace

Status AlsaPlaybackLibHandle::load( const char* const soname ) noexcept
{
    unload();
    if ( soname == nullptr || soname[0] == '\0' )
    {
        return make_status( Errc::Invalid, "alsa_playback: empty soname" );
    }
    void* const h = ::dlopen( soname, RTLD_NOW | RTLD_LOCAL );
    if ( h == nullptr )
    {
        return make_status( Errc::Absent, "alsa_playback: dlopen(libasound) failed" );
    }
    OpenFn o = nullptr;
    CloseFn c = nullptr;
    SetParamsFn sp = nullptr;
    PrepareFn pr = nullptr;
    WriteiFn wr = nullptr;
    DropFn dr = nullptr;
    DrainFn dn = nullptr;
    const bool ok = load_sym( h, "snd_pcm_open", o ) && load_sym( h, "snd_pcm_close", c ) &&
                    load_sym( h, "snd_pcm_set_params", sp ) && load_sym( h, "snd_pcm_prepare", pr ) &&
                    load_sym( h, "snd_pcm_writei", wr ) && load_sym( h, "snd_pcm_drop", dr ) &&
                    load_sym( h, "snd_pcm_drain", dn );
    if ( !ok )
    {
        ::dlclose( h );
        return make_status( Errc::Unsupported, "alsa_playback: missing required libasound symbol" );
    }
    DelayFn dl = nullptr;
    RewindFn rw = nullptr;
    ResumeFn rs = nullptr;
    (void)load_sym( h, "snd_pcm_delay", dl );
    (void)load_sym( h, "snd_pcm_rewind", rw );
    (void)load_sym( h, "snd_pcm_resume", rs );
    dl_handle_ = h;
    open_fn = o;
    close_fn = c;
    set_params_fn = sp;
    prepare_fn = pr;
    writei_fn = wr;
    drop_fn = dr;
    drain_fn = dn;
    delay_fn = dl;
    rewind_fn = rw;
    resume_fn = rs;
    return {};
}

void AlsaPlaybackLibHandle::unload() noexcept
{
    if ( dl_handle_ != nullptr )
    {
        ::dlclose( dl_handle_ );
        dl_handle_ = nullptr;
    }
    open_fn = nullptr;
    close_fn = nullptr;
    set_params_fn = nullptr;
    prepare_fn = nullptr;
    writei_fn = nullptr;
    drop_fn = nullptr;
    drain_fn = nullptr;
    delay_fn = nullptr;
    rewind_fn = nullptr;
    resume_fn = nullptr;
}

void AlsaPlaybackLibHandle::swap( AlsaPlaybackLibHandle& other ) noexcept
{
    std::swap( dl_handle_, other.dl_handle_ );
    std::swap( open_fn, other.open_fn );
    std::swap( close_fn, other.close_fn );
    std::swap( set_params_fn, other.set_params_fn );
    std::swap( prepare_fn, other.prepare_fn );
    std::swap( writei_fn, other.writei_fn );
    std::swap( drop_fn, other.drop_fn );
    std::swap( drain_fn, other.drain_fn );
    std::swap( delay_fn, other.delay_fn );
    std::swap( rewind_fn, other.rewind_fn );
    std::swap( resume_fn, other.resume_fn );
}

PlaybackPcmOps AlsaPlaybackLibHandle::make_ops() noexcept
{
    if ( !loaded() )
    {
        return {};
    }
    PlaybackPcmOps ops {};
    ops.ctx = this;
    ops.open = &dl_open;
    ops.close = &dl_close;
    ops.set_params = &dl_set_params;
    ops.prepare = &dl_prepare;
    ops.writei = &dl_writei;
    ops.drop = &dl_drop;
    ops.drain = &dl_drain;
    ops.delay = ( delay_fn != nullptr ) ? &dl_delay : nullptr;
    ops.rewind = ( rewind_fn != nullptr ) ? &dl_rewind : nullptr;
    ops.resume = ( resume_fn != nullptr ) ? &dl_resume : nullptr;
    return ops;
}

Status AlsaPlaybackSink::open( const AlsaPlaybackConfig& cfg,
                               const PlaybackPcmOps& ops,
                               AudioRing* const aec_ref_ring,
                               light_ai::platform::PiMutex* const aec_ref_mu,
                               const Log* const log ) noexcept
{
    stop_feeder_unlocked();
    Status st {};
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        st = open_locked( cfg, ops, aec_ref_ring, aec_ref_mu, log );
    }
    if ( !st.ok() )
    {
        return st;
    }
    return start_feeder_if_needed( cfg );
}

Status AlsaPlaybackSink::open_locked( const AlsaPlaybackConfig& cfg,
                                      const PlaybackPcmOps& ops,
                                      AudioRing* const aec_ref_ring,
                                      light_ai::platform::PiMutex* const aec_ref_mu,
                                      const Log* const log ) noexcept
{
    const Status v = validate_config( cfg );
    if ( !v.ok() )
    {
        return v;
    }
    if ( !ops_valid( ops ) )
    {
        return make_status( Errc::Invalid, "alsa_playback: incomplete ops table" );
    }

    void* new_pcm = nullptr;
    uint32_t chosen_ch = cfg.channels;
    int err_rc = 0;
    const char* const fail_stage =
        open_and_configure_pcm( ops, cfg, cfg.channels, cfg.allow_stereo_fallback, true, new_pcm, chosen_ch, err_rc );
    if ( fail_stage != nullptr )
    {
        return make_status( Errc::Failed, "alsa_playback: snd_pcm_open/set_params/prepare failed" );
    }

    close_pcm_locked();
    if ( ops.ctx != &owned_lib_ )
    {
        owned_lib_.unload();
    }
    ops_ = ops;
    pcm_ = new_pcm;
    aec_ref_ring_ = aec_ref_ring;
    aec_ref_mu_ = aec_ref_mu;
    log_ = log;
    saved_cfg_ = cfg;
    reopen_pending_ = false;
    reopen_failures_ = 0;
    has_reopen_backoff_ = false;
    last_reopen_fail_ns_ = 0LL;
    active_channels_ = chosen_ch;
    fade_samples_ = cfg.fade_samples;
    fade_curve_ = cfg.fade_curve;
    xrun_count_ = 0uLL;
    tx_24k_ring_.clear();
    seen_abort_epoch_ = 0uLL;
    drain_req_epoch_.store( 0uLL, std::memory_order_release );
    reset_prebuffer_state( 0uLL );
    active_fade_rem_ = 0u;
    active_fade_pos_ = 0u;
    active_fade_start_ = 0;
    warmup_silence_rem_ = 0u;
    reset_stream_state_locked();
    open_state_.store( true, std::memory_order_release );
    reopen_pending_atomic_.store( false, std::memory_order_release );
    active_channels_atomic_.store( chosen_ch, std::memory_order_release );
    frames_written_atomic_.store( frames_written_48k_, std::memory_order_release );
    barge_in_count_atomic_.store( barge_in_count_, std::memory_order_release );
    xrun_count_atomic_.store( 0uLL, std::memory_order_release );
    write_error_count_atomic_.store( 0uLL, std::memory_order_release );
    partial_write_count_atomic_.store( 0uLL, std::memory_order_release );
    partial_write_error_count_atomic_.store( 0uLL, std::memory_order_release );
    delay_error_count_atomic_.store( 0uLL, std::memory_order_release );
    last_write_err_log_ns_ = 0LL;
    last_reopen_err_log_ns_ = 0LL;
    last_writei_ns_local_ = 0LL;
    reopen_epoch_atomic_.fetch_add( 1uLL, std::memory_order_acq_rel );
    publish_timing_snapshot_locked( 0LL, kTimingDelayUnknown, true );
    abort_req_epoch_.store( 0uLL, std::memory_order_release );
    reset_reopen_req_.store( false, std::memory_order_release );
    barge_in_latched_.store( false, std::memory_order_release );
    return {};
}

Status AlsaPlaybackSink::open_system( const AlsaPlaybackConfig& cfg,
                                      AudioRing* const aec_ref_ring,
                                      light_ai::platform::PiMutex* const aec_ref_mu,
                                      const char* const soname,
                                      const Log* const log ) noexcept
{
    const Status v = validate_config( cfg );
    if ( !v.ok() )
    {
        return v;
    }
    AlsaPlaybackLibHandle tmp_lib {};
    const Status ls = tmp_lib.load( soname );
    if ( !ls.ok() )
    {
        return ls;
    }

    stop_feeder_unlocked();
    Status st {};
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        close_pcm_locked();
        owned_lib_.unload();
        owned_lib_.swap( tmp_lib );
        st = open_locked( cfg, owned_lib_.make_ops(), aec_ref_ring, aec_ref_mu, log );
        if ( !st.ok() )
        {
            owned_lib_.unload();
        }
    }
    if ( !st.ok() )
    {
        return st;
    }
    return start_feeder_if_needed( cfg );
}

void AlsaPlaybackSink::reset_stream_state_locked() noexcept
{
    last_sample_48k_ = 0;
    recent_write_pos_ = 0u;
    recent_filled_ = 0u;
    ref_16k_fill_ = 0u;
    upsampler_.reset();
    downsampler_.reset();
}

void AlsaPlaybackSink::close_pcm_locked() noexcept
{
    if ( pcm_ != nullptr && ops_.close != nullptr )
    {
        if ( ops_.drop != nullptr )
        {
            ops_.drop( ops_.ctx, pcm_ );
        }
        ops_.close( ops_.ctx, pcm_ );
    }
    pcm_ = nullptr;
    ops_ = {};
    aec_ref_ring_ = nullptr;
    aec_ref_mu_ = nullptr;
    log_ = nullptr;
    saved_cfg_ = {};
    reopen_pending_ = false;
    reopen_failures_ = 0;
    has_reopen_backoff_ = false;
    last_reopen_fail_ns_ = 0LL;
    reset_stream_state_locked();
    open_state_.store( false, std::memory_order_release );
    reopen_pending_atomic_.store( false, std::memory_order_release );
    last_writei_ns_atomic_.store( 0LL, std::memory_order_release );
    last_delay_frames_atomic_.store( kTimingDelayUnknown, std::memory_order_release );
    barge_in_latched_.store( false, std::memory_order_release );
}

void AlsaPlaybackSink::log_reopen_error_locked( const char* const stage, const int rc,
                                                const bool already_saturated ) noexcept
{
    if ( log_ == nullptr )
    {
        return;
    }
    const int64_t now_ns = mono_now_ns_locked();
    if ( already_saturated && last_reopen_err_log_ns_ != 0LL &&
         now_ns >= last_reopen_err_log_ns_ && ( now_ns - last_reopen_err_log_ns_ ) < kPlaybackReopenErrLogIntervalNs )
    {
        return;
    }
    last_reopen_err_log_ns_ = now_ns;
    try
    {
        log_->error() << "alsa_playback: reopen failed at " << stage << " rc=" << rc
                      << " attempt=" << reopen_failures_ << "/" << kMaxReopenRetries << "\n";
    }
    catch ( const std::exception& )
    {
        // Keep noexcept guarantee if a synchronous test ostream throws.
    }
}

int64_t AlsaPlaybackSink::mono_now_ns_locked() const noexcept
{
    if ( ops_.now_ns != nullptr )
    {
        return ops_.now_ns( ops_.ctx );
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>( PerfClock::now().time_since_epoch() ).count();
}

void AlsaPlaybackSink::reset_reopen_budget_locked() noexcept
{
    reopen_failures_ = 0;
    has_reopen_backoff_ = false;
    last_reopen_fail_ns_ = 0LL;
    last_reopen_err_log_ns_ = 0LL;
}

void AlsaPlaybackSink::write_warmup_silence_no_reopen_locked() noexcept
{
    if ( pcm_ == nullptr )
    {
        return;
    }
    const int16_t* src = silence_48k_buf_.data();
    if ( active_channels_ == 2u )
    {
        std::fill_n( stereo_48k_buf_.data(), kPlaybackDrainSilenceChunkFrames * 2u, static_cast<int16_t>( 0 ) );
        src = stereo_48k_buf_.data();
    }
    std::size_t rem = kPlaybackWarmupSilenceFrames;
    int transient_retries = 0;
    while ( rem > 0u )
    {
        const std::size_t chunk = std::min( rem, kPlaybackFeederChunk48k );
        const long rc = ops_.writei( ops_.ctx, pcm_, src, static_cast<unsigned long>( chunk ) );
        if ( rc > 0 )
        {
            const std::size_t wrote = std::min<std::size_t>( static_cast<std::size_t>( rc ), chunk );
            rem -= wrote;
            frames_written_48k_ += wrote;
            frames_written_atomic_.store( frames_written_48k_, std::memory_order_release );
            last_writei_ns_local_ = mono_now_ns_locked();
            last_sample_48k_ = 0;
            continue;
        }
        if ( ( rc == -EINTR || rc == -EAGAIN ) && transient_retries < kMaxTransientRetries )
        {
            ++transient_retries;
            continue;
        }
        break;
    }
}

bool AlsaPlaybackSink::reopen_pcm_locked( const bool apply_backoff ) noexcept
{
    if ( !ops_valid( ops_ ) || saved_cfg_.device.empty() )
    {
        return false;
    }
    if ( pcm_ != nullptr )
    {
        ops_.close( ops_.ctx, pcm_ );
        pcm_ = nullptr;
    }
    if ( reopen_failures_ >= kMaxReopenRetries && has_reopen_backoff_ )
    {
        const int64_t now_ns = mono_now_ns_locked();
        if ( now_ns >= last_reopen_fail_ns_ && ( now_ns - last_reopen_fail_ns_ ) < kPlaybackReopenSlowBackoffNs )
        {
            reopen_pending_ = true;
            reopen_pending_atomic_.store( true, std::memory_order_release );
            return false;
        }
    }
    void* new_pcm = nullptr;
    uint32_t chosen_ch = active_channels_;
    int err_rc = 0;
    const char* const fail_stage =
        open_and_configure_pcm( ops_, saved_cfg_, active_channels_, false, false, new_pcm, chosen_ch, err_rc );
    if ( fail_stage != nullptr )
    {
        reopen_pending_ = true;
        reopen_pending_atomic_.store( true, std::memory_order_release );
        const bool already_saturated = ( reopen_failures_ >= kMaxReopenRetries );
        if ( !already_saturated )
        {
            ++reopen_failures_;
        }
        has_reopen_backoff_ = apply_backoff || ( reopen_failures_ >= kMaxReopenRetries );
        last_reopen_fail_ns_ = has_reopen_backoff_ ? mono_now_ns_locked() : 0LL;
        log_reopen_error_locked( fail_stage, err_rc, already_saturated );
        return false;
    }
    pcm_ = new_pcm;
    reopen_pending_ = false;
    reopen_pending_atomic_.store( false, std::memory_order_release );
    reopen_epoch_atomic_.fetch_add( 1uLL, std::memory_order_acq_rel );
    last_writei_ns_local_ = 0LL;
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        const uint64_t req = abort_req_epoch_.load( std::memory_order_acquire );
        tx_24k_ring_.discard_all();
        seen_abort_epoch_ = req;
        reset_prebuffer_state( drain_req_epoch_.load( std::memory_order_acquire ) );
        upsampler_.reset();
        downsampler_.reset();
        ref_16k_fill_ = 0u;
        active_fade_rem_ = 0u;
        active_fade_pos_ = 0u;
        active_fade_start_ = 0;
        write_warmup_silence_no_reopen_locked();
        warmup_silence_rem_ = 0u;
        const int64_t d = query_delay_frames_locked();
        publish_timing_snapshot_locked( last_writei_ns_local_, d, true );
    }
    else
    {
        publish_timing_snapshot_locked( 0LL, kTimingDelayUnknown, true );
    }
    reset_reopen_budget_locked();
    return true;
}

// Caller holds mx_; after kMaxReopenRetries fast failures, slow probes run at most once per
// kPlaybackReopenSlowBackoffNs (1.5 s) so write_24k_float() callers are not stalled continuously.
void AlsaPlaybackSink::try_reopen_if_pending_locked( const bool ignore_barge_in ) noexcept
{
    if ( ( !ignore_barge_in && barge_in_latched_.load( std::memory_order_acquire ) ) || pcm_ != nullptr ||
         !reopen_pending_ )
    {
        return;
    }
    if ( has_reopen_backoff_ )
    {
        const int64_t now_ns = mono_now_ns_locked();
        const int64_t wait_ns = reopen_backoff_interval_ns( reopen_failures_ );
        if ( now_ns >= last_reopen_fail_ns_ && ( now_ns - last_reopen_fail_ns_ ) < wait_ns )
        {
            return;
        }
    }
    static_cast<void>( reopen_pcm_locked( true ) );
}

void AlsaPlaybackSink::stop_feeder_unlocked() noexcept
{
    feeder_stop_.store( true, std::memory_order_release );
    stop_efd_.signal();
    feeder_thread_.join();
    continuous_active_.store( false, std::memory_order_release );
}

Status AlsaPlaybackSink::start_feeder_if_needed( const AlsaPlaybackConfig& cfg ) noexcept
{
    if ( !cfg.continuous_stream )
    {
        return {};
    }
    if ( cfg.manual_feeder_step )
    {
        continuous_active_.store( true, std::memory_order_release );
        return {};
    }
    if ( !stop_efd_.valid() && !stop_efd_.open() )
    {
        close();
        return make_status( Errc::Failed, "alsa_playback: failed to open feeder stop eventfd" );
    }
    stop_efd_.drain();
    feeder_stop_.store( false, std::memory_order_release );
    continuous_active_.store( true, std::memory_order_release );
    const Status th_st =
        feeder_thread_.start<AlsaPlaybackSink, &AlsaPlaybackSink::feeder_loop>( *this, kPlaybackFeederStackBytes );
    if ( !th_st.ok() )
    {
        continuous_active_.store( false, std::memory_order_release );
        close();
        return th_st;
    }
    return {};
}

void AlsaPlaybackSink::feeder_wait_backoff() noexcept
{
    if ( !stop_efd_.valid() )
    {
        return;
    }
    pollfd pfd {};
    pfd.fd = stop_efd_.fd();
    pfd.events = POLLIN;
    static_cast<void>( ::poll( &pfd, 1u, kPlaybackFeederBackoffPollMs ) );
}

void AlsaPlaybackSink::reset_prebuffer_state( const uint64_t synced_drain_epoch ) noexcept
{
    seen_drain_epoch_ = synced_drain_epoch;
    prebuffering_ = true;
    prebuffer_stall_ticks_ = 0u;
    prebuffer_total_ticks_ = 0u;
    prebuffer_last_avail_ = 0u;
}

std::size_t AlsaPlaybackSink::pop_feeder_24k_chunk() noexcept
{
    const std::size_t thresh = saved_cfg_.startup_prebuffer_samples_24k;
    const uint64_t drain_epoch = drain_req_epoch_.load( std::memory_order_acquire );
    const bool drain_flushing = ( drain_epoch != seen_drain_epoch_ );
    seen_drain_epoch_ = drain_epoch;
    if ( thresh > 0u && prebuffering_ )
    {
        const std::size_t avail = tx_24k_ring_.size_approx();
        if ( avail == 0u )
        {
            reset_prebuffer_state( seen_drain_epoch_ );
            return 0u;
        }
        const bool ready = ( avail >= thresh ) || drain_flushing;
        if ( !ready )
        {
            ++prebuffer_total_ticks_;
            if ( avail > prebuffer_last_avail_ )
            {
                prebuffer_last_avail_ = avail;
                prebuffer_stall_ticks_ = 0u;
            }
            else
            {
                ++prebuffer_stall_ticks_;
            }
            const bool stalled = ( prebuffer_stall_ticks_ >= kPlaybackPrebufferMaxWaitTicks ) ||
                                 ( prebuffer_total_ticks_ >= kPlaybackPrebufferMaxTotalWaitTicks );
            if ( !stalled )
            {
                return 0u;
            }
        }
        reset_prebuffer_state( seen_drain_epoch_ );
        prebuffering_ = false;
    }
    const std::size_t got = tx_24k_ring_.pop_n( feeder_24k_buf_.data(), kPlaybackFeederChunk24k );
    if ( got < kPlaybackFeederChunk24k && thresh > 0u )
    {
        reset_prebuffer_state( seen_drain_epoch_ );
    }
    return got;
}

void AlsaPlaybackSink::begin_stream_fade( const uint64_t req_epoch ) noexcept
{
    seen_abort_epoch_ = req_epoch;
    reset_prebuffer_state( drain_req_epoch_.load( std::memory_order_acquire ) );
    tx_24k_ring_.discard_all();
    upsampler_.reset();
    downsampler_.reset();
    ref_16k_fill_ = 0u;
    active_fade_start_ = last_sample_48k_;
    active_fade_pos_ = 0u;
    active_fade_rem_ = fade_samples_;
}

bool AlsaPlaybackSink::fill_feeder_chunk( bool& push_ref_out ) noexcept
{
    if ( warmup_silence_rem_ > 0u )
    {
        std::fill_n( mono_48k_buf_.data(), kPlaybackFeederChunk48k, static_cast<int16_t>( 0 ) );
        warmup_silence_rem_ -= std::min( warmup_silence_rem_, kPlaybackFeederChunk48k );
        push_ref_out = false;
        return true;
    }
    if ( active_fade_rem_ > 0u )
    {
        const uint32_t n = std::min<uint32_t>( active_fade_rem_, static_cast<uint32_t>( kPlaybackFeederChunk48k ) );
        for ( uint32_t i = 0u; i < n; ++i )
        {
            const double gain = fade_gain( active_fade_pos_ + i, fade_samples_, fade_curve_ );
            mono_48k_buf_[i] = static_cast<int16_t>( std::lrint( static_cast<double>( active_fade_start_ ) * gain ) );
        }
        std::fill_n( mono_48k_buf_.data() + n, kPlaybackFeederChunk48k - n, static_cast<int16_t>( 0 ) );
        active_fade_pos_ += n;
        active_fade_rem_ -= n;
        for ( std::size_t j = 0u; j < kPlaybackFeederChunk16k; ++j )
        {
            const int32_t sum = static_cast<int32_t>( mono_48k_buf_[j * 3u] ) +
                                static_cast<int32_t>( mono_48k_buf_[( j * 3u ) + 1u] ) +
                                static_cast<int32_t>( mono_48k_buf_[( j * 3u ) + 2u] );
            ref_16k_frame_[j] = static_cast<int16_t>( sum / 3 );
        }
        push_ref_out = true;
        return true;
    }
    const std::size_t got = pop_feeder_24k_chunk();
    if ( got < kPlaybackFeederChunk24k )
    {
        std::fill_n( feeder_24k_buf_.data() + got, kPlaybackFeederChunk24k - got, 0.0f );
    }
    std::size_t out_48k = 0u;
    const Status us = upsampler_.process_float_to_s16( feeder_24k_buf_.data(), kPlaybackFeederChunk24k,
                                                       mono_48k_buf_.data(), mono_48k_buf_.size(), out_48k );
    std::size_t out_16k = 0u;
    const Status ds = downsampler_.process_float_to_s16( feeder_24k_buf_.data(), kPlaybackFeederChunk24k,
                                                         ref_16k_frame_.data(), ref_16k_frame_.size(), out_16k );
    if ( !us.ok() || out_48k != kPlaybackFeederChunk48k || !ds.ok() || out_16k != kPlaybackFeederChunk16k )
    {
        return false;
    }
    push_ref_out = true;
    return true;
}

int64_t AlsaPlaybackSink::query_delay_frames_locked() noexcept
{
    if ( ops_.delay == nullptr || pcm_ == nullptr )
    {
        return kTimingDelayUnknown;
    }
    long d = 0;
    const int drc = ops_.delay( ops_.ctx, pcm_, &d );
    if ( drc != 0 )
    {
        delay_error_count_atomic_.fetch_add( 1uLL, std::memory_order_relaxed );
        return kTimingDelayUnknown;
    }
    return static_cast<int64_t>( d );
}

void AlsaPlaybackSink::publish_timing_snapshot_locked( const int64_t writei_ns,
                                                       const int64_t delay_frames_48k,
                                                       const bool lock_ref_mu ) noexcept
{
    last_writei_ns_atomic_.store( writei_ns, std::memory_order_release );
    last_delay_frames_atomic_.store( delay_frames_48k, std::memory_order_release );
    PlaybackTimingSnapshot snap {};
    snap.reopen_epoch = reopen_epoch_atomic_.load( std::memory_order_acquire );
    snap.last_writei_ns = writei_ns;
    snap.delay_frames_48k = delay_frames_48k;
    snap.xrun_count = xrun_count_atomic_.load( std::memory_order_acquire );
    snap.continuous = continuous_active_.load( std::memory_order_acquire );
    if ( lock_ref_mu && aec_ref_mu_ != nullptr )
    {
        const std::lock_guard<light_ai::platform::PiMutex> ref_lk( *aec_ref_mu_ );
        published_timing_ = snap;
        return;
    }
    published_timing_ = snap;
}

void AlsaPlaybackSink::log_write_error_rate_limited_locked( const long rc,
                                                            const std::size_t partial_offset,
                                                            const std::size_t frame_count ) noexcept
{
    if ( log_ == nullptr )
    {
        return;
    }
    const int64_t now_ns = mono_now_ns_locked();
    const bool due = ( last_write_err_log_ns_ == 0LL ) ||
                     ( now_ns >= last_write_err_log_ns_ &&
                       ( now_ns - last_write_err_log_ns_ ) >= kPlaybackWriteErrLogIntervalNs );
    if ( !due )
    {
        return;
    }
    last_write_err_log_ns_ = now_ns;
    try
    {
        log_->error() << "alsa_playback: unrecoverable writei error rc=" << rc
                      << " partial=" << partial_offset << "/" << frame_count
                      << " write_err=" << write_error_count_atomic_.load( std::memory_order_relaxed )
                      << " partial_err=" << partial_write_error_count_atomic_.load( std::memory_order_relaxed )
                      << " routing to reopen\n";
    }
    catch ( const std::exception& )
    {
        // Keep noexcept guarantee if a synchronous test ostream throws.
    }
}

void AlsaPlaybackSink::route_unrecoverable_write_error_locked( const long rc,
                                                               const std::size_t partial_offset,
                                                               const std::size_t frame_count ) noexcept
{
    write_error_count_atomic_.fetch_add( 1uLL, std::memory_order_relaxed );
    if ( partial_offset > 0u )
    {
        partial_write_error_count_atomic_.fetch_add( 1uLL, std::memory_order_relaxed );
        reopen_epoch_atomic_.fetch_add( 1uLL, std::memory_order_acq_rel );
    }
    log_write_error_rate_limited_locked( rc, partial_offset, frame_count );
    if ( pcm_ != nullptr )
    {
        ops_.close( ops_.ctx, pcm_ );
        pcm_ = nullptr;
        has_reopen_backoff_ = true;
        last_reopen_fail_ns_ = mono_now_ns_locked();
    }
    reopen_pending_ = true;
    reopen_pending_atomic_.store( true, std::memory_order_release );
    publish_timing_snapshot_locked( last_writei_ns_local_, kTimingDelayUnknown, true );
}

void AlsaPlaybackSink::push_ref_frame_direct_locked( const int64_t writei_ns ) noexcept
{
    if ( aec_ref_ring_ == nullptr )
    {
        return;
    }
    AudioFrame frame {};
    std::copy_n( ref_16k_frame_.data(), kAudioFrameSamples, frame.pcm.data() );
    frame.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
    frame.timestamp_ns = writei_ns;
    frame.seq = aec_ref_ring_->pushed_count();
    aec_ref_ring_->push_overwrite( frame );
}

bool AlsaPlaybackSink::feeder_tick() noexcept
{
    if ( reset_reopen_req_.exchange( false, std::memory_order_acq_rel ) && reopen_pending_ )
    {
        reset_reopen_budget_locked();
    }
    if ( pcm_ == nullptr )
    {
        try_reopen_if_pending_locked( true );
        if ( pcm_ == nullptr )
        {
            return false;
        }
    }
    const uint64_t req = abort_req_epoch_.load( std::memory_order_acquire );
    if ( req != seen_abort_epoch_ )
    {
        begin_stream_fade( req );
    }
    bool push_ref = false;
    if ( !fill_feeder_chunk( push_ref ) )
    {
        return false;
    }
    const Status ws = write_pcm_frames_locked( mono_48k_buf_.data(), kPlaybackFeederChunk48k, false, true );
    if ( !ws.ok() )
    {
        return false;
    }
    const int64_t d = query_delay_frames_locked();
    const int64_t writei_ns = last_writei_ns_local_;
    if ( aec_ref_mu_ != nullptr )
    {
        const std::lock_guard<light_ai::platform::PiMutex> ref_lk( *aec_ref_mu_ );
        if ( push_ref )
        {
            push_ref_frame_direct_locked( writei_ns );
        }
        publish_timing_snapshot_locked( writei_ns, d, false );
        return true;
    }
    if ( push_ref )
    {
        push_ref_frame_direct_locked( writei_ns );
    }
    publish_timing_snapshot_locked( writei_ns, d, false );
    return true;
}

void AlsaPlaybackSink::feeder_loop() noexcept
{
    while ( !feeder_stop_.load( std::memory_order_acquire ) )
    {
        if ( !feeder_tick() )
        {
            feeder_wait_backoff();
        }
    }
}

bool AlsaPlaybackSink::step_continuous_feeder_once() noexcept
{
    if ( !continuous_active_.load( std::memory_order_acquire ) || feeder_thread_.joinable() )
    {
        return false;
    }
    return feeder_tick();
}

void AlsaPlaybackSink::close() noexcept
{
    stop_feeder_unlocked();
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    stop_efd_.close();
    close_pcm_locked();
    owned_lib_.unload();
}

void AlsaPlaybackSink::record_recent_48k_locked( const int16_t* const mono_48k, const std::size_t frame_count ) noexcept
{
    constexpr std::size_t mask = kPlaybackHistoryFrames - 1u;
    for ( std::size_t i = 0u; i < frame_count; ++i )
    {
        recent_48k_[recent_write_pos_] = mono_48k[i];
        recent_write_pos_ = ( recent_write_pos_ + 1u ) & mask;
    }
    recent_filled_ = std::min( recent_filled_ + frame_count, kPlaybackHistoryFrames );
}

void AlsaPlaybackSink::build_history_fade_locked( const std::size_t rewind_frames, const uint32_t fade_len ) noexcept
{
    constexpr std::size_t mask = kPlaybackHistoryFrames - 1u;
    const std::size_t avail = std::min( rewind_frames, recent_filled_ );
    const std::size_t start_idx = ( recent_write_pos_ + kPlaybackHistoryFrames - avail ) & mask;
    for ( uint32_t i = 0u; i < fade_len; ++i )
    {
        const int16_t sample = ( i < avail ) ? recent_48k_[( start_idx + i ) & mask] : last_sample_48k_;
        const double gain = fade_gain( i, fade_len, fade_curve_ );
        fade_48k_buf_[i] = static_cast<int16_t>( std::lrint( static_cast<double>( sample ) * gain ) );
    }
}

bool AlsaPlaybackSink::recover_suspend_locked( const bool allow_during_barge_in ) noexcept
{
    if ( ops_.resume != nullptr )
    {
        for ( int poll = 0; poll < kMaxResumePolls; ++poll )
        {
            if ( !allow_during_barge_in && barge_in_latched_.load( std::memory_order_acquire ) )
            {
                return false;
            }
            const int rc = ops_.resume( ops_.ctx, pcm_ );
            if ( rc == 0 )
            {
                reopen_epoch_atomic_.fetch_add( 1uLL, std::memory_order_acq_rel );
                const int64_t d = query_delay_frames_locked();
                publish_timing_snapshot_locked( last_writei_ns_local_, d, true );
                return true;
            }
            if ( rc != -EAGAIN )
            {
                break;
            }
        }
    }
    return reopen_pcm_locked( true );
}

bool AlsaPlaybackSink::handle_write_error_locked( const long rc,
                                                  int& xrun_retries,
                                                  int& transient_retries,
                                                  const bool allow_during_barge_in ) noexcept
{
    if ( rc == -EINTR || rc == -EAGAIN )
    {
        if ( transient_retries >= kMaxTransientRetries )
        {
            return false;
        }
        ++transient_retries;
        return allow_during_barge_in || !barge_in_latched_.load( std::memory_order_acquire );
    }
    if ( rc == -EPIPE && xrun_retries < kMaxXrunRetries )
    {
        ++xrun_retries;
        ++xrun_count_;
        xrun_count_atomic_.store( xrun_count_, std::memory_order_release );
        return reopen_pcm_locked( true );
    }
    if ( rc == -ESTRPIPE && xrun_retries < kMaxXrunRetries )
    {
        ++xrun_retries;
        ++xrun_count_;
        xrun_count_atomic_.store( xrun_count_, std::memory_order_release );
        return recover_suspend_locked( allow_during_barge_in );
    }
    return false;
}

const int16_t* AlsaPlaybackSink::prepare_write_source_locked( const int16_t* const mono_48k,
                                                              const std::size_t frame_count ) noexcept
{
    if ( active_channels_ != 2u )
    {
        return mono_48k;
    }
    for ( std::size_t i = 0u; i < frame_count; ++i )
    {
        stereo_48k_buf_[i * 2u] = mono_48k[i];
        stereo_48k_buf_[( i * 2u ) + 1u] = mono_48k[i];
    }
    return stereo_48k_buf_.data();
}

void AlsaPlaybackSink::record_write_progress_locked( const int16_t* const mono_48k,
                                                     const std::size_t offset,
                                                     const std::size_t wrote,
                                                     const std::size_t rem,
                                                     const bool record_history ) noexcept
{
    if ( wrote < rem )
    {
        partial_write_count_atomic_.fetch_add( 1uLL, std::memory_order_relaxed );
    }
    if ( record_history )
    {
        record_recent_48k_locked( mono_48k + offset, wrote );
    }
    frames_written_48k_ += wrote;
    frames_written_atomic_.store( frames_written_48k_, std::memory_order_release );
    last_writei_ns_local_ = mono_now_ns_locked();
    if ( !continuous_active_.load( std::memory_order_acquire ) )
    {
        last_writei_ns_atomic_.store( last_writei_ns_local_, std::memory_order_release );
    }
    last_sample_48k_ = mono_48k[( offset + wrote ) - 1u];
}

Status AlsaPlaybackSink::write_pcm_frames_locked( const int16_t* const mono_48k,
                                                  const std::size_t frame_count,
                                                  const bool record_history,
                                                  const bool allow_during_barge_in ) noexcept
{
    const int16_t* const src = prepare_write_source_locked( mono_48k, frame_count );
    std::size_t offset = 0u;
    int xrun_retries = 0;
    int transient_retries = 0;
    while ( offset < frame_count )
    {
        if ( !allow_during_barge_in && barge_in_latched_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Busy, "alsa_playback: barge-in abort latched" );
        }
        const std::size_t rem = frame_count - offset;
        const int16_t* const ptr = src + ( offset * active_channels_ );
        const long rc = ops_.writei( ops_.ctx, pcm_, ptr, static_cast<unsigned long>( rem ) );
        if ( rc > 0 )
        {
            const std::size_t wrote = std::min<std::size_t>( static_cast<std::size_t>( rc ), rem );
            record_write_progress_locked( mono_48k, offset, wrote, rem, record_history );
            offset += wrote;
            continue;
        }
        if ( handle_write_error_locked( rc, xrun_retries, transient_retries, allow_during_barge_in ) )
        {
            continue;
        }
        if ( !allow_during_barge_in && barge_in_latched_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Busy, "alsa_playback: barge-in abort latched" );
        }
        route_unrecoverable_write_error_locked( rc, offset, frame_count );
        return make_status( Errc::Failed, "alsa_playback: snd_pcm_writei failed" );
    }
    return {};
}

void AlsaPlaybackSink::emit_aec_ref_frame_locked( AudioFrame& frame, const bool publish_non_continuous ) noexcept
{
    // Non-continuous mode avoids per-chunk snd_pcm_delay syscalls (M1); third arg is take_ref_lock.
    if ( aec_ref_mu_ != nullptr )
    {
        const std::lock_guard<light_ai::platform::PiMutex> ref_lk( *aec_ref_mu_ );
        frame.seq = aec_ref_ring_->pushed_count();
        aec_ref_ring_->push_overwrite( frame );
        if ( publish_non_continuous )
        {
            publish_timing_snapshot_locked( last_writei_ns_local_, kTimingDelayUnknown, false );
        }
        return;
    }
    frame.seq = aec_ref_ring_->pushed_count();
    aec_ref_ring_->push_overwrite( frame );
    if ( publish_non_continuous )
    {
        publish_timing_snapshot_locked( last_writei_ns_local_, kTimingDelayUnknown, false );
    }
}

void AlsaPlaybackSink::push_aec_ref_chunk_locked( const float* const pcm_24k, const std::size_t count ) noexcept
{
    if ( aec_ref_ring_ == nullptr )
    {
        return;
    }
    const bool publish_non_continuous = !saved_cfg_.continuous_stream;
    std::size_t produced = 0u;
    const bool have_pcm = ( count > 0u ) &&
                          downsampler_.process_float_to_s16( pcm_24k, count, ref_16k_tmp_.data(),
                                                             ref_16k_tmp_.size(), produced ).ok() &&
                          ( produced > 0u );
    if ( !have_pcm )
    {
        if ( publish_non_continuous )
        {
            // take_ref_lock=true: acquires *aec_ref_mu_ (when non-null) inside publish_timing_snapshot_locked.
            publish_timing_snapshot_locked( last_writei_ns_local_, kTimingDelayUnknown, true );
        }
        return;
    }

    bool published = false;
    std::size_t idx = 0u;
    while ( idx < produced )
    {
        const std::size_t room = kAudioFrameSamples - ref_16k_fill_;
        const std::size_t take = std::min( room, produced - idx );
        std::copy_n( ref_16k_tmp_.data() + idx, take, ref_16k_frame_.data() + ref_16k_fill_ );
        ref_16k_fill_ += take;
        idx += take;
        if ( ref_16k_fill_ == kAudioFrameSamples )
        {
            AudioFrame frame {};
            std::copy_n( ref_16k_frame_.data(), kAudioFrameSamples, frame.pcm.data() );
            frame.sample_count = static_cast<uint16_t>( kAudioFrameSamples );
            frame.timestamp_ns = publish_non_continuous ? last_writei_ns_local_ : 0LL;
            emit_aec_ref_frame_locked( frame, publish_non_continuous );
            published = true;
            ref_16k_fill_ = 0u;
        }
    }
    if ( !published && publish_non_continuous )
    {
        // take_ref_lock=true: acquires *aec_ref_mu_ (when non-null) inside publish_timing_snapshot_locked.
        publish_timing_snapshot_locked( last_writei_ns_local_, kTimingDelayUnknown, true );
    }
}

Status AlsaPlaybackSink::check_writable_locked() const noexcept
{
    if ( pcm_ == nullptr )
    {
        return make_status( Errc::Failed, "alsa_playback: sink not open" );
    }
    if ( barge_in_latched_.load( std::memory_order_acquire ) )
    {
        return make_status( Errc::Busy, "alsa_playback: barge-in abort latched" );
    }
    return {};
}

Status AlsaPlaybackSink::enqueue_24k_continuous( const float* const pcm_24k, const std::size_t count ) noexcept
{
    if ( !open_state_.load( std::memory_order_acquire ) )
    {
        return make_status( Errc::Failed, "alsa_playback: sink not open" );
    }
    if ( barge_in_latched_.load( std::memory_order_acquire ) )
    {
        return make_status( Errc::Busy, "alsa_playback: barge-in abort latched" );
    }
    if ( count == 0u )
    {
        return {};
    }
    if ( !tx_24k_ring_.push_all( pcm_24k, count ) )
    {
        return make_status( Errc::Busy, "alsa_playback: continuous tx ring full" );
    }
    return {};
}

Status AlsaPlaybackSink::write_24k_float( const float* const pcm_24k, const std::size_t count ) noexcept
{
    if ( count > 0u && pcm_24k == nullptr )
    {
        return make_status( Errc::Invalid, "alsa_playback: null input buffer" );
    }
    const auto is_fin = []( const float v ) noexcept { return std::isfinite( v ); };
    if ( count > 0u && !std::all_of( pcm_24k, pcm_24k + count, is_fin ) )
    {
        return make_status( Errc::Invalid, "alsa_playback: non-finite input sample" );
    }
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        return enqueue_24k_continuous( pcm_24k, count );
    }
    if ( count == 0u )
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        try_reopen_if_pending_locked();
        return check_writable_locked();
    }

    std::size_t offset = 0u;
    while ( offset < count )
    {
        if ( barge_in_latched_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Busy, "alsa_playback: barge-in abort latched" );
        }
        const std::size_t chunk = std::min( kPlaybackMaxChunk24k, count - offset );
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        try_reopen_if_pending_locked();
        const Status ready = check_writable_locked();
        if ( !ready.ok() )
        {
            return ready;
        }
        std::size_t out_48k = 0u;
        const Status us = upsampler_.process_float_to_s16( pcm_24k + offset, chunk, mono_48k_buf_.data(),
                                                           mono_48k_buf_.size(), out_48k );
        if ( !us.ok() )
        {
            return us;
        }
        const Status ws = write_pcm_frames_locked( mono_48k_buf_.data(), out_48k, true, false );
        if ( !ws.ok() )
        {
            return ws;
        }
        push_aec_ref_chunk_locked( pcm_24k + offset, chunk );
        offset += chunk;
    }
    return {};
}

Status AlsaPlaybackSink::drain() noexcept
{
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        if ( !open_state_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Failed, "alsa_playback: sink not open" );
        }
        if ( reopen_pending_atomic_.load( std::memory_order_acquire ) )
        {
            reset_reopen_req_.store( true, std::memory_order_release );
        }
        if ( !barge_in_latched_.load( std::memory_order_acquire ) )
        {
            drain_req_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
        }
        return {};
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    if ( pcm_ == nullptr )
    {
        if ( reopen_pending_ )
        {
            reset_reopen_budget_locked();
            reset_stream_state_locked();
        }
        return make_status( Errc::Failed, "alsa_playback: sink not open" );
    }
    const int drain_rc = ops_.drain( ops_.ctx, pcm_ );
    const bool reopen_ok = ( pcm_ != nullptr ) ? reopen_pcm_locked( false ) : false;
    reset_stream_state_locked();
    if ( drain_rc < 0 || !reopen_ok )
    {
        return make_status( Errc::Failed, "alsa_playback: drain/reopen failed" );
    }
    return {};
}

bool AlsaPlaybackSink::write_fade_silence_drain_locked( const uint32_t fade_len,
                                                        const std::size_t silence_frames ) noexcept
{
    Status st = write_pcm_frames_locked( fade_48k_buf_.data(), fade_len, false, true );
    std::size_t rem = silence_frames;
    while ( st.ok() && rem > 0u )
    {
        const std::size_t chunk = std::min( rem, kPlaybackDrainSilenceChunkFrames );
        st = write_pcm_frames_locked( silence_48k_buf_.data(), chunk, false, true );
        rem -= chunk;
    }
    if ( st.ok() )
    {
        const int drain_rc = ops_.drain( ops_.ctx, pcm_ );
        if ( drain_rc >= 0 )
        {
            return true;
        }
    }
    if ( pcm_ != nullptr )
    {
        static_cast<void>( ops_.drop( ops_.ctx, pcm_ ) );
    }
    return false;
}

bool AlsaPlaybackSink::try_rewind_fade_locked( bool& ok_out ) noexcept
{
    if ( ops_.delay == nullptr || ops_.rewind == nullptr )
    {
        return false;
    }
    long queued = 0;
    const int delay_rc = ops_.delay( ops_.ctx, pcm_, &queued );
    if ( delay_rc == -EPIPE )
    {
        ok_out = ops_.drop( ops_.ctx, pcm_ ) >= 0;
        return true;
    }
    if ( delay_rc < 0 )
    {
        return false;
    }
    if ( queued <= 0 )
    {
        ok_out = ops_.drop( ops_.ctx, pcm_ ) >= 0;
        return true;
    }
    if ( queued <= kPlaybackRewindMarginFrames )
    {
        build_fade_ramp( last_sample_48k_, fade_samples_, fade_curve_, fade_48k_buf_.data() );
        ok_out = write_fade_silence_drain_locked( fade_samples_, kPlaybackDrainSilenceTotalFrames );
        return true;
    }
    const unsigned long target = static_cast<unsigned long>(
        std::min<long>( queued - kPlaybackRewindMarginFrames, static_cast<long>( kPlaybackHistoryFrames ) ) );
    const long rewound = ops_.rewind( ops_.ctx, pcm_, target );
    if ( rewound == -EPIPE )
    {
        ok_out = ops_.drop( ops_.ctx, pcm_ ) >= 0;
        return true;
    }
    if ( rewound <= 0 )
    {
        return false;
    }
    build_history_fade_locked( static_cast<std::size_t>( rewound ), fade_samples_ );
    ok_out = write_fade_silence_drain_locked( fade_samples_, kPlaybackDrainSilenceTotalFrames );
    return true;
}

Status AlsaPlaybackSink::barge_in_abort() noexcept
{
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        if ( !open_state_.load( std::memory_order_acquire ) )
        {
            return make_status( Errc::Failed, "alsa_playback: sink not open" );
        }
        barge_in_latched_.store( true, std::memory_order_release );
        abort_req_epoch_.fetch_add( 1uLL, std::memory_order_acq_rel );
        barge_in_count_atomic_.fetch_add( 1uLL, std::memory_order_relaxed );
        return {};
    }
    // Latch atomically before acquiring mx_ so any active multi-chunk write_24k_float()
    // yields immediately at the next chunk boundary (< ~11 ms) instead of draining seconds of audio.
    barge_in_latched_.store( true, std::memory_order_release );
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    if ( pcm_ == nullptr )
    {
        barge_in_latched_.store( false, std::memory_order_release );
        if ( reopen_pending_ )
        {
            reset_reopen_budget_locked();
            reset_stream_state_locked();
        }
        return make_status( Errc::Failed, "alsa_playback: sink not open" );
    }
    // Re-latch under mx_ in case a concurrent clear_barge_in() raced between the store above and lock().
    barge_in_latched_.store( true, std::memory_order_release );
    ++barge_in_count_;
    barge_in_count_atomic_.store( barge_in_count_, std::memory_order_release );

    bool fade_ok = false;
    if ( !try_rewind_fade_locked( fade_ok ) )
    {
        fade_ok = ops_.drop( ops_.ctx, pcm_ ) >= 0;
    }
    const bool reopen_ok = reopen_pcm_locked( false );
    reset_stream_state_locked();

    if ( !fade_ok || !reopen_ok )
    {
        return make_status( Errc::Failed, "alsa_playback: barge-in fade/drop/reopen failed" );
    }
    return {};
}

void AlsaPlaybackSink::clear_barge_in() noexcept
{
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        barge_in_latched_.store( false, std::memory_order_release );
        reset_reopen_req_.store( true, std::memory_order_release );
        return;
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    barge_in_latched_.store( false, std::memory_order_release );
    if ( reopen_pending_ )
    {
        reset_reopen_budget_locked();
    }
}

void AlsaPlaybackSink::reset_reopen_budget() noexcept
{
    if ( continuous_active_.load( std::memory_order_acquire ) )
    {
        reset_reopen_req_.store( true, std::memory_order_release );
        return;
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    if ( reopen_pending_ )
    {
        reset_reopen_budget_locked();
        reset_stream_state_locked();
    }
}

PlaybackTimingSnapshot AlsaPlaybackSink::timing_snapshot() const noexcept
{
    PlaybackTimingSnapshot snap {};
    snap.reopen_epoch = reopen_epoch_atomic_.load( std::memory_order_acquire );
    snap.last_writei_ns = last_writei_ns_atomic_.load( std::memory_order_acquire );
    snap.delay_frames_48k = last_delay_frames_atomic_.load( std::memory_order_acquire );
    snap.xrun_count = xrun_count_atomic_.load( std::memory_order_acquire );
    snap.continuous = continuous_active_.load( std::memory_order_acquire );
    return snap;
}

PlaybackTimingSnapshot AlsaPlaybackSink::timing_snapshot_under_ref_lock() const noexcept
{
    if ( aec_ref_mu_ != nullptr )
    {
        return published_timing_;
    }
    return timing_snapshot();
}

}  // namespace light_ai::audio
