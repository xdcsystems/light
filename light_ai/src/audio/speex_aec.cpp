// SPDX-License-Identifier: MIT
// src/audio/speex_aec.cpp
// Mockable dlopen("libspeexdsp.so.1") wrapper for SpeexDSP acoustic echo cancellation.

#include <cstring>
#include <cmath>
#include <dlfcn.h>
#include <numeric>
#include <utility>

#include "audio/speex_aec.hpp"

namespace light_ai::audio
{
namespace
{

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

const SpeexLibHandle* as_lib( const void* const ctx ) noexcept
{
    return static_cast<const SpeexLibHandle*>( ctx );
}

void* dl_state_init( const void* const ctx, const int frame_size, const int filter_length )
{
    return as_lib( ctx )->state_init_fn( frame_size, filter_length );
}

void dl_state_destroy( const void* const ctx, void* const state )
{
    as_lib( ctx )->state_destroy_fn( state );
}

void dl_state_reset( const void* const ctx, void* const state )
{
    as_lib( ctx )->state_reset_fn( state );
}

void dl_cancellation( const void* const ctx,
                      void* const state,
                      const int16_t* const rec,
                      const int16_t* const play,
                      int16_t* const out )
{
    as_lib( ctx )->cancellation_fn( state, rec, play, out );
}

int dl_ctl( const void* const ctx, void* const state, const int request, void* const ptr )
{
    return as_lib( ctx )->ctl_fn( state, request, ptr );
}

bool ops_valid( const SpeexAecOps& ops ) noexcept
{
    return ops.state_init != nullptr && ops.state_destroy != nullptr && ops.state_reset != nullptr &&
           ops.cancellation != nullptr && ops.ctl != nullptr;
}

Status validate_params( const uint32_t frame_size,
                        const uint32_t filter_length,
                        const uint32_t sample_rate_hz ) noexcept
{
    if ( frame_size != kSpeexAecFrameSamples || sample_rate_hz != kSpeexAecSampleRateHz )
    {
        return make_status( Errc::Invalid, "speex_aec: requires 16000 Hz and 160-sample frames" );
    }
    if ( filter_length < kSpeexAecMinFilterLen || filter_length > kSpeexAecMaxFilterLen )
    {
        return make_status( Errc::Invalid, "speex_aec: filter_length out of [160, 4800]" );
    }
    return {};
}

}  // namespace

Status SpeexLibHandle::load( const char* const soname ) noexcept
{
    unload();
    if ( soname == nullptr || soname[0] == '\0' )
    {
        return make_status( Errc::Invalid, "speex_aec: empty soname" );
    }
    void* const h = ::dlopen( soname, RTLD_NOW | RTLD_LOCAL );
    if ( h == nullptr )
    {
        return make_status( Errc::Absent, "speex_aec: dlopen(libspeexdsp) failed" );
    }
    StateInitFn init_fn = nullptr;
    StateDestroyFn destroy_fn = nullptr;
    StateResetFn reset_fn = nullptr;
    CancellationFn cancel_fn = nullptr;
    CtlFn ctl = nullptr;
    const bool ok = load_sym( h, "speex_echo_state_init", init_fn ) &&
                    load_sym( h, "speex_echo_state_destroy", destroy_fn ) &&
                    load_sym( h, "speex_echo_state_reset", reset_fn ) &&
                    load_sym( h, "speex_echo_cancellation", cancel_fn ) &&
                    load_sym( h, "speex_echo_ctl", ctl );
    if ( !ok )
    {
        ::dlclose( h );
        return make_status( Errc::Unsupported, "speex_aec: missing required libspeexdsp symbol" );
    }
    dl_handle_ = h;
    state_init_fn = init_fn;
    state_destroy_fn = destroy_fn;
    state_reset_fn = reset_fn;
    cancellation_fn = cancel_fn;
    ctl_fn = ctl;
    return {};
}

void SpeexLibHandle::unload() noexcept
{
    if ( dl_handle_ != nullptr )
    {
        ::dlclose( dl_handle_ );
        dl_handle_ = nullptr;
    }
    state_init_fn = nullptr;
    state_destroy_fn = nullptr;
    state_reset_fn = nullptr;
    cancellation_fn = nullptr;
    ctl_fn = nullptr;
}

void SpeexLibHandle::swap( SpeexLibHandle& other ) noexcept
{
    std::swap( dl_handle_, other.dl_handle_ );
    std::swap( state_init_fn, other.state_init_fn );
    std::swap( state_destroy_fn, other.state_destroy_fn );
    std::swap( state_reset_fn, other.state_reset_fn );
    std::swap( cancellation_fn, other.cancellation_fn );
    std::swap( ctl_fn, other.ctl_fn );
}

SpeexAecOps SpeexLibHandle::make_ops() noexcept
{
    if ( !loaded() )
    {
        return {};
    }
    SpeexAecOps ops {};
    ops.ctx = this;
    ops.state_init = &dl_state_init;
    ops.state_destroy = &dl_state_destroy;
    ops.state_reset = &dl_state_reset;
    ops.cancellation = &dl_cancellation;
    ops.ctl = &dl_ctl;
    return ops;
}

Status SpeexAec::init( const uint32_t frame_size,
                       const uint32_t filter_length,
                       const uint32_t sample_rate_hz,
                       const SpeexAecOps& ops ) noexcept
{
    const Status v = validate_params( frame_size, filter_length, sample_rate_hz );
    if ( !v.ok() )
    {
        return v;
    }
    if ( !ops_valid( ops ) )
    {
        return make_status( Errc::Invalid, "speex_aec: incomplete ops table" );
    }

    void* const new_state = ops.state_init( ops.ctx, static_cast<int>( frame_size ), static_cast<int>( filter_length ) );
    if ( new_state == nullptr )
    {
        return make_status( Errc::Failed, "speex_aec: speex_echo_state_init failed" );
    }
    int rate = static_cast<int>( sample_rate_hz );
    if ( ops.ctl( ops.ctx, new_state, kSpeexEchoSetSamplingRate, &rate ) != 0 )
    {
        ops.state_destroy( ops.ctx, new_state );
        return make_status( Errc::Failed, "speex_aec: SPEEX_ECHO_SET_SAMPLING_RATE failed" );
    }

    destroy_state();
    if ( ops.ctx != &owned_lib_ )
    {
        owned_lib_.unload();
    }
    ops_ = ops;
    state_ = new_state;
    frame_size_ = frame_size;
    filter_length_ = filter_length;
    return {};
}

Status SpeexAec::init_system( const uint32_t frame_size,
                              const uint32_t filter_length,
                              const uint32_t sample_rate_hz,
                              const char* const soname ) noexcept
{
    const Status v = validate_params( frame_size, filter_length, sample_rate_hz );
    if ( !v.ok() )
    {
        return v;
    }
    SpeexLibHandle tmp_lib {};
    const Status ls = tmp_lib.load( soname );
    if ( !ls.ok() )
    {
        return ls;
    }

    destroy_state();
    owned_lib_.unload();
    owned_lib_.swap( tmp_lib );
    const Status st = init( frame_size, filter_length, sample_rate_hz, owned_lib_.make_ops() );
    if ( !st.ok() )
    {
        owned_lib_.unload();
    }
    return st;
}

void SpeexAec::destroy_state() noexcept
{
    if ( state_ != nullptr && ops_.state_destroy != nullptr )
    {
        ops_.state_destroy( ops_.ctx, state_ );
    }
    state_ = nullptr;
    ops_ = {};
    frame_size_ = 0u;
    filter_length_ = 0u;
    erle_collapsed_streak_ = 0u;
    erle_converge_streak_ = 0u;
    erle_reset_count_ = 0u;
    double_talk_frames_ = 0u;
    erle_converged_ = false;
}

void SpeexAec::shutdown() noexcept
{
    destroy_state();
    owned_lib_.unload();
}

void SpeexAec::reset() noexcept
{
    if ( state_ != nullptr && ops_.state_reset != nullptr )
    {
        ops_.state_reset( ops_.ctx, state_ );
    }
    erle_collapsed_streak_ = 0u;
    erle_converge_streak_ = 0u;
    erle_converged_ = false;
}

Status SpeexAec::cancel( const int16_t* const mic_in,
                         const int16_t* const ref_in,
                         int16_t* const clean_out,
                         const std::size_t samples ) noexcept
{
    if ( state_ == nullptr )
    {
        return make_status( Errc::Failed, "speex_aec: not initialized" );
    }
    if ( mic_in == nullptr || ref_in == nullptr || clean_out == nullptr )
    {
        return make_status( Errc::Invalid, "speex_aec: null audio buffer" );
    }
    if ( samples != frame_size_ )
    {
        return make_status( Errc::Invalid, "speex_aec: sample count must equal frame_size" );
    }
    ops_.cancellation( ops_.ctx, state_, mic_in, ref_in, clean_out );
    return {};
}

namespace
{

double sum_energy_sq( const int16_t* const buf, const std::size_t samples ) noexcept
{
    const auto energy_sum = []( const double acc, const int16_t s ) noexcept -> double {
        const double v = static_cast<double>( s );
        return acc + ( v * v );
    };
    return std::accumulate( buf, buf + samples, 0.0, energy_sum );
}

bool compute_erle_db_from_energy( const double mic_e, const double clean_e, float& out_erle_db ) noexcept
{
    if ( !std::isfinite( mic_e ) || !std::isfinite( clean_e ) || mic_e <= 0.0 || clean_e <= 0.0 )
        return false;
    const double erle = 10.0 * std::log10( mic_e / clean_e );
    if ( !std::isfinite( erle ) )
        return false;
    out_erle_db = static_cast<float>( erle );
    return true;
}

}  // namespace

float compute_rms_i16( const int16_t* const samples_in, const std::size_t samples ) noexcept
{
    if ( samples_in == nullptr || samples == 0u )
        return 0.0f;
    const double mean_sq = sum_energy_sq( samples_in, samples ) / static_cast<double>( samples );
    if ( !std::isfinite( mean_sq ) || mean_sq <= 0.0 )
        return 0.0f;
    return static_cast<float>( std::sqrt( mean_sq ) );
}

bool compute_erle_db( const int16_t* const mic_in,
                      const int16_t* const clean_out,
                      const std::size_t samples,
                      float& out_erle_db ) noexcept
{
    if ( mic_in == nullptr || clean_out == nullptr || samples == 0u )
        return false;
    return compute_erle_db_from_energy( sum_energy_sq( mic_in, samples ), sum_energy_sq( clean_out, samples ), out_erle_db );
}

void SpeexAec::update_erle_state( const double erle_db,
                                  const AecErleMonitorConfig& cfg,
                                  AecErleStats& stats ) noexcept
{
    if ( erle_db >= static_cast<double>( cfg.min_erle_db ) )
    {
        erle_collapsed_streak_ = 0u;
        if ( !erle_converged_ )
        {
            ++erle_converge_streak_;
            if ( erle_converge_streak_ >= cfg.converge_frames )
                erle_converged_ = true;
        }
        return;
    }
    if ( !erle_converged_ )
    {
        erle_converge_streak_ = 0u;
        return;
    }
    ++erle_collapsed_streak_;
    if ( erle_collapsed_streak_ >= cfg.debounce_frames )
    {
        reset();
        ++erle_reset_count_;
        stats.reset_triggered = true;
    }
}

Status SpeexAec::cancel_monitored( const int16_t* const mic_in,
                                   const int16_t* const ref_in,
                                   int16_t* const clean_out,
                                   const std::size_t samples,
                                   const AecErleMonitorConfig& cfg,
                                   AecErleStats& out_stats ) noexcept
{
    if ( !std::isfinite( cfg.min_erle_db ) || cfg.min_erle_db < 0.0f || cfg.debounce_frames == 0u ||
         cfg.converge_frames == 0u || !std::isfinite( cfg.min_ref_rms ) || cfg.min_ref_rms <= 0.0f ||
         !std::isfinite( cfg.double_talk_ratio_max ) || cfg.double_talk_ratio_max <= 0.0f )
    {
        return make_status( Errc::Invalid, "speex_aec: invalid ERLE monitor config" );
    }
    const Status st = cancel( mic_in, ref_in, clean_out, samples );
    if ( !st.ok() )
    {
        return st;
    }
    const double mic_e = sum_energy_sq( mic_in, samples );
    const double ref_e = sum_energy_sq( ref_in, samples );
    const double clean_e = sum_energy_sq( clean_out, samples );
    const double inv_n = 1.0 / static_cast<double>( samples );
    const double ref_rms = std::sqrt( ref_e * inv_n );
    const double mic_rms = std::sqrt( mic_e * inv_n );

    AecErleStats stats {};
    if ( ref_rms < static_cast<double>( cfg.min_ref_rms ) )
    {
        erle_collapsed_streak_ = 0u;
        stats.reset_count = erle_reset_count_;
        stats.double_talk_frames = double_talk_frames_;
        stats.converged = erle_converged_;
        out_stats = stats;
        return {};
    }

    constexpr double energy_eps = 1e-6;
    float erle_f = 0.0f;
    const double erle_db = compute_erle_db_from_energy( mic_e, clean_e, erle_f )
                               ? static_cast<double>( erle_f )
                               : ( 10.0 * std::log10( ( mic_e + energy_eps ) / ( clean_e + energy_eps ) ) );
    stats.last_erle_db = static_cast<float>( erle_db );
    stats.valid = true;
    const bool is_double_talk = ( mic_rms > ( ref_rms * static_cast<double>( cfg.double_talk_ratio_max ) ) );
    if ( is_double_talk )
    {
        ++double_talk_frames_;
        stats.collapsed_streak = erle_collapsed_streak_;
        stats.reset_count = erle_reset_count_;
        stats.double_talk_frames = double_talk_frames_;
        stats.converged = erle_converged_;
        out_stats = stats;
        return {};
    }

    update_erle_state( erle_db, cfg, stats );
    stats.collapsed_streak = erle_collapsed_streak_;
    stats.reset_count = erle_reset_count_;
    stats.double_talk_frames = double_talk_frames_;
    stats.converged = erle_converged_;
    out_stats = stats;
    return {};
}

}  // namespace light_ai::audio
