// SPDX-License-Identifier: MIT
// src/audio/alsa_capture.cpp
// ALSA USB-mic capture on A55 (0-3) with runtime dlopen("libasound.so.2"),
// non-blocking capture start/read, integer software VAD, AudioRing, and EventFd wake.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include "audio/alsa_capture.hpp"
#include "core/log.hpp"
#include "core/perf_clock.hpp"
#include "sys/cpu_affinity.hpp"

namespace light_ai::audio
{

namespace
{

bool is_valid_card_id_char( char ch ) noexcept
{
    const auto uch = static_cast<unsigned char>( ch );
    return std::isalnum( uch ) != 0 || ch == '_' || ch == '-';
}

bool ops_complete( const PcmOps& ops ) noexcept
{
    return ops.open != nullptr && ops.close != nullptr && ops.set_params != nullptr && ops.prepare != nullptr &&
           ops.start != nullptr && ops.resume != nullptr && ops.wait != nullptr && ops.readi != nullptr &&
           ops.drop != nullptr;
}

int alsa_open_trampoline( const void* ctx, void** pcm_out, const char* name, int stream, int mode )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->open_fn( pcm_out, name, stream, mode );
}

int alsa_close_trampoline( const void* ctx, void* pcm )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->close_fn( pcm );
}

int alsa_set_params_trampoline( const void* ctx, void* pcm, int format, int access, unsigned int channels, unsigned int rate,
                                int soft_resample, unsigned int latency_us )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->set_params_fn( pcm, format, access, channels, rate, soft_resample, latency_us );
}

int alsa_prepare_trampoline( const void* ctx, void* pcm )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->prepare_fn( pcm );
}

int alsa_start_trampoline( const void* ctx, void* pcm )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->start_fn( pcm );
}

int alsa_resume_trampoline( const void* ctx, void* pcm )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->resume_fn( pcm );
}

int alsa_wait_trampoline( const void* ctx, void* pcm, int timeout_ms )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->wait_fn( pcm, timeout_ms );
}

long alsa_readi_trampoline( const void* ctx, void* pcm, void* buffer, unsigned long size )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->readi_fn( pcm, buffer, size );
}

int alsa_drop_trampoline( const void* ctx, void* pcm )
{
    const auto* lib = static_cast<const AlsaLibHandle*>( ctx );
    return lib->drop_fn( pcm );
}

template <typename FnPtr>
bool load_symbol( void* handle, const char* name, FnPtr& out ) noexcept
{
    static_assert( sizeof( FnPtr ) == sizeof( void* ), "function pointer size must match void*" );
    (void)::dlerror();
    const void* const sym = ::dlsym( handle, name );
    if ( ::dlerror() != nullptr || sym == nullptr )
        return false;
    std::memcpy( &out, &sym, sizeof( out ) );
    return true;
}

bool has_card_index_prefix( std::string_view prefix ) noexcept
{
    const std::size_t first = prefix.find_first_not_of( " \t" );
    if ( first == std::string_view::npos )
        return false;
    const std::size_t last = prefix.find_last_not_of( " \t" );
    const std::string_view digits = prefix.substr( first, last - first + 1u );
    return !digits.empty() && std::all_of( digits.begin(), digits.end(), []( char ch ) noexcept {
        return std::isdigit( static_cast<unsigned char>( ch ) ) != 0;
    } );
}

bool extract_usb_card_id_from_line( std::string_view line, std::string_view& out_id ) noexcept
{
    const std::size_t lb = line.find( '[' );
    if ( lb == std::string_view::npos || !has_card_index_prefix( line.substr( 0u, lb ) ) )
        return false;
    const std::size_t rb = line.find( "]:", lb + 1u );
    if ( rb == std::string_view::npos || rb <= lb + 1u )
        return false;
    const std::string_view after_colon = line.substr( rb + 2u );
    if ( after_colon.find( "USB-Audio" ) == std::string_view::npos )
        return false;

    const std::string_view raw_id = line.substr( lb + 1u, rb - lb - 1u );
    const std::size_t first = raw_id.find_first_not_of( " \t\r" );
    if ( first == std::string_view::npos )
        return false;
    const std::size_t last = raw_id.find_last_not_of( " \t\r" );
    const std::string_view id = raw_id.substr( first, last - first + 1u );
    if ( !std::all_of( id.begin(), id.end(), is_valid_card_id_char ) )
        return false;
    out_id = id;
    return true;
}

int64_t steady_now_ns() noexcept
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>( PerfClock::now().time_since_epoch() ).count();
}

}  // namespace

Status AlsaLibHandle::load( const char* soname ) noexcept
{
    unload();
    if ( soname == nullptr || soname[0] == '\0' )
        return make_status( Errc::Invalid, "alsa soname is empty" );

    void* const handle = ::dlopen( soname, RTLD_LAZY | RTLD_LOCAL );
    if ( handle == nullptr )
        return make_status( Errc::Absent, "dlopen libasound failed" );

    const bool ok = load_symbol( handle, "snd_pcm_open", open_fn ) &&
                    load_symbol( handle, "snd_pcm_close", close_fn ) &&
                    load_symbol( handle, "snd_pcm_set_params", set_params_fn ) &&
                    load_symbol( handle, "snd_pcm_prepare", prepare_fn ) &&
                    load_symbol( handle, "snd_pcm_start", start_fn ) &&
                    load_symbol( handle, "snd_pcm_resume", resume_fn ) &&
                    load_symbol( handle, "snd_pcm_wait", wait_fn ) &&
                    load_symbol( handle, "snd_pcm_readi", readi_fn ) &&
                    load_symbol( handle, "snd_pcm_drop", drop_fn );
    if ( !ok )
    {
        ::dlclose( handle );
        unload();
        return make_status( Errc::Unsupported, "libasound missing required snd_pcm symbols" );
    }
    dl_handle_ = handle;
    return {};
}

void AlsaLibHandle::unload() noexcept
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
    start_fn = nullptr;
    resume_fn = nullptr;
    wait_fn = nullptr;
    readi_fn = nullptr;
    drop_fn = nullptr;
}

PcmOps AlsaLibHandle::make_ops() noexcept
{
    PcmOps ops {};
    if ( dl_handle_ == nullptr )
        return ops;
    ops.ctx = this;
    ops.open = &alsa_open_trampoline;
    ops.close = &alsa_close_trampoline;
    ops.set_params = &alsa_set_params_trampoline;
    ops.prepare = &alsa_prepare_trampoline;
    ops.start = &alsa_start_trampoline;
    ops.resume = &alsa_resume_trampoline;
    ops.wait = &alsa_wait_trampoline;
    ops.readi = &alsa_readi_trampoline;
    ops.drop = &alsa_drop_trampoline;
    return ops;
}

Status select_usb_card_from_text( std::string_view cards_text, std::string& out_device )
{
    std::size_t pos = 0;
    while ( pos < cards_text.size() )
    {
        const std::size_t nl = cards_text.find( '\n', pos );
        const std::size_t end = ( nl == std::string_view::npos ) ? cards_text.size() : nl;
        const std::string_view line = cards_text.substr( pos, end - pos );
        std::string_view id;
        if ( extract_usb_card_id_from_line( line, id ) )
        {
            std::string candidate;
            candidate.reserve( 18u + id.size() );
            candidate.append( "plughw:CARD=" );
            candidate.append( id.data(), id.size() );
            candidate.append( ",DEV=0" );
            out_device = std::move( candidate );
            return {};
        }
        pos = ( nl == std::string_view::npos ) ? cards_text.size() : ( nl + 1u );
    }
    return make_status( Errc::Absent, "no USB-Audio capture card found in /proc/asound/cards" );
}

Status detect_usb_capture_device( std::string& out_device, const char* proc_cards_path )
{
    if ( proc_cards_path == nullptr || proc_cards_path[0] == '\0' )
        return make_status( Errc::Invalid, "proc_cards_path is empty" );

    std::ifstream ifs( proc_cards_path );
    if ( !ifs.is_open() )
        return make_status( Errc::Absent, "cannot open /proc/asound/cards" );

    constexpr std::size_t max_proc_bytes = 16384u;
    std::string content;
    std::array<char, 512u> chunk {};
    while ( content.size() < max_proc_bytes )
    {
        const std::size_t want = std::min( chunk.size(), max_proc_bytes - content.size() );
        ifs.read( chunk.data(), static_cast<std::streamsize>( want ) );
        const std::streamsize got = ifs.gcount();
        if ( got <= 0 )
            break;
        content.append( chunk.data(), static_cast<std::size_t>( got ) );
    }
    return select_usb_card_from_text( content, out_device );
}

Status validate_reconnect_policy( const AlsaReconnectPolicy& policy ) noexcept
{
    if ( policy.budget_ms <= 0 || policy.budget_ms > kAlsaReconnectBudgetMs )
        return make_status( Errc::Invalid, "alsa reconnect budget_ms out of range" );
    if ( policy.initial_backoff_ms <= 0 || policy.initial_backoff_ms > policy.budget_ms ||
         policy.max_backoff_ms < policy.initial_backoff_ms || policy.max_backoff_ms > policy.budget_ms )
        return make_status( Errc::Invalid, "alsa reconnect backoff out of range" );
    if ( policy.slice_ms <= 0 || policy.slice_ms > policy.budget_ms )
        return make_status( Errc::Invalid, "alsa reconnect slice_ms out of range" );
    if ( policy.max_attempts == 0u || policy.max_attempts > 64u )
        return make_status( Errc::Invalid, "alsa reconnect max_attempts out of range" );
    return {};
}

void reset_reconnect_state( AlsaReconnectState& state, const AlsaReconnectPolicy& policy ) noexcept
{
    state.deadline_ns = 0uLL;
    state.attempts = 0u;
    state.next_backoff_ms = policy.initial_backoff_ms;
    state.active = false;
}

ReconnectAction plan_reconnect_step( AlsaReconnectState& state, const AlsaReconnectPolicy& policy,
                                     const uint64_t now_ns, const bool stop_requested, int& out_sleep_ms ) noexcept
{
    if ( stop_requested )
        return ReconnectAction::StopRequested;
    if ( !state.active )
    {
        state.active = true;
        state.attempts = 0u;
        state.next_backoff_ms = policy.initial_backoff_ms;
        const uint64_t budget_ns = static_cast<uint64_t>( policy.budget_ms ) * 1000000uLL;
        const uint64_t max_u64 = std::numeric_limits<uint64_t>::max();
        state.deadline_ns = ( now_ns > max_u64 - budget_ns ) ? max_u64 : ( now_ns + budget_ns );
    }
    if ( state.attempts >= policy.max_attempts || now_ns >= state.deadline_ns )
        return ReconnectAction::Exhausted;
    const uint64_t remain_ns = state.deadline_ns - now_ns;
    const uint64_t remain_ms = ( remain_ns / 1000000uLL ) + ( ( ( remain_ns % 1000000uLL ) != 0uLL ) ? 1uLL : 0uLL );
    const int capped_remain = static_cast<int>( std::min<uint64_t>( remain_ms, static_cast<uint64_t>( policy.budget_ms ) ) );
    const int sleep_ms = std::min( state.next_backoff_ms, std::max( 1, capped_remain ) );
    ++state.attempts;
    const int64_t doubled_ms = static_cast<int64_t>( state.next_backoff_ms ) * 2LL;
    state.next_backoff_ms = static_cast<int>( std::min<int64_t>( doubled_ms, static_cast<int64_t>( policy.max_backoff_ms ) ) );
    out_sleep_ms = sleep_ms;
    return ReconnectAction::Retry;
}

Status validate_alsa_capture_config( const AlsaCaptureConfig& cfg ) noexcept
{
    if ( cfg.device_name.empty() )
        return make_status( Errc::Invalid, "alsa device_name is empty" );
    if ( cfg.sample_rate_hz != kAudioSampleRateHz )
        return make_status( Errc::Unsupported, "alsa sample_rate_hz must be 16000" );
    if ( cfg.channels == 0u || cfg.channels > kAlsaMaxChannels )
        return make_status( Errc::Invalid, "alsa channels must be 1 or 2" );
    if ( cfg.period_frames != kAudioFrameSamples )
        return make_status( Errc::Unsupported, "alsa period_frames must be 160 (10 ms)" );
    if ( cfg.periods < kAlsaMinPeriods || cfg.periods > kAlsaMaxPeriods )
        return make_status( Errc::Invalid, "alsa periods must be in [4, 8]" );
    const uint32_t max_ch = cfg.allow_stereo_fallback ? kAlsaMaxChannels : cfg.channels;
    const std::size_t dma_bytes = static_cast<std::size_t>( cfg.periods ) *
                                  static_cast<std::size_t>( cfg.period_frames ) *
                                  static_cast<std::size_t>( max_ch ) * sizeof( int16_t );
    if ( dma_bytes > kAlsaMaxDmaBufferBytes )
        return make_status( Errc::Invalid, "alsa DMA buffer exceeds 64 KiB budget" );
    if ( cfg.wait_timeout_ms < kAlsaMinWaitTimeoutMs || cfg.wait_timeout_ms > kAlsaMaxWaitTimeoutMs )
        return make_status( Errc::Invalid, "alsa wait_timeout_ms out of range" );
    const Status rec_st = validate_reconnect_policy( cfg.reconnect );
    if ( !rec_st.ok() )
        return rec_st;
    return validate_vad_config( cfg.vad );
}

void downmix_stereo_to_mono( const int16_t* interleaved_stereo, int16_t* mono_out, std::size_t frames ) noexcept
{
    if ( interleaved_stereo == nullptr || mono_out == nullptr )
        return;
    for ( std::size_t i = 0; i < frames; ++i )
    {
        const int32_t left = static_cast<int32_t>( interleaved_stereo[i * 2u] );
        const int32_t right = static_cast<int32_t>( interleaved_stereo[i * 2u + 1u] );
        mono_out[i] = static_cast<int16_t>( ( left + right ) / 2 );
    }
}

Status AlsaCapture::resolve_device_and_ops( const AlsaCaptureConfig& cfg, const PcmOps* ops_override,
                                            std::string& out_device, PcmOps& out_ops ) noexcept
{
    std::string device;
    try
    {
        device = cfg.device_name;
        if ( device == "auto" )
        {
            const Status det = detect_usb_capture_device( device, cfg.proc_cards_path.c_str() );
            if ( !det.ok() )
                return det;
        }
    }
    catch ( const std::exception& )
    {
        return make_status( Errc::NoMemory, "device string allocation failed" );
    }

    if ( ops_override != nullptr )
    {
        if ( !ops_complete( *ops_override ) )
            return make_status( Errc::Invalid, "incomplete PcmOps table" );
        out_device = std::move( device );
        out_ops = *ops_override;
        return {};
    }

    const Status load_st = lib_.load();
    if ( !load_st.ok() )
        return load_st;
    out_device = std::move( device );
    out_ops = lib_.make_ops();
    return {};
}

Status AlsaCapture::open_and_configure_pcm( const AlsaCaptureConfig& cfg, const std::string& device, const PcmOps& ops,
                                            void*& out_pcm, uint32_t& out_channels ) noexcept
{
    void* pcm = nullptr;
    const int open_rc = ops.open( ops.ctx, &pcm, device.c_str(), kSndPcmStreamCapture, kSndPcmNonblock );
    if ( open_rc < 0 || pcm == nullptr )
        return sdk_status( Errc::Absent, "snd_pcm_open failed", open_rc );

    constexpr unsigned int period_us = 10000u;
    const unsigned int latency_us = static_cast<unsigned int>( cfg.periods ) * period_us;
    uint32_t chosen_ch = cfg.channels;
    int params_rc = ops.set_params( ops.ctx, pcm, kSndPcmFormatS16Le, kSndPcmAccessRwInterleaved, chosen_ch,
                                    cfg.sample_rate_hz, 1, latency_us );
    if ( params_rc < 0 && cfg.channels == 1u && cfg.allow_stereo_fallback )
    {
        chosen_ch = 2u;
        params_rc = ops.set_params( ops.ctx, pcm, kSndPcmFormatS16Le, kSndPcmAccessRwInterleaved, chosen_ch,
                                    cfg.sample_rate_hz, 1, latency_us );
    }
    if ( params_rc < 0 )
    {
        ops.close( ops.ctx, pcm );
        return sdk_status( Errc::Unsupported, "snd_pcm_set_params failed", params_rc );
    }

    const int prep_rc = ops.prepare( ops.ctx, pcm );
    if ( prep_rc < 0 )
    {
        ops.close( ops.ctx, pcm );
        return sdk_status( Errc::Failed, "snd_pcm_prepare failed", prep_rc );
    }

    const int start_rc = ops.start( ops.ctx, pcm );
    if ( start_rc < 0 )
    {
        ops.close( ops.ctx, pcm );
        return sdk_status( Errc::Failed, "snd_pcm_start failed", start_rc );
    }

    out_pcm = pcm;
    out_channels = chosen_ch;
    return {};
}

void AlsaCapture::rollback_start_failure() noexcept
{
    close_pcm();
    wake_efd_.close();
    lib_.unload();
    ops_ = PcmOps {};
    resolved_device_.clear();
    cfg_ = AlsaCaptureConfig {};
    active_channels_ = 1u;
    external_wake_efd_ = nullptr;
    external_stop_ = nullptr;
    log_ = nullptr;
}

Status AlsaCapture::start( const AlsaCaptureConfig& cfg, const Log* log,
                           light_ai::platform::EventFd* external_wake_efd, const PcmOps* ops_override,
                           const StopFlag* external_stop ) noexcept
{
    if ( started_ )
        return make_status( Errc::Busy, "alsa capture already running" );

    const Status cfg_st = validate_alsa_capture_config( cfg );
    if ( !cfg_st.ok() )
        return cfg_st;

    std::string device;
    PcmOps ops {};
    const Status res_st = resolve_device_and_ops( cfg, ops_override, device, ops );
    if ( !res_st.ok() )
        return res_st;

    AlsaCaptureConfig cfg_copy;
    try
    {
        cfg_copy = cfg;
    }
    catch ( const std::exception& )
    {
        lib_.unload();
        return make_status( Errc::NoMemory, "config copy allocation failed" );
    }

    void* pcm = nullptr;
    uint32_t chosen_ch = cfg.channels;
    const Status open_st = open_and_configure_pcm( cfg_copy, device, ops, pcm, chosen_ch );
    if ( !open_st.ok() )
    {
        lib_.unload();
        return open_st;
    }

    if ( !wake_efd_.open() )
    {
        ops.close( ops.ctx, pcm );
        lib_.unload();
        return errno_status( Errc::Failed, "eventfd open failed", errno );
    }

    VadTrigger new_vad;
    const Status vad_st = new_vad.configure( cfg_copy.vad );
    if ( !vad_st.ok() )
    {
        wake_efd_.close();
        ops.close( ops.ctx, pcm );
        lib_.unload();
        return vad_st;
    }

    return commit_and_launch_worker( std::move( cfg_copy ), std::move( device ), ops, pcm, chosen_ch, new_vad, log,
                                     external_wake_efd, external_stop );
}

Status AlsaCapture::commit_and_launch_worker( AlsaCaptureConfig&& cfg_copy, std::string&& device, const PcmOps& ops,
                                              void* pcm, uint32_t chosen_ch, const VadTrigger& new_vad, const Log* log,
                                              light_ai::platform::EventFd* external_wake_efd,
                                              const StopFlag* external_stop ) noexcept
{
    cfg_ = std::move( cfg_copy );
    resolved_device_ = std::move( device );
    ops_ = ops;
    pcm_ = pcm;
    active_channels_ = chosen_ch;
    vad_ = new_vad;
    log_ = log;
    external_wake_efd_ = external_wake_efd;
    external_stop_ = external_stop;
    stop_req_.store( false, std::memory_order_release );

    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        ring_.clear();
        stats_ = AlsaCaptureStats {};
        stats_.active_channels = active_channels_;
        stats_.running = true;
    }

    const Status th_st = worker_.start<AlsaCapture, &AlsaCapture::capture_loop>( *this, cfg_.thread_stack_bytes );
    if ( !th_st.ok() )
    {
        rollback_start_failure();
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        stats_ = AlsaCaptureStats {};
        stats_.last_error = th_st.code();
        return th_st;
    }

    started_ = true;
    return {};
}

void AlsaCapture::stop() noexcept
{
    if ( !started_ )
        return;
    stop_req_.store( true, std::memory_order_release );
    worker_.join();
    close_pcm();
    wake_efd_.close();
    lib_.unload();
    ops_ = PcmOps {};
    external_wake_efd_ = nullptr;
    external_stop_ = nullptr;
    started_ = false;
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        stats_.running = false;
    }
}

void AlsaCapture::close_pcm() noexcept
{
    if ( pcm_ != nullptr && ops_.close != nullptr )
    {
        if ( ops_.drop != nullptr )
            ops_.drop( ops_.ctx, pcm_ );
        ops_.close( ops_.ctx, pcm_ );
        pcm_ = nullptr;
    }
}

bool AlsaCapture::stop_requested() const noexcept
{
    return stop_req_.load( std::memory_order_acquire ) ||
           ( external_stop_ != nullptr && external_stop_->requested() );
}

bool AlsaCapture::sleep_backoff_interruptible( const int sleep_ms ) const noexcept
{
    int remaining = sleep_ms;
    const int slice = std::max( 1, cfg_.reconnect.slice_ms );
    while ( remaining > 0 )
    {
        if ( stop_requested() )
            return false;
        const int step = std::min( remaining, slice );
        // Sleep: back-off after a lost USB microphone, in slices so that stop is seen (event wait: PR-THR-01).
        std::this_thread::sleep_for( std::chrono::milliseconds( step ) );
        remaining -= step;
    }
    return !stop_requested();
}

bool AlsaCapture::resolve_reconnect_device( const std::string& fallback_device, std::string& out_device ) const noexcept
{
    try
    {
        if ( cfg_.device_name == "auto" )
            return detect_usb_capture_device( out_device, cfg_.proc_cards_path.c_str() ).ok();
        out_device = fallback_device;
        return !out_device.empty();
    }
    catch ( const std::exception& )
    {
        return false;
    }
}

bool AlsaCapture::attempt_usb_reconnect( AlsaReconnectState& rec_state, std::string& active_device,
                                         bool& pending_xrun_flag ) noexcept
{
    close_pcm();
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        stats_.reconnecting = true;
    }
    int sleep_ms = 0;
    ReconnectAction action = ReconnectAction::Exhausted;
    const uint32_t max_iters = cfg_.reconnect.max_attempts + 1u;
    for ( uint32_t iter = 0u; iter < max_iters; ++iter )
    {
        action = plan_reconnect_step(
            rec_state, cfg_.reconnect, static_cast<uint64_t>( steady_now_ns() ), stop_requested(), sleep_ms );
        if ( action != ReconnectAction::Retry )
            break;
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            ++stats_.reconnect_attempts;
        }
        if ( !sleep_backoff_interruptible( sleep_ms ) )
        {
            action = ReconnectAction::StopRequested;
            break;
        }
        std::string candidate;
        if ( !resolve_reconnect_device( active_device, candidate ) )
            continue;
        void* new_pcm = nullptr;
        uint32_t new_ch = cfg_.channels;
        if ( !open_and_configure_pcm( cfg_, candidate, ops_, new_pcm, new_ch ).ok() )
            continue;
        const std::size_t required_samples =
            static_cast<std::size_t>( cfg_.period_frames ) * static_cast<std::size_t>( new_ch );
        if ( new_ch == 0u || new_ch > kAlsaMaxChannels || required_samples > raw_pcm_.size() )
        {
            ops_.close( ops_.ctx, new_pcm );
            continue;
        }
        pcm_ = new_pcm;
        active_channels_ = new_ch;
        active_device = std::move( candidate );
        pending_xrun_flag = true;
        reset_reconnect_state( rec_state, cfg_.reconnect );
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        stats_.active_channels = new_ch;
        stats_.reconnecting = false;
        ++stats_.reconnect_successes;
        stats_.last_error = Errc::Ok;
        return true;
    }
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    stats_.reconnecting = false;
    if ( action == ReconnectAction::Exhausted )
    {
        stats_.last_error = Errc::Lost;
        stats_.running = false;
    }
    return false;
}

bool AlsaCapture::recover_suspend() noexcept
{
    constexpr int max_resume_polls = 50;
    constexpr int poll_sleep_ms = 10;
    int rc = -EAGAIN;
    for ( int attempt = 0; attempt < max_resume_polls && !stop_requested(); ++attempt )
    {
        rc = ops_.resume( ops_.ctx, pcm_ );
        if ( rc != -EAGAIN )
            break;
        // Sleep: bounded driver retry, snd_pcm_resume() returns -EAGAIN and offers nothing to wait on.
        std::this_thread::sleep_for( std::chrono::milliseconds( poll_sleep_ms ) );
    }
    if ( stop_requested() )
        return false;
    if ( rc == 0 )
        return true;
    return ops_.prepare( ops_.ctx, pcm_ ) == 0 && ops_.start( ops_.ctx, pcm_ ) == 0;
}

bool AlsaCapture::handle_read_error( long rc, bool& pending_xrun_flag,
                                     AlsaReconnectState& rec_state, std::string& active_device ) noexcept
{
    const int err = static_cast<int>( rc );
    if ( err == -EAGAIN || err == -EINTR )
        return true;
    if ( err == -ENODEV || err == -EIO )
        return attempt_usb_reconnect( rec_state, active_device, pending_xrun_flag );

    bool recovered = false;
    if ( err == -EPIPE )
        recovered = ( ops_.prepare( ops_.ctx, pcm_ ) == 0 ) && ( ops_.start( ops_.ctx, pcm_ ) == 0 );
    if ( err == -ESTRPIPE )
        recovered = recover_suspend();

    if ( recovered )
    {
        pending_xrun_flag = true;
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        ++stats_.xrun_recoveries;
        return true;
    }

    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    stats_.last_error = Errc::Failed;
    stats_.running = false;
    return false;
}

void AlsaCapture::publish_frame( uint32_t sample_count, bool xrun_recovered ) noexcept
{
    scratch_frame_.timestamp_ns = steady_now_ns();
    scratch_frame_.sample_count = static_cast<uint16_t>( sample_count );
    scratch_frame_.flags = 0u;
    if ( xrun_recovered )
        scratch_frame_.flags |= kAudioFlagRecoveredXrun;

    if ( active_channels_ == 2u )
    {
        downmix_stereo_to_mono( raw_pcm_.data(), scratch_frame_.pcm.data(), sample_count );
        scratch_frame_.flags |= kAudioFlagDownmixed;
    }
    if ( active_channels_ == 1u )
        std::copy_n( raw_pcm_.data(), sample_count, scratch_frame_.pcm.data() );

    VadDecision dec {};
    const Status vad_st = vad_.process_frame( scratch_frame_.pcm.data(), sample_count, dec );
    if ( vad_st.ok() )
    {
        scratch_frame_.vad_active = dec.speech_active ? 1u : 0u;
        scratch_frame_.energy_mean_sq = dec.energy_mean_sq;
        if ( dec.clipped )
            scratch_frame_.flags |= kAudioFlagClipped;
    }

    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
        ++stats_.frames_captured;
        scratch_frame_.seq = stats_.frames_captured;
        if ( !ring_.push_overwrite( scratch_frame_ ) )
            stats_.frames_dropped = ring_.dropped_count();
        stats_.speech_active = dec.speech_active;
        stats_.silence_ns = dec.silence_ns;
        if ( dec.wake_edge )
            ++stats_.wake_triggers;
    }

    if ( dec.wake_edge )
    {
        wake_efd_.signal();
        if ( external_wake_efd_ != nullptr && external_wake_efd_->valid() )
            external_wake_efd_->signal();
    }
}

bool AlsaCapture::poll_and_read_step( uint32_t& staged_frames, bool& pending_xrun,
                                      AlsaReconnectState& rec_state, std::string& active_device ) noexcept
{
    const int wait_rc = ops_.wait( ops_.ctx, pcm_, cfg_.wait_timeout_ms );
    if ( stop_requested() )
        return false;
    if ( wait_rc == 0 )
        return true;
    if ( wait_rc < 0 )
    {
        if ( staged_frames > 0u )
        {
            const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
            ++stats_.staged_frames_resets;
        }
        staged_frames = 0u;
        return handle_read_error( wait_rc, pending_xrun, rec_state, active_device );
    }

    const uint32_t remain = cfg_.period_frames - staged_frames;
    int16_t* const write_ptr = raw_pcm_.data() + ( static_cast<std::size_t>( staged_frames ) * active_channels_ );
    const long got = ops_.readi( ops_.ctx, pcm_, write_ptr, remain );
    if ( stop_requested() )
        return false;
    if ( got < 0 )
    {
        if ( got != -EAGAIN && got != -EINTR )
        {
            if ( staged_frames > 0u )
            {
                const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
                ++stats_.staged_frames_resets;
            }
            staged_frames = 0u;
        }
        return handle_read_error( got, pending_xrun, rec_state, active_device );
    }
    if ( got == 0 )
        return true;

    staged_frames += std::min<uint32_t>( static_cast<uint32_t>( got ), remain );
    if ( staged_frames >= cfg_.period_frames )
    {
        publish_frame( cfg_.period_frames, pending_xrun );
        staged_frames = 0u;
        pending_xrun = false;
    }
    return true;
}

void AlsaCapture::capture_loop() noexcept
{
    if ( log_ != nullptr )
        pin_current_thread_to_little_cores( "audio_vad", *log_ );

    bool pending_xrun = false;
    uint32_t staged_frames = 0u;
    AlsaReconnectState rec_state {};
    reset_reconnect_state( rec_state, cfg_.reconnect );
    std::string active_device;
    try
    {
        active_device = resolved_device_;
    }
    catch ( const std::exception& )
    {
    }
    while ( !stop_requested() )
    {
        if ( !poll_and_read_step( staged_frames, pending_xrun, rec_state, active_device ) )
            break;
    }

    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    stats_.running = false;
}

bool AlsaCapture::pop_frame( AudioFrame& out ) noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    return ring_.pop( out );
}

AlsaCaptureStats AlsaCapture::stats() const noexcept
{
    const std::lock_guard<light_ai::platform::PiMutex> lk( mx_ );
    return stats_;
}

}  // namespace light_ai::audio
