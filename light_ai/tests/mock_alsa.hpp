// SPDX-License-Identifier: MIT
// tests/mock_alsa.hpp
// Thread-safe mock ALSA PCM backend with PREPARED/RUNNING state machine for unit & TSan tests.

#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

#include "audio/alsa_capture.hpp"

struct MockAlsaState
{
    mutable std::string opened_device;
    mutable int pcm_token = 0;
    mutable std::atomic<int> open_calls { 0 };
    mutable std::atomic<int> close_calls { 0 };
    mutable std::atomic<int> prepare_calls { 0 };
    mutable std::atomic<int> start_calls { 0 };
    mutable std::atomic<int> resume_calls { 0 };
    mutable std::atomic<int> read_calls { 0 };
    mutable std::atomic<int> last_open_mode { 0 };
    mutable std::atomic<bool> running { false };
    mutable std::atomic<uint32_t> configured_channels { 0 };
    mutable std::atomic<int> reject_mono { 0 };
    mutable std::atomic<int> inject_xrun_at { -1 };
    mutable std::atomic<int> inject_suspend_at { -1 };
    mutable std::atomic<int> inject_disconnect_at { -1 };
    mutable std::atomic<int> inject_disconnect_once { 0 };
    mutable std::atomic<int> inject_eio_at { -1 };
    mutable std::atomic<int> fail_open_remaining { 0 };
    mutable std::atomic<int> speech_start_frame { 0 };
    mutable std::atomic<int> max_read_chunk { 160 };
    mutable std::atomic<int> frame_delay_ms { 1 };
    mutable std::atomic<int16_t> speech_amp { 6000 };
    mutable std::atomic<int16_t> stereo_right_amp { -2000 };
};

inline int mock_alsa_open( const void* ctx, void** pcm_out, const char* name, int stream, int mode )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    if ( stream != light_ai::audio::kSndPcmStreamCapture )
        return -EINVAL;
    if ( st->open_calls.load( std::memory_order_acquire ) > 0 )
    {
        int rem = st->fail_open_remaining.load( std::memory_order_acquire );
        while ( rem > 0 )
        {
            if ( st->fail_open_remaining.compare_exchange_weak( rem, rem - 1, std::memory_order_acq_rel ) )
                return -ENODEV;
        }
    }
    st->opened_device = ( name != nullptr ) ? name : "";
    st->last_open_mode.store( mode, std::memory_order_release );
    st->running.store( false, std::memory_order_release );
    st->open_calls.fetch_add( 1, std::memory_order_relaxed );
    *pcm_out = &st->pcm_token;
    return 0;
}

inline int mock_alsa_close( const void* ctx, void* /*pcm*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    st->running.store( false, std::memory_order_release );
    st->close_calls.fetch_add( 1, std::memory_order_relaxed );
    return 0;
}

inline int mock_alsa_set_params( const void* ctx, void* /*pcm*/, int format, int access, unsigned int channels,
                                 unsigned int rate, int /*soft_resample*/, unsigned int /*latency_us*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    if ( format != light_ai::audio::kSndPcmFormatS16Le || access != light_ai::audio::kSndPcmAccessRwInterleaved )
        return -EINVAL;
    if ( rate != light_ai::audio::kAudioSampleRateHz )
        return -EINVAL;
    if ( channels == 1u && st->reject_mono.load( std::memory_order_acquire ) != 0 )
        return -EINVAL;
    st->configured_channels.store( channels, std::memory_order_release );
    return 0;
}

inline int mock_alsa_prepare( const void* ctx, void* /*pcm*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    st->running.store( false, std::memory_order_release );
    st->prepare_calls.fetch_add( 1, std::memory_order_relaxed );
    return 0;
}

inline int mock_alsa_start( const void* ctx, void* /*pcm*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    st->running.store( true, std::memory_order_release );
    st->start_calls.fetch_add( 1, std::memory_order_relaxed );
    return 0;
}

inline int mock_alsa_resume( const void* ctx, void* /*pcm*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    st->running.store( true, std::memory_order_release );
    st->resume_calls.fetch_add( 1, std::memory_order_relaxed );
    return 0;
}

inline int mock_alsa_wait( const void* ctx, void* /*pcm*/, int /*timeout_ms*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    if ( !st->running.load( std::memory_order_acquire ) )
        return 0;
    const int delay = st->frame_delay_ms.load( std::memory_order_relaxed );
    if ( delay > 0 )
        std::this_thread::sleep_for( std::chrono::milliseconds( delay ) );
    return 1;
}

inline long mock_alsa_readi( const void* ctx, void* /*pcm*/, void* buffer, unsigned long size )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    if ( !st->running.load( std::memory_order_acquire ) )
        return -EBADFD;
    const int idx = st->read_calls.fetch_add( 1, std::memory_order_acq_rel );
    if ( idx == st->inject_xrun_at.load( std::memory_order_acquire ) )
    {
        st->running.store( false, std::memory_order_release );
        return -EPIPE;
    }
    if ( idx == st->inject_suspend_at.load( std::memory_order_acquire ) )
    {
        st->running.store( false, std::memory_order_release );
        return -ESTRPIPE;
    }
    const int eio_at = st->inject_eio_at.load( std::memory_order_acquire );
    if ( eio_at >= 0 && idx == eio_at )
        return -EIO;
    const int disc = st->inject_disconnect_at.load( std::memory_order_acquire );
    if ( disc >= 0 )
    {
        const bool once = st->inject_disconnect_once.load( std::memory_order_acquire ) != 0;
        if ( ( once && idx == disc ) || ( !once && idx >= disc ) )
            return -ENODEV;
    }

    const unsigned long cap = static_cast<unsigned long>( std::max( 1, st->max_read_chunk.load( std::memory_order_acquire ) ) );
    const unsigned long emit = std::min( size, cap );
    auto* dst = static_cast<int16_t*>( buffer );
    const uint32_t ch = st->configured_channels.load( std::memory_order_acquire );
    const bool voiced = idx >= st->speech_start_frame.load( std::memory_order_acquire );
    const int16_t amp = voiced ? st->speech_amp.load( std::memory_order_acquire ) : static_cast<int16_t>( 0 );
    const int16_t right_amp =
            voiced ? st->stereo_right_amp.load( std::memory_order_acquire ) : static_cast<int16_t>( 0 );

    for ( unsigned long i = 0; i < emit; ++i )
    {
        const int16_t sign = ( ( i / 16u ) % 2u == 0u ) ? static_cast<int16_t>( 1 ) : static_cast<int16_t>( -1 );
        const int16_t val = static_cast<int16_t>( sign * amp );
        if ( ch == 2u )
        {
            dst[i * 2u] = val;
            dst[i * 2u + 1u] = static_cast<int16_t>( sign * right_amp );
        }
        if ( ch == 1u )
            dst[i] = val;
    }
    return static_cast<long>( emit );
}

inline int mock_alsa_drop( const void* ctx, void* /*pcm*/ )
{
    const auto* st = static_cast<const MockAlsaState*>( ctx );
    st->running.store( false, std::memory_order_release );
    return 0;
}

inline light_ai::audio::PcmOps make_mock_pcm_ops( const MockAlsaState& st ) noexcept
{
    light_ai::audio::PcmOps ops {};
    ops.ctx = &st;
    ops.open = &mock_alsa_open;
    ops.close = &mock_alsa_close;
    ops.set_params = &mock_alsa_set_params;
    ops.prepare = &mock_alsa_prepare;
    ops.start = &mock_alsa_start;
    ops.resume = &mock_alsa_resume;
    ops.wait = &mock_alsa_wait;
    ops.readi = &mock_alsa_readi;
    ops.drop = &mock_alsa_drop;
    return ops;
}
