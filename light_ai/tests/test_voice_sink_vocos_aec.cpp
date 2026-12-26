// SPDX-License-Identifier: MIT
// tests/test_voice_sink_vocos_aec.cpp
// Unit tests for PR-W3-05: 24->48/16 kHz resamplers, Vocos iSTFT OLA, SpeexDSP AEC, and AlsaPlaybackSink barge-in.

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "audio/alsa_playback.hpp"
#include "core/log.hpp"
#include "audio/resampler_24k.hpp"
#include "audio/speex_aec.hpp"
#include "audio/vocos_istft.hpp"
#include "check.hpp"
#include "core/audio_ring.hpp"
#include "core/ipc_contracts.hpp"
#include "platform/pi_mutex.hpp"
#include "suites.hpp"

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.283185307179586476925286766559;

uint16_t float_to_fp16( const float v ) noexcept
{
    if ( std::isnan( v ) )
    {
        return 0x7E00u;
    }
    if ( v == 0.0f )
    {
        return 0x0000u;
    }
    uint32_t bits = 0u;
    std::memcpy( &bits, &v, sizeof( bits ) );
    const uint32_t sign = ( bits >> 16u ) & 0x8000u;
    const int32_t exp = static_cast<int32_t>( ( bits >> 23u ) & 0xFFu ) - 127 + 15;
    const uint32_t mant = ( bits >> 13u ) & 0x03FFu;
    if ( exp <= 0 )
    {
        return static_cast<uint16_t>( sign );
    }
    if ( exp >= 31 )
    {
        return static_cast<uint16_t>( sign | 0x7C00u );
    }
    return static_cast<uint16_t>( sign | ( static_cast<uint32_t>( exp ) << 10u ) | mant );
}

struct MockSpeexState
{
    int init_calls = 0;
    int destroy_calls = 0;
    int reset_calls = 0;
    int cancel_calls = 0;
    int ctl_rate = 0;
    int fail_ctl = 0;
    MockSpeexState* self = nullptr;
};

void* mock_speex_init( const void* const ctx, const int frame_size, const int filter_length )
{
    if ( ctx == nullptr || frame_size <= 0 || filter_length <= 0 )
    {
        return nullptr;
    }
    MockSpeexState* const st = static_cast<const MockSpeexState*>( ctx )->self;
    if ( st == nullptr )
    {
        return nullptr;
    }
    ++st->init_calls;
    return st;
}

void mock_speex_destroy( const void* const ctx, void* const state )
{
    auto* const st = static_cast<MockSpeexState*>( state );
    if ( st != nullptr && state == ctx )
    {
        ++st->destroy_calls;
    }
}

void mock_speex_reset( const void* const ctx, void* const state )
{
    auto* const st = static_cast<MockSpeexState*>( state );
    if ( st != nullptr && state == ctx )
    {
        ++st->reset_calls;
    }
}

void mock_speex_cancel( const void* const ctx,
                        void* const state,
                        const int16_t* const rec,
                        const int16_t* const play,
                        int16_t* const out )
{
    auto* const st = static_cast<MockSpeexState*>( state );
    if ( st == nullptr || state != ctx )
    {
        return;
    }
    ++st->cancel_calls;
    for ( std::size_t i = 0u; i < light_ai::audio::kSpeexAecFrameSamples; ++i )
    {
        const int32_t diff = static_cast<int32_t>( rec[i] ) - static_cast<int32_t>( play[i] );
        out[i] = static_cast<int16_t>( std::clamp<int32_t>( diff, -32767, 32767 ) );
    }
}

int mock_speex_ctl( const void* const ctx, void* const state, const int request, void* const ptr )
{
    auto* const st = static_cast<MockSpeexState*>( state );
    if ( st == nullptr || state != ctx || st->fail_ctl != 0 )
    {
        return -1;
    }
    if ( request == light_ai::audio::kSpeexEchoSetSamplingRate && ptr != nullptr )
    {
        auto* const rate_ptr = static_cast<int*>( ptr );
        st->ctl_rate = *rate_ptr;
        *rate_ptr = st->ctl_rate;
        return 0;
    }
    return -1;
}

light_ai::audio::SpeexAecOps make_mock_speex_ops( MockSpeexState& st ) noexcept
{
    st.self = &st;
    return light_ai::audio::SpeexAecOps {
        &st, &mock_speex_init, &mock_speex_destroy, &mock_speex_reset, &mock_speex_cancel, &mock_speex_ctl,
    };
}

struct MockPlaybackState
{
    mutable std::mutex mu {};
    int open_calls = 0;
    int close_calls = 0;
    int prepare_calls = 0;
    int drop_calls = 0;
    int drain_calls = 0;
    int delay_calls = 0;
    int rewind_calls = 0;
    int resume_calls = 0;
    unsigned int last_channels = 1u;
    bool reject_mono = false;
    int inject_epipe_count = 0;
    int inject_estrpipe_count = 0;
    int inject_eintr_count = 0;
    int inject_delay_error = 0;
    int inject_open_fail_count = 0;
    int64_t mock_now_ns = 1000000000LL;
    int inject_resume_error = 0;
    bool simulate_ag052_toggle = false;
    bool output_muted = false;
    bool wrote_since_open = false;
    bool stream_stopped = false;
    int sleep_ms_per_write = 0;
    std::size_t hw_buffer_frames = 2048u;
    std::size_t advance_per_write = 0u;
    std::size_t period_frames = 0u;
    std::size_t rewind_hw_advance = 0u;
    bool rewind_pending_advance = false;
    std::size_t dma_write_frame = 0u;
    std::size_t dma_read_frame = 0u;
    MockPlaybackState* self = nullptr;
    std::deque<int16_t> pending_samples {};
    std::vector<int16_t> dma_ring_samples {};
    std::vector<int16_t> played_samples {};
};

void ensure_dma_ring_locked( MockPlaybackState& st )
{
    const std::size_t ch = std::max<std::size_t>( st.last_channels, 1u );
    const std::size_t want = std::max<std::size_t>( st.hw_buffer_frames, 1u ) * ch;
    if ( st.dma_ring_samples.size() != want )
    {
        st.dma_ring_samples.assign( want, 0 );
    }
}

void write_dma_ring_locked( MockPlaybackState& st, const int16_t* const src, const std::size_t frames )
{
    ensure_dma_ring_locked( st );
    const std::size_t ch = std::max<std::size_t>( st.last_channels, 1u );
    const std::size_t ring_frames = st.dma_ring_samples.size() / ch;
    for ( std::size_t f = 0u; f < frames; ++f )
    {
        const std::size_t dst_f = ( st.dma_write_frame + f ) % ring_frames;
        for ( std::size_t c = 0u; c < ch; ++c )
        {
            st.dma_ring_samples[( dst_f * ch ) + c] = src[( f * ch ) + c];
        }
    }
    st.dma_write_frame += frames;
}

void commit_played_locked( MockPlaybackState& st, const std::size_t frames )
{
    const std::size_t ch = std::max<std::size_t>( st.last_channels, 1u );
    const std::size_t pending_frames = st.pending_samples.size() / ch;
    const std::size_t take_frames = std::min( frames, pending_frames );
    const std::size_t take_samples = take_frames * ch;
    for ( std::size_t i = 0u; i < take_samples; ++i )
    {
        st.played_samples.push_back( st.pending_samples.front() );
        st.pending_samples.pop_front();
    }
    st.dma_read_frame += take_frames;
}

void drain_period_tail_locked( MockPlaybackState& st )
{
    if ( st.period_frames == 0u || st.dma_ring_samples.empty() )
    {
        return;
    }
    const std::size_t rem = ( st.period_frames - ( st.dma_read_frame % st.period_frames ) ) % st.period_frames;
    const std::size_t ch = std::max<std::size_t>( st.last_channels, 1u );
    const std::size_t ring_frames = st.dma_ring_samples.size() / ch;
    for ( std::size_t f = 0u; f < rem; ++f )
    {
        const std::size_t src_f = ( st.dma_read_frame + f ) % ring_frames;
        for ( std::size_t c = 0u; c < ch; ++c )
        {
            st.played_samples.push_back( st.dma_ring_samples[( src_f * ch ) + c] );
        }
    }
    st.dma_read_frame += rem;
}

bool apply_rewind_advance_locked( MockPlaybackState& st )
{
    if ( !st.rewind_pending_advance )
    {
        return true;
    }
    st.rewind_pending_advance = false;
    const std::size_t ch = std::max<std::size_t>( st.last_channels, 1u );
    const std::size_t pending_now = st.pending_samples.size() / ch;
    if ( pending_now < st.rewind_hw_advance )
    {
        return false;
    }
    commit_played_locked( st, st.rewind_hw_advance );
    return true;
}

int mock_pb_open( const void* const ctx, void** const pcm_out, const char* const name, const int stream, const int /*mode*/ )
{
    if ( ctx == nullptr || pcm_out == nullptr || name == nullptr || stream != light_ai::audio::kSndPcmStreamPlayback )
    {
        return -EINVAL;
    }
    MockPlaybackState* const st = static_cast<const MockPlaybackState*>( ctx )->self;
    if ( st == nullptr )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    ++st->open_calls;
    if ( st->inject_open_fail_count > 0 )
    {
        --st->inject_open_fail_count;
        return -EBUSY;
    }
    *pcm_out = st;
    return 0;
}

int mock_pb_close( const void* const ctx, void* const pcm )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st != nullptr && pcm == ctx )
    {
        const std::lock_guard<std::mutex> lk( st->mu );
        ++st->close_calls;
    }
    return 0;
}

int mock_pb_set_params( const void* const ctx,
                        void* const pcm,
                        const int /*format*/,
                        const int /*access*/,
                        const unsigned int channels,
                        const unsigned int rate,
                        const int /*soft_resample*/,
                        const unsigned int /*latency_us*/ )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx || rate != light_ai::audio::kPlaybackRateHz )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    if ( st->reject_mono && channels == 1u )
    {
        return -EINVAL;
    }
    st->last_channels = channels;
    st->output_muted = false;
    st->wrote_since_open = false;
    st->stream_stopped = false;
    st->rewind_pending_advance = false;
    st->dma_write_frame = 0u;
    st->dma_read_frame = 0u;
    ensure_dma_ring_locked( *st );
    return 0;
}

int mock_pb_prepare( const void* const ctx, void* const pcm )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    ++st->prepare_calls;
    if ( st->simulate_ag052_toggle && st->wrote_since_open && st->stream_stopped )
    {
        st->output_muted = !st->output_muted;
        st->stream_stopped = false;
    }
    st->rewind_pending_advance = false;
    st->dma_write_frame = 0u;
    st->dma_read_frame = 0u;
    ensure_dma_ring_locked( *st );
    return 0;
}

long mock_pb_writei( const void* const ctx, void* const pcm, const void* const buffer, const unsigned long size )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx || buffer == nullptr )
    {
        return -EINVAL;
    }
    int sleep_ms = 0;
    {
        const std::lock_guard<std::mutex> lk( st->mu );
        sleep_ms = st->sleep_ms_per_write;
    }
    if ( sleep_ms > 0 )
    {
        std::this_thread::sleep_for( std::chrono::milliseconds( sleep_ms ) );
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    if ( st->inject_eintr_count > 0 )
    {
        --st->inject_eintr_count;
        return -EINTR;
    }
    if ( st->inject_epipe_count > 0 )
    {
        --st->inject_epipe_count;
        if ( st->wrote_since_open )
        {
            st->stream_stopped = true;
        }
        return -EPIPE;
    }
    if ( st->inject_estrpipe_count > 0 )
    {
        --st->inject_estrpipe_count;
        if ( st->wrote_since_open )
        {
            st->stream_stopped = true;
        }
        return -ESTRPIPE;
    }
    if ( !apply_rewind_advance_locked( *st ) )
    {
        return -EPIPE;
    }
    const auto* const src = static_cast<const int16_t*>( buffer );
    const std::size_t ch = std::max<std::size_t>( st->last_channels, 1u );
    const std::size_t total = static_cast<std::size_t>( size ) * ch;
    st->wrote_since_open = true;
    st->stream_stopped = false;
    if ( st->simulate_ag052_toggle && st->output_muted )
    {
        const std::vector<int16_t> zeros( total, 0 );
        st->pending_samples.insert( st->pending_samples.end(), zeros.begin(), zeros.end() );
        write_dma_ring_locked( *st, zeros.data(), static_cast<std::size_t>( size ) );
    }
    else
    {
        st->pending_samples.insert( st->pending_samples.end(), src, src + total );
        write_dma_ring_locked( *st, src, static_cast<std::size_t>( size ) );
    }
    const std::size_t pending_frames = st->pending_samples.size() / ch;
    if ( pending_frames > st->hw_buffer_frames )
    {
        commit_played_locked( *st, pending_frames - st->hw_buffer_frames );
    }
    if ( st->advance_per_write > 0u )
    {
        commit_played_locked( *st, st->advance_per_write );
    }
    return static_cast<long>( size );
}

int mock_pb_drop( const void* const ctx, void* const pcm )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st != nullptr && pcm == ctx )
    {
        const std::lock_guard<std::mutex> lk( st->mu );
        ++st->drop_calls;
        if ( st->wrote_since_open )
        {
            st->stream_stopped = true;
        }
        st->pending_samples.clear();
        st->rewind_pending_advance = false;
    }
    return 0;
}

int mock_pb_drain( const void* const ctx, void* const pcm )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st != nullptr && pcm == ctx )
    {
        const std::lock_guard<std::mutex> lk( st->mu );
        ++st->drain_calls;
        if ( st->wrote_since_open )
        {
            st->stream_stopped = true;
        }
        const std::size_t ch = std::max<std::size_t>( st->last_channels, 1u );
        commit_played_locked( *st, st->pending_samples.size() / ch );
        drain_period_tail_locked( *st );
    }
    return 0;
}

int mock_pb_delay( const void* const ctx, void* const pcm, long* const delayp )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx || delayp == nullptr )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    ++st->delay_calls;
    if ( st->inject_delay_error != 0 )
    {
        const int err = st->inject_delay_error;
        st->inject_delay_error = 0;
        return err;
    }
    const std::size_t ch = std::max<std::size_t>( st->last_channels, 1u );
    *delayp = static_cast<long>( st->pending_samples.size() / ch );
    return 0;
}

long mock_pb_rewind( const void* const ctx, void* const pcm, const unsigned long frames )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    ++st->rewind_calls;
    const std::size_t ch = std::max<std::size_t>( st->last_channels, 1u );
    const std::size_t pending_frames = st->pending_samples.size() / ch;
    const std::size_t take = std::min<std::size_t>( static_cast<std::size_t>( frames ), pending_frames );
    for ( std::size_t i = 0u; i < take * ch; ++i )
    {
        st->pending_samples.pop_back();
    }
    st->dma_write_frame = ( st->dma_write_frame >= take ) ? ( st->dma_write_frame - take ) : 0u;
    st->rewind_pending_advance = ( st->rewind_hw_advance > 0u );
    return static_cast<long>( take );
}

int mock_pb_resume( const void* const ctx, void* const pcm )
{
    auto* const st = static_cast<MockPlaybackState*>( pcm );
    if ( st == nullptr || pcm != ctx )
    {
        return -EINVAL;
    }
    const std::lock_guard<std::mutex> lk( st->mu );
    ++st->resume_calls;
    if ( st->inject_resume_error != 0 )
    {
        return st->inject_resume_error;
    }
    return 0;
}

light_ai::audio::PlaybackPcmOps make_mock_pb_ops( MockPlaybackState& st, const bool with_rewind = true ) noexcept
{
    st.self = &st;
    light_ai::audio::PlaybackPcmOps ops {};
    ops.ctx = &st;
    ops.open = &mock_pb_open;
    ops.close = &mock_pb_close;
    ops.set_params = &mock_pb_set_params;
    ops.prepare = &mock_pb_prepare;
    ops.writei = &mock_pb_writei;
    ops.drop = &mock_pb_drop;
    ops.drain = &mock_pb_drain;
    ops.delay = with_rewind ? &mock_pb_delay : nullptr;
    ops.rewind = with_rewind ? &mock_pb_rewind : nullptr;
    ops.resume = &mock_pb_resume;
    ops.now_ns = []( const void* const ctx ) noexcept -> int64_t {
        if ( ctx == nullptr )
        {
            return 0LL;
        }
        const MockPlaybackState* const state = static_cast<const MockPlaybackState*>( ctx );
        const std::lock_guard<std::mutex> lk( state->mu );
        return state->mock_now_ns;
    };
    return ops;
}

void check_resamplers( TestRun& t )
{
    light_ai::audio::Upsampler24To48 up {};
    const std::array<float, 4u> dc_in { 0.5f, 0.5f, 0.5f, 0.5f };
    std::array<int16_t, 8u> out_48k {};
    std::size_t written = 0u;
    CHECK( t, up.process_float_to_s16( dc_in.data(), dc_in.size(), out_48k.data(), out_48k.size(), written ).ok() );
    CHECK_EQ( t, written, 8u );
    for ( const int16_t s : out_48k )
    {
        CHECK( t, std::abs( static_cast<int>( s ) - 16384 ) <= 1 );
    }

    // Fail-closed zero mutation on NaN input.
    const std::array<float, 2u> bad_in { 0.25f, std::numeric_limits<float>::quiet_NaN() };
    std::array<int16_t, 4u> guard { 11, 22, 33, 44 };
    std::size_t bad_written = 99u;
    CHECK_EQ( t, up.process_float_to_s16( bad_in.data(), bad_in.size(), guard.data(), guard.size(), bad_written ).code(),
              Errc::Invalid );
    CHECK_EQ( t, bad_written, 99u );
    CHECK_EQ( t, guard[0], 11 );

    // Exact 3:2 downsampling: 240 @ 24 kHz -> 160 @ 16 kHz across two split chunks (100 + 140).
    light_ai::audio::Downsampler24To16 down {};
    std::array<float, 240u> in_24k {};
    in_24k.fill( 0.5f );
    std::array<int16_t, 160u> out_16k {};
    std::size_t w1 = 0u;
    std::size_t w2 = 0u;
    CHECK( t, down.process_float_to_s16( in_24k.data(), 100u, out_16k.data(), out_16k.size(), w1 ).ok() );
    CHECK_EQ( t, w1, 66u );
    CHECK_EQ( t, down.buffered_samples(), 1u );
    CHECK( t, down.process_float_to_s16( in_24k.data() + 100u, 140u, out_16k.data() + w1, out_16k.size() - w1, w2 ).ok() );
    CHECK_EQ( t, w1 + w2, 160u );
    CHECK_EQ( t, down.buffered_samples(), 0u );
    for ( std::size_t i = 2u; i < 160u; ++i )
    {
        CHECK( t, std::abs( static_cast<int>( out_16k[i] ) - 16384 ) <= 1 );
    }
}

void check_resampler_clipping( TestRun& t )
{
    light_ai::audio::Upsampler24To48 up {};
    const std::array<float, 4u> over_pos { 1.5f, 2.0f, 1.8f, 3.0f };
    std::array<int16_t, 8u> out_up {};
    std::size_t written = 0u;
    CHECK( t, up.process_float_to_s16( over_pos.data(), over_pos.size(), out_up.data(), out_up.size(), written ).ok() );
    CHECK_EQ( t, written, 8u );
    CHECK( t, out_up[2] >= 32766 );

    const std::array<float, 4u> over_neg { -1.5f, -2.0f, -1.8f, -3.0f };
    up.reset();
    CHECK( t, up.process_float_to_s16( over_neg.data(), over_neg.size(), out_up.data(), out_up.size(), written ).ok() );
    CHECK( t, out_up[2] <= -32766 );

    light_ai::audio::Downsampler24To16 down {};
    const std::array<float, 6u> over_ds { 2.0f, 2.0f, 2.0f, -2.0f, -2.0f, -2.0f };
    std::array<int16_t, 4u> out_ds {};
    std::size_t prod = 0u;
    CHECK( t, down.process_float_to_s16( over_ds.data(), over_ds.size(), out_ds.data(), out_ds.size(), prod ).ok() );
    CHECK_EQ( t, prod, 4u );
    CHECK( t, out_ds[1] >= 32766 );
    CHECK( t, out_ds[3] <= -32766 );
}

void check_vocos_istft_sine_sign( TestRun& t )
{
    light_ai::audio::VocosIstft istft {};
    std::array<float, light_ai::audio::kVocosFreqBins> re {};
    std::array<float, light_ai::audio::kVocosFreqBins> im {};
    // Analysis-windowed sine w[n] * sin(2*pi*16*n/N) has purely imaginary DFT bins:
    // X[16] = -j * N/4, X[15] = +j * N/8, X[17] = +j * N/8.
    im[16] = -0.25f * static_cast<float>( light_ai::audio::kVocosFftSize );
    im[15] = 0.125f * static_cast<float>( light_ai::audio::kVocosFftSize );
    im[17] = 0.125f * static_cast<float>( light_ai::audio::kVocosFftSize );

    std::array<float, light_ai::audio::kVocosHopSize> hop {};
    for ( int frame = 0; frame < 5; ++frame )
    {
        CHECK( t, istft.synthesize_real_imag_fp32( re.data(), im.data(), re.size(), hop.data(), hop.size() ).ok() );
    }
    for ( std::size_t i = 0u; i < hop.size(); ++i )
    {
        const float expected = static_cast<float>( std::sin( ( kTwoPi * 16.0 * static_cast<double>( i ) ) / 1024.0 ) );
        CHECK( t, std::fabs( hop[i] - expected ) < 1.0e-3f );
    }
}

void check_vocos_istft_fp16_values( TestRun& t )
{
    light_ai::audio::VocosIstft istft {};
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> phase_fp16 {};
    // Synthesize 0.25 * cos(2*pi*16*n/1024): X[16]=64 (phase 0), X[15]=X[17]=-32 (phase pi).
    mag_fp16.fill( float_to_fp16( -11.0f ) );
    phase_fp16.fill( float_to_fp16( 0.0f ) );
    mag_fp16[16] = float_to_fp16( static_cast<float>( std::log( 64.0 ) ) );
    mag_fp16[15] = float_to_fp16( static_cast<float>( std::log( 32.0 ) ) );
    mag_fp16[17] = float_to_fp16( static_cast<float>( std::log( 32.0 ) ) );
    phase_fp16[15] = float_to_fp16( static_cast<float>( kPi ) );
    phase_fp16[17] = float_to_fp16( static_cast<float>( kPi ) );

    std::array<float, light_ai::audio::kVocosHopSize> hop {};
    for ( int frame = 0; frame < 5; ++frame )
    {
        CHECK( t, istft.synthesize_mag_phase_fp16( mag_fp16.data(), phase_fp16.data(), mag_fp16.size(), hop.data(), hop.size() ).ok() );
    }
    for ( std::size_t i = 0u; i < hop.size(); ++i )
    {
        const float expected = 0.25f * static_cast<float>( std::cos( ( kTwoPi * 16.0 * static_cast<double>( i ) ) / 1024.0 ) );
        CHECK( t, std::fabs( hop[i] - expected ) < 5.0e-3f );
    }

    // Magnitude clamp at kVocosMaxMagnitude (100.0f) prevents blow-up for large log-mag (e.g. 10.0).
    istft.reset();
    mag_fp16.fill( float_to_fp16( -11.0f ) );
    phase_fp16.fill( float_to_fp16( 0.0f ) );
    mag_fp16[0] = float_to_fp16( 10.0f );
    CHECK( t, istft.synthesize_mag_phase_fp16( mag_fp16.data(), phase_fp16.data(), mag_fp16.size(), hop.data(), hop.size() ).ok() );
    CHECK( t, std::isfinite( hop[128] ) && std::fabs( hop[128] ) < 1.0f );
}

void check_vocos_istft( TestRun& t )
{
    light_ai::audio::VocosIstft istft {};
    std::array<float, light_ai::audio::kVocosFreqBins> re {};
    std::array<float, light_ai::audio::kVocosFreqBins> im {};
    // PyTorch torch.stft / torch.istft exact COLA round-trip:
    re[0] = 0.5f * static_cast<float>( light_ai::audio::kVocosFftSize );
    re[1] = -0.25f * static_cast<float>( light_ai::audio::kVocosFftSize );

    std::array<float, light_ai::audio::kVocosHopSize> hop {};
    for ( int frame = 0; frame < 5; ++frame )
    {
        CHECK( t, istft.synthesize_real_imag_fp32( re.data(), im.data(), re.size(), hop.data(), hop.size() ).ok() );
    }
    for ( const float s : hop )
    {
        CHECK( t, std::fabs( s - 1.0f ) < 1.0e-4f );
    }

    // Cosine at bin k=16.
    istft.reset();
    re.fill( 0.0f );
    im.fill( 0.0f );
    re[16] = 0.25f * static_cast<float>( light_ai::audio::kVocosFftSize );
    re[15] = -0.125f * static_cast<float>( light_ai::audio::kVocosFftSize );
    re[17] = -0.125f * static_cast<float>( light_ai::audio::kVocosFftSize );
    for ( int frame = 0; frame < 5; ++frame )
    {
        CHECK( t, istft.synthesize_real_imag_fp32( re.data(), im.data(), re.size(), hop.data(), hop.size() ).ok() );
    }
    for ( std::size_t i = 0u; i < hop.size(); ++i )
    {
        const float expected = static_cast<float>( std::cos( ( kTwoPi * 16.0 * static_cast<double>( i ) ) / 1024.0 ) );
        CHECK( t, std::fabs( hop[i] - expected ) < 1.0e-3f );
    }

    // Fail-closed NaN rejection with zero mutation.
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> mag_fp16 {};
    std::array<uint16_t, light_ai::audio::kVocosFreqBins> phase_fp16 {};
    mag_fp16.fill( float_to_fp16( 0.0f ) );
    phase_fp16.fill( float_to_fp16( 0.0f ) );
    mag_fp16[7] = float_to_fp16( std::numeric_limits<float>::quiet_NaN() );
    std::array<float, light_ai::audio::kVocosHopSize> guard {};
    guard.fill( 42.0f );
    CHECK_EQ( t, istft.synthesize_mag_phase_fp16( mag_fp16.data(), phase_fp16.data(), mag_fp16.size(), guard.data(), guard.size() ).code(),
              Errc::Invalid );
    CHECK_EQ( t, guard[0], 42.0f );
}

void check_speex_aec( TestRun& t )
{
    CHECK_EQ( t, static_cast<uint32_t>( ipc::AudioAecMode::SpeexDspAec ), 3u );

    MockSpeexState mock {};
    light_ai::audio::SpeexAec aec {};
    const auto ops = make_mock_speex_ops( mock );
    CHECK( t, aec.init( 160u, 1600u, 16000u, ops ).ok() );
    CHECK( t, aec.initialized() );
    CHECK_EQ( t, mock.ctl_rate, 16000 );

    std::array<int16_t, 160u> mic {};
    std::array<int16_t, 160u> ref {};
    std::array<int16_t, 160u> clean {};
    mic.fill( 1000 );
    ref.fill( 400 );
    CHECK( t, aec.cancel( mic.data(), ref.data(), clean.data(), 160u ).ok() );
    CHECK_EQ( t, clean[0], 600 );
    CHECK_EQ( t, mock.cancel_calls, 1 );

    clean[0] = 777;
    CHECK_EQ( t, aec.cancel( mic.data(), ref.data(), clean.data(), 80u ).code(), Errc::Invalid );
    CHECK_EQ( t, clean[0], 777 );

    aec.reset();
    CHECK_EQ( t, mock.reset_calls, 1 );
    aec.shutdown();
    CHECK_EQ( t, mock.destroy_calls, 1 );
    CHECK( t, !aec.initialized() );

    mock.fail_ctl = 1;
    CHECK_EQ( t, aec.init( 160u, 1600u, 16000u, ops ).code(), Errc::Failed );
    CHECK_EQ( t, mock.destroy_calls, 2 );
}

void check_fade_in_played( TestRun& t,
                           const std::vector<int16_t>& played,
                           const std::size_t ch,
                           const std::size_t start_f,
                           const std::size_t fade_frames,
                           const int16_t expected_start )
{
    const std::size_t played_frames = played.size() / ch;
    CHECK( t, played_frames >= start_f + fade_frames );
    if ( played_frames < start_f + fade_frames )
    {
        return;
    }
    const int first = static_cast<int>( played[start_f * ch] );
    const int last = static_cast<int>( played[( start_f + fade_frames - 1u ) * ch] );
    CHECK( t, std::abs( first - static_cast<int>( expected_start ) ) <= 4 );
    CHECK_EQ( t, last, 0 );

    int prev = first;
    for ( std::size_t i = 1u; i < fade_frames; ++i )
    {
        const int curr = static_cast<int>( played[( start_f + i ) * ch] );
        CHECK( t, curr <= prev + 1 );
        CHECK( t, std::abs( curr - prev ) <= 128 );
        prev = curr;
    }
}

void check_alsa_playback_and_barge_in( TestRun& t )
{
    MockPlaybackState mock {};
    mock.reject_mono = true;
    mock.hw_buffer_frames = 2048u;
    light_ai::audio::AudioRing aec_ring {};

    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 360u;
    cfg.fade_curve = light_ai::audio::FadeCurve::RaisedCosine;
    cfg.allow_stereo_fallback = true;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ), &aec_ring ).ok() );
    CHECK_EQ( t, sink.active_channels(), 2u );

    // Queue 480 frames of 0.5f (~16384), then 480 stale frames of 0.9f (~29490) still pending in ALSA.
    std::array<float, 240u> tone_a {};
    tone_a.fill( 0.5f );
    std::array<float, 240u> tone_b {};
    tone_b.fill( 0.9f );
    CHECK( t, sink.write_24k_float( tone_a.data(), tone_a.size() ).ok() );
    CHECK( t, sink.write_24k_float( tone_b.data(), tone_b.size() ).ok() );
    CHECK_EQ( t, sink.frames_written_48k(), 960uLL );
    CHECK_EQ( t, aec_ring.pushed_count(), 2uLL );

    light_ai::audio::AudioFrame ref_frame {};
    CHECK( t, aec_ring.pop( ref_frame ) );
    CHECK( t, std::abs( static_cast<int>( ref_frame.pcm[10] ) - 16384 ) <= 1 );

    // Barge-in rewinds all 960 queued frames, writes 360-frame fade starting from tone_a (~16384) to 0,
    // drains so the fade plays audibly, and discards tone_b so stale >20000 samples are never played.
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK( t, sink.barge_in_latched() );
    CHECK_EQ( t, mock.delay_calls, 1 );
    CHECK_EQ( t, mock.rewind_calls, 1 );
    CHECK_EQ( t, mock.drain_calls, 1 );
    CHECK_EQ( t, mock.drop_calls, 0 );
    CHECK_EQ( t, mock.open_calls, 2 );
    CHECK_EQ( t, mock.close_calls, 1 );
    CHECK_EQ( t, sink.barge_in_count(), 1uLL );
    const std::size_t margin_f = static_cast<std::size_t>( light_ai::audio::kPlaybackRewindMarginFrames );
    const std::size_t expected_f = margin_f + 360u + light_ai::audio::kPlaybackDrainSilenceTotalFrames;
    CHECK_EQ( t, mock.played_samples.size(), expected_f * 2u );
    check_fade_in_played( t, mock.played_samples, 2u, margin_f, 360u, 16384 );
    CHECK_EQ( t, mock.played_samples.back(), 0 );
    for ( const int16_t s : mock.played_samples )
    {
        CHECK( t, s < 20000 );
    }

    CHECK_EQ( t, sink.write_24k_float( tone_a.data(), tone_a.size() ).code(), Errc::Busy );
    sink.clear_barge_in();
    CHECK( t, !sink.barge_in_latched() );
    CHECK( t, sink.write_24k_float( tone_a.data(), tone_a.size() ).ok() );
    sink.close();
    CHECK_EQ( t, mock.close_calls, 2 );
}

void check_alsa_xrun_and_suspend_recovery( TestRun& t )
{
    MockPlaybackState mock {};
    mock.inject_eintr_count = 1;
    mock.inject_epipe_count = 2;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;
    cfg.fade_curve = light_ai::audio::FadeCurve::Linear;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, false ) ).ok() );

    std::array<float, 128u> chunk {};
    chunk.fill( 0.5f );
    CHECK( t, sink.write_24k_float( chunk.data(), chunk.size() ).ok() );
    CHECK_EQ( t, sink.xrun_count(), 2uLL );
    CHECK_EQ( t, mock.prepare_calls, 1 );  // 1 initial open; -EPIPE recoveries reopen without prepare
    CHECK_EQ( t, mock.open_calls, 3 );
    CHECK_EQ( t, mock.close_calls, 2 );

    // -ESTRPIPE uses snd_pcm_resume() and counts as xrun recovery.
    mock.inject_estrpipe_count = 1;
    CHECK( t, sink.write_24k_float( chunk.data(), chunk.size() ).ok() );
    CHECK_EQ( t, mock.resume_calls, 1 );
    CHECK_EQ( t, sink.xrun_count(), 3uLL );

    // Fallback barge-in when delay/rewind are unavailable drops stale audio directly and reopens without double cycle.
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK_EQ( t, mock.drop_calls, 1 );
    CHECK_EQ( t, mock.drain_calls, 0 );
    CHECK_EQ( t, mock.open_calls, 4 );
    CHECK_EQ( t, mock.close_calls, 3 );
    sink.close();
}

void check_barge_in_latency_and_cancel( TestRun& t )
{
    MockPlaybackState mock {};
    mock.sleep_ms_per_write = 2;
    mock.hw_buffer_frames = 4096u;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 360u;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ) ).ok() );

    const std::vector<float> one_sec( 24000u, 0.25f );  // 94 chunks @ 2 ms = ~188 ms without abort
    std::atomic<bool> writer_started { false };
    Status write_status {};
    std::thread writer( [&]() {
        writer_started.store( true, std::memory_order_release );
        write_status = sink.write_24k_float( one_sec.data(), one_sec.size() );
    } );

    while ( !writer_started.load( std::memory_order_acquire ) )
    {
        std::this_thread::yield();
    }
    std::this_thread::sleep_for( std::chrono::milliseconds( 5 ) );
    const auto t0 = std::chrono::steady_clock::now();
    const Status ab = sink.barge_in_abort();
    const auto t1 = std::chrono::steady_clock::now();
    writer.join();

    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>( t1 - t0 ).count();
    CHECK( t, ab.ok() );
    CHECK( t, elapsed_ms < 100 );
    CHECK_EQ( t, write_status.code(), Errc::Busy );
    CHECK( t, sink.barge_in_latched() );
    CHECK( t, sink.frames_written_48k() < 48000uLL );
    sink.close();
}

void check_edge_cases_and_concurrency( TestRun& t )
{
    light_ai::audio::Downsampler24To16 ds {};
    const std::array<float, 3u> bad_ds { 0.1f, std::numeric_limits<float>::quiet_NaN(), 0.2f };
    std::array<int16_t, 4u> ds_out { 7, 7, 7, 7 };
    std::size_t produced = 99u;
    CHECK_EQ( t, ds.process_float_to_s16( bad_ds.data(), bad_ds.size(), ds_out.data(), ds_out.size(), produced ).code(),
              Errc::Invalid );
    CHECK_EQ( t, produced, 99u );
    CHECK_EQ( t, ds_out[0], static_cast<int16_t>( 7 ) );
    ds.reset();
    CHECK_EQ( t, ds.buffered_samples(), 0u );

    light_ai::audio::SpeexAec aec {};
    CHECK_EQ( t, aec.init_system( 160u, 1600u, 16000u, "libnonexistent_speexdsp_test_999.so" ).code(), Errc::Absent );
    CHECK( t, !aec.initialized() );
    const std::array<int16_t, 160u> z {};
    std::array<int16_t, 160u> out {};
    CHECK_EQ( t, aec.cancel( z.data(), z.data(), out.data(), out.size() ).code(), Errc::Failed );

    light_ai::audio::AlsaPlaybackSink sink {};
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.fade_curve = light_ai::audio::FadeCurve::Linear;
    CHECK_EQ( t, sink.open_system( cfg, nullptr, nullptr, "libnonexistent_asound_test_999.so" ).code(), Errc::Absent );
    CHECK( t, !sink.is_open() );

    // Unloaded AlsaPlaybackLibHandle::make_ops() returns empty ops (N9).
    light_ai::audio::AlsaPlaybackLibHandle unloaded_lib {};
    const auto empty_ops = unloaded_lib.make_ops();
    CHECK( t, empty_ops.open == nullptr && empty_ops.writei == nullptr );

    MockPlaybackState st {};
    light_ai::audio::AudioRing ref_ring {};
    light_ai::platform::PiMutex ref_mu {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( st, true ), &ref_ring, &ref_mu ).ok() );

    std::array<float, 300u> multi {};
    multi.fill( 0.25f );
    CHECK( t, sink.write_24k_float( multi.data(), multi.size() ).ok() );
    CHECK_EQ( t, sink.frames_written_48k(), 600uLL );
    {
        const std::lock_guard<light_ai::platform::PiMutex> lk( ref_mu );
        light_ai::audio::AudioFrame ref {};
        CHECK( t, ref_ring.pop( ref ) );
        CHECK_EQ( t, ref.sample_count, static_cast<uint16_t>( light_ai::audio::kAudioFrameSamples ) );
    }
    CHECK( t, sink.drain().ok() );
    CHECK_EQ( t, st.drain_calls, 1 );
    sink.close();
}


void check_sine_stitch_and_tail_zero( TestRun& t,
                                      const std::vector<int16_t>& played,
                                      const std::size_t fade_start,
                                      const std::size_t fade_frames,
                                      const int max_step )
{
    CHECK( t, played.size() > fade_start + fade_frames );
    if ( played.size() <= fade_start + fade_frames )
    {
        return;
    }
    if ( fade_start > 0u )
    {
        const int before = static_cast<int>( played[fade_start - 1u] );
        const int at = static_cast<int>( played[fade_start] );
        CHECK( t, std::abs( at - before ) <= max_step );
    }
    for ( std::size_t i = fade_start + fade_frames; i < played.size(); ++i )
    {
        CHECK_EQ( t, played[i], static_cast<int16_t>( 0 ) );
    }
}

void check_barge_in_period_silence_and_margin( TestRun& t )
{
    MockPlaybackState mock {};
    mock.hw_buffer_frames = 2048u;
    mock.period_frames = 480u;
    mock.rewind_hw_advance = 32u;

    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;
    cfg.fade_curve = light_ai::audio::FadeCurve::RaisedCosine;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ) ).ok() );

    // 480 samples @ 24 kHz -> 960 frames @ 48 kHz (2 full ALSA periods) of 440 Hz sine at 0.9 amplitude.
    std::array<float, 480u> sine {};
    for ( std::size_t i = 0u; i < sine.size(); ++i )
    {
        sine[i] = 0.9f * static_cast<float>( std::sin( ( kTwoPi * 440.0 * static_cast<double>( i ) ) / 24000.0 ) );
    }
    CHECK( t, sink.write_24k_float( sine.data(), sine.size() ).ok() );
    CHECK( t, sink.barge_in_abort().ok() );

    // BL-1.2: rewind margin prevents -EPIPE XRUN even when HW pointer advances 32 frames before writei.
    CHECK_EQ( t, sink.xrun_count(), 0uLL );
    CHECK_EQ( t, mock.prepare_calls, 1 );
    CHECK_EQ( t, mock.open_calls, 2 );
    CHECK_EQ( t, mock.close_calls, 1 );
    // BL-1.1 + NB-6: drain finishes on period boundary with pure silence (no stale DMA sine residue)
    // and continuous stitch between played sine margin and fade start.
    CHECK( t, !mock.played_samples.empty() );
    CHECK_EQ( t, mock.played_samples.size() % mock.period_frames, 0u );
    const std::size_t fade_start = static_cast<std::size_t>( light_ai::audio::kPlaybackRewindMarginFrames );
    check_sine_stitch_and_tail_zero( t, mock.played_samples, fade_start, 240u, 1800 );
    sink.close();
}

void check_barge_in_delay_epipe_and_speex_unloaded( TestRun& t )
{
    MockPlaybackState mock {};
    mock.hw_buffer_frames = 2048u;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ) ).ok() );
    std::array<float, 240u> tone {};
    tone.fill( 0.5f );
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );

    // NB-1: delay() returning -EPIPE (already underrun/silent) must drop+prepare without synthetic fade pulse.
    mock.inject_delay_error = -EPIPE;
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK( t, mock.played_samples.empty() );
    CHECK_EQ( t, mock.drop_calls, 1 );
    CHECK_EQ( t, mock.drain_calls, 0 );
    CHECK_EQ( t, mock.prepare_calls, 1 );
    CHECK_EQ( t, mock.open_calls, 2 );
    CHECK_EQ( t, mock.close_calls, 1 );
    sink.close();

    // NB-A: latency_us above kPlaybackMaxLatencyUs is rejected.
    light_ai::audio::AlsaPlaybackConfig bad_lat {};
    bad_lat.latency_us = light_ai::audio::kPlaybackMaxLatencyUs + 1u;
    CHECK_EQ( t, sink.open( bad_lat, make_mock_pb_ops( mock, true ) ).code(), Errc::Invalid );

    // NB-5: unloaded SpeexLibHandle::make_ops() returns empty ops table.
    light_ai::audio::SpeexLibHandle unloaded {};
    const auto empty_ops = unloaded.make_ops();
    CHECK( t, empty_ops.state_init == nullptr );
    CHECK( t, empty_ops.cancellation == nullptr );
}


void run_barge_in_hop_case( TestRun& t,
                            const std::size_t hops,
                            const bool with_rewind,
                            const std::size_t advance_per_write )
{
    MockPlaybackState mock {};
    mock.hw_buffer_frames = 1920u;
    mock.period_frames = 480u;
    mock.rewind_hw_advance = with_rewind ? 32u : 0u;
    mock.advance_per_write = advance_per_write;

    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;
    cfg.fade_curve = light_ai::audio::FadeCurve::RaisedCosine;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, with_rewind ) ).ok() );

    std::array<float, 256u> hop {};
    for ( std::size_t h = 0u; h < hops; ++h )
    {
        for ( std::size_t i = 0u; i < hop.size(); ++i )
        {
            const double idx = static_cast<double>( ( h * 256u ) + i );
            hop[i] = 0.9f * static_cast<float>( std::sin( ( kTwoPi * 440.0 * idx ) / 24000.0 ) );
        }
        CHECK( t, sink.write_24k_float( hop.data(), hop.size() ).ok() );
    }
    const std::size_t pre_played = mock.played_samples.size();
    const std::size_t pre_pending = mock.pending_samples.size();
    CHECK( t, sink.barge_in_abort().ok() );
    CHECK_EQ( t, sink.xrun_count(), 0uLL );
    if ( !with_rewind )
    {
        CHECK_EQ( t, mock.played_samples.size(), pre_played );
        CHECK_EQ( t, mock.drop_calls, 1 );
        CHECK_EQ( t, mock.open_calls, 2 );
        CHECK_EQ( t, mock.close_calls, 1 );
        sink.close();
        return;
    }
    CHECK( t, mock.played_samples.size() > pre_played );
    CHECK_EQ( t, mock.played_samples.size() % mock.period_frames, 0u );

    const std::size_t margin_f = static_cast<std::size_t>( light_ai::audio::kPlaybackRewindMarginFrames );
    const std::size_t kept = std::min( pre_pending, margin_f );
    const std::size_t tail_start = pre_played + kept + 240u;
    CHECK( t, mock.played_samples.size() > tail_start );
    bool all_zero = true;
    for ( std::size_t i = tail_start; i < mock.played_samples.size(); ++i )
    {
        if ( mock.played_samples[i] != 0 )
        {
            all_zero = false;
            break;
        }
    }
    CHECK( t, all_zero );
    sink.close();
}

void check_barge_in_ring_wrap_sweep( TestRun& t )
{
    for ( std::size_t hops = 1u; hops <= 30u; ++hops )
    {
        run_barge_in_hop_case( t, hops, true, 0u );
        run_barge_in_hop_case( t, hops, false, 0u );
    }
    // Path 0 < queued <= kPlaybackRewindMarginFrames (512 written, 448 advance -> 64 queued).
    run_barge_in_hop_case( t, 1u, true, 448u );
    run_barge_in_hop_case( t, 10u, true, 448u );
}


bool play_tone_phrase_audible( light_ai::audio::AlsaPlaybackSink& sink,
                               const MockPlaybackState& mock,
                               const bool do_drain )
{
    std::array<float, 240u> tone {};
    tone.fill( 0.5f );
    const std::size_t before = mock.played_samples.size();
    if ( !sink.write_24k_float( tone.data(), tone.size() ).ok() )
    {
        return false;
    }
    if ( do_drain && !sink.drain().ok() )
    {
        return false;
    }
    int peak = 0;
    for ( std::size_t i = before; i < mock.played_samples.size(); ++i )
    {
        peak = std::max( peak, std::abs( static_cast<int>( mock.played_samples[i] ) ) );
    }
    return peak > 8000;
}

void check_ag052_six_phrases( TestRun& t )
{
    MockPlaybackState mock {};
    mock.simulate_ag052_toggle = true;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ) ).ok() );
    for ( int phrase = 0; phrase < 6; ++phrase )
    {
        CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    }
    CHECK( t, !mock.output_muted );
    CHECK_EQ( t, mock.prepare_calls, 1 );
    CHECK_EQ( t, mock.open_calls, 7 );
    CHECK_EQ( t, mock.close_calls, 6 );
    sink.close();
}

void check_ag052_barge_in_reopen( TestRun& t )
{
    for ( int mode = 0; mode < 2; ++mode )
    {
        const bool with_rewind = ( mode == 0 );
        MockPlaybackState mock {};
        mock.simulate_ag052_toggle = true;
        light_ai::audio::AlsaPlaybackConfig cfg {};
        cfg.channels = 1u;
        cfg.fade_samples = 240u;

        light_ai::audio::AlsaPlaybackSink sink {};
        CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, with_rewind ) ).ok() );
        std::array<float, 240u> tone {};
        tone.fill( 0.5f );
        for ( int iter = 0; iter < 2; ++iter )
        {
            CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
            CHECK( t, sink.barge_in_abort().ok() );
            CHECK( t, sink.barge_in_latched() );
            sink.clear_barge_in();
            CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
        }
        CHECK( t, !mock.output_muted );
        CHECK_EQ( t, mock.prepare_calls, 1 );
        sink.close();
    }
}

void check_ag052_xrun_suspend_reopen( TestRun& t )
{
    MockPlaybackState mock {};
    mock.simulate_ag052_toggle = true;
    mock.inject_resume_error = -EIO;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ) ).ok() );
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );

    mock.inject_epipe_count = 1;
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    CHECK( t, !mock.output_muted );

    mock.inject_estrpipe_count = 1;
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    CHECK( t, !mock.output_muted );
    CHECK_EQ( t, sink.xrun_count(), 2uLL );
    CHECK_EQ( t, mock.prepare_calls, 1 );
    sink.close();
}

void check_ag052_reopen_failure_and_cap( TestRun& t )
{
    MockPlaybackState mock {};
    mock.simulate_ag052_toggle = true;
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;

    std::ostringstream log_out;
    std::ostringstream log_err;
    const Log log( log_out, log_err );
    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ), nullptr, nullptr, &log ).ok() );
    std::array<float, 240u> tone {};
    tone.fill( 0.5f );
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );

    // Single transient open() failure on drain(): logs error, stays logically open (reopen_pending), next phrase recovers.
    mock.inject_open_fail_count = 1;
    CHECK( t, !sink.drain().ok() );
    CHECK( t, sink.is_open() );
    CHECK( t, sink.reopen_pending() );
    CHECK( t, log_err.str().find( "reopen failed" ) != std::string::npos );
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    CHECK( t, sink.is_open() );
    CHECK( t, !sink.reopen_pending() );

    // Persistent open() failure across an entire phrase: non-blocking backoff + per-phrase cap (3), then next phrase recovers.
    mock.inject_open_fail_count = 100;
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK( t, !sink.drain().ok() );
    CHECK( t, sink.is_open() && sink.reopen_pending() );
    const int opens_after_drain = mock.open_calls;

    // Immediate first retry on next phrase (attempt 2/3), then skipped during 200 ms non-blocking backoff.
    CHECK( t, !sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK_EQ( t, mock.open_calls - opens_after_drain, 1 );
    for ( int chunk = 0; chunk < 10; ++chunk )
    {
        mock.mock_now_ns += 15000000LL;  // +15 ms each (< 200 ms total)
        CHECK( t, !sink.write_24k_float( tone.data(), tone.size() ).ok() );
    }
    CHECK_EQ( t, mock.open_calls - opens_after_drain, 1 );

    // After backoff expires (>= 200 ms), attempt 3/3 fires and hits per-phrase cap.
    mock.mock_now_ns += light_ai::audio::kPlaybackReopenBackoffNs;
    CHECK( t, !sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK_EQ( t, mock.open_calls - opens_after_drain, 2 );
    for ( int chunk = 0; chunk < 5; ++chunk )
    {
        mock.mock_now_ns += light_ai::audio::kPlaybackReopenBackoffNs;
        CHECK( t, !sink.write_24k_float( tone.data(), tone.size() ).ok() );
    }
    CHECK_EQ( t, mock.open_calls - opens_after_drain, 2 );

    // End of failed phrase resets per-utterance retry budget; next phrase recovers audibly immediately.
    CHECK( t, !sink.drain().ok() );
    mock.inject_open_fail_count = 0;
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    CHECK( t, sink.is_open() && !sink.reopen_pending() );

    // Barge-in abort + clear_barge_in on a pending sink also resets budget for the next phrase.
    mock.inject_open_fail_count = 100;
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK( t, !sink.drain().ok() );
    CHECK( t, !sink.barge_in_abort().ok() );
    sink.clear_barge_in();
    mock.inject_open_fail_count = 0;
    CHECK( t, play_tone_phrase_audible( sink, mock, true ) );
    CHECK( t, sink.is_open() && !sink.reopen_pending() );

    sink.close();
    CHECK( t, !sink.is_open() && !sink.reopen_pending() );
}

void check_ag052_reopen_preserves_state( TestRun& t )
{
    MockPlaybackState mock {};
    mock.simulate_ag052_toggle = true;
    light_ai::audio::AudioRing aec_ring {};
    light_ai::platform::PiMutex ref_mu {};
    light_ai::audio::AlsaPlaybackConfig cfg {};
    cfg.channels = 1u;
    cfg.fade_samples = 240u;

    light_ai::audio::AlsaPlaybackSink sink {};
    CHECK( t, sink.open( cfg, make_mock_pb_ops( mock, true ), &aec_ring, &ref_mu ).ok() );

    std::array<float, 240u> tone {};
    tone.fill( 0.5f );
    mock.inject_epipe_count = 1;
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
    const uint64_t frames_before = sink.frames_written_48k();
    const uint64_t ref_before = aec_ring.pushed_count();
    CHECK( t, frames_before > 0uLL );
    CHECK( t, ref_before > 0uLL );
    CHECK_EQ( t, sink.xrun_count(), 1uLL );

    CHECK( t, sink.barge_in_abort().ok() );
    CHECK( t, sink.barge_in_latched() );
    CHECK_EQ( t, sink.barge_in_count(), 1uLL );
    CHECK_EQ( t, sink.xrun_count(), 1uLL );
    CHECK( t, sink.frames_written_48k() >= frames_before );

    sink.clear_barge_in();
    CHECK( t, sink.write_24k_float( tone.data(), tone.size() ).ok() );
    CHECK( t, aec_ring.pushed_count() > ref_before );
    sink.close();
}

}  // namespace

void test_voice_sink_vocos_aec( TestRun& t )
{
    check_resamplers( t );
    check_resampler_clipping( t );
    check_vocos_istft( t );
    check_vocos_istft_sine_sign( t );
    check_vocos_istft_fp16_values( t );
    check_speex_aec( t );
    check_alsa_playback_and_barge_in( t );
    check_alsa_xrun_and_suspend_recovery( t );
    check_barge_in_period_silence_and_margin( t );
    check_barge_in_delay_epipe_and_speex_unloaded( t );
    check_barge_in_ring_wrap_sweep( t );
    check_barge_in_latency_and_cancel( t );
    check_edge_cases_and_concurrency( t );
    check_ag052_six_phrases( t );
    check_ag052_barge_in_reopen( t );
    check_ag052_xrun_suspend_reopen( t );
    check_ag052_reopen_failure_and_cap( t );
    check_ag052_reopen_preserves_state( t );
}
