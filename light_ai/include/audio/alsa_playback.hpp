// SPDX-License-Identifier: MIT
// include/audio/alsa_playback.hpp
// ALSA playback sink for light-ai-voice (plughw:2,0, 24->48 kHz playback, 16 kHz AEC efference copy,
// click-free 5-10 ms rewind+fade-out+drain barge-in abort with bounded latency).

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "audio/resampler_24k.hpp"
#include "core/audio_ring.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/pi_mutex.hpp"

class Log;

namespace light_ai::audio
{

constexpr int kSndPcmStreamPlayback = 0;
constexpr int kPlaybackFormatS16Le = 2;
constexpr int kPlaybackAccessRwInterleaved = 3;
constexpr uint32_t kPlaybackRateHz = 48000u;
constexpr uint32_t kPlaybackMinFadeSamples = 240u;     // 5 ms @ 48 kHz
constexpr uint32_t kPlaybackMaxFadeSamples = 480u;     // 10 ms @ 48 kHz
constexpr std::size_t kPlaybackMaxChunk24k = 256u;     // 1 Vocos hop = 256 @ 24 kHz -> 512 @ 48 kHz
constexpr std::size_t kPlaybackHistoryFrames = 2048u;  // Power of 2 (~42.7 ms @ 48 kHz), zero-alloc ring
constexpr std::size_t kPlaybackDrainSilenceChunkFrames = 512u;   // Chunk size for zero-alloc silence padding
constexpr std::size_t kPlaybackDrainSilenceTotalFrames = 2048u;  // Full DMA ring clear (>= 42.67 ms @ 48 kHz)
constexpr uint32_t kPlaybackMaxLatencyUs = 42666u;               // Caps ALSA ring <= kPlaybackDrainSilenceTotalFrames
constexpr long kPlaybackRewindMarginFrames = 96;                 // 2 ms @ 48 kHz safety margin before HW pointer
constexpr int64_t kPlaybackReopenBackoffNs = 200000000LL;        // 200 ms non-blocking reopen retry interval
static_assert( kPlaybackDrainSilenceChunkFrames * 2u <= kPlaybackMaxChunk24k * 4u,
               "stereo_48k_buf_ must fit silence_48k_buf_" );
static_assert( kPlaybackMaxLatencyUs <= ( kPlaybackDrainSilenceTotalFrames * 1000000u ) / kPlaybackRateHz,
               "kPlaybackDrainSilenceTotalFrames must cover full ALSA ring at kPlaybackMaxLatencyUs" );
static_assert( kPlaybackMaxFadeSamples * 2u <= kPlaybackMaxChunk24k * 4u,
               "stereo_48k_buf_ must fit fade_48k_buf_" );
static_assert( kPlaybackMaxFadeSamples <= kPlaybackHistoryFrames,
               "recent_48k_ must fit fade_48k_buf_" );

enum class FadeCurve : uint8_t
{
    Linear = 0,
    RaisedCosine = 1,
};

// C-style function pointer table for ALSA playback calls (backed by dlopen or unit-test mock).
// `delay`, `rewind`, and `resume` are optional (nullptr falls back to drop+prepare fade-out / prepare).
struct PlaybackPcmOps
{
    const void* ctx = nullptr;
    int ( *open )( const void* ctx, void** pcm_out, const char* name, int stream, int mode ) = nullptr;
    int ( *close )( const void* ctx, void* pcm ) = nullptr;
    int ( *set_params )( const void* ctx,
                         void* pcm,
                         int format,
                         int access,
                         unsigned int channels,
                         unsigned int rate,
                         int soft_resample,
                         unsigned int latency_us ) = nullptr;
    int ( *prepare )( const void* ctx, void* pcm ) = nullptr;
    long ( *writei )( const void* ctx, void* pcm, const void* buffer, unsigned long size ) = nullptr;
    int ( *drop )( const void* ctx, void* pcm ) = nullptr;
    int ( *drain )( const void* ctx, void* pcm ) = nullptr;
    int ( *delay )( const void* ctx, void* pcm, long* delayp ) = nullptr;
    long ( *rewind )( const void* ctx, void* pcm, unsigned long frames ) = nullptr;
    int ( *resume )( const void* ctx, void* pcm ) = nullptr;
    int64_t ( *now_ns )( const void* ctx ) = nullptr;  // Optional monotonic clock for tests; nullptr uses PerfClock.
};

// Runtime loader for libasound.so.2 playback symbols via dlopen (zero compile-time ALSA header dependency).
class AlsaPlaybackLibHandle : private NonMovable<AlsaPlaybackLibHandle>
{
public:
    using OpenFn = int ( * )( void**, const char*, int, int );
    using CloseFn = int ( * )( void* );
    using SetParamsFn = int ( * )( void*, int, int, unsigned int, unsigned int, int, unsigned int );
    using PrepareFn = int ( * )( void* );
    using WriteiFn = long ( * )( void*, const void*, unsigned long );
    using DropFn = int ( * )( void* );
    using DrainFn = int ( * )( void* );
    using DelayFn = int ( * )( void*, long* );
    using RewindFn = long ( * )( void*, unsigned long );
    using ResumeFn = int ( * )( void* );

    AlsaPlaybackLibHandle() noexcept = default;
    ~AlsaPlaybackLibHandle() { unload(); }

    Status load( const char* soname = "libasound.so.2" ) noexcept;
    void unload() noexcept;
    void swap( AlsaPlaybackLibHandle& other ) noexcept;
    bool loaded() const noexcept { return dl_handle_ != nullptr; }
    PlaybackPcmOps make_ops() noexcept;

public:
    OpenFn open_fn = nullptr;
    CloseFn close_fn = nullptr;
    SetParamsFn set_params_fn = nullptr;
    PrepareFn prepare_fn = nullptr;
    WriteiFn writei_fn = nullptr;
    DropFn drop_fn = nullptr;
    DrainFn drain_fn = nullptr;
    DelayFn delay_fn = nullptr;
    RewindFn rewind_fn = nullptr;
    ResumeFn resume_fn = nullptr;

private:
    void* dl_handle_ = nullptr;
};

struct AlsaPlaybackConfig
{
    std::string device = "plughw:2,0";
    uint32_t channels = 1u;  // 1 (mono, with optional stereo fallback) or 2 (stereo)
    uint32_t rate_hz = kPlaybackRateHz;
    uint32_t latency_us = 40000u;
    uint32_t fade_samples = 360u;  // 7.5 ms @ 48 kHz, in [240, 480]
    FadeCurve fade_curve = FadeCurve::RaisedCosine;
    bool allow_stereo_fallback = true;
};

class AlsaPlaybackSink : private NonMovable<AlsaPlaybackSink>
{
public:
    AlsaPlaybackSink() noexcept = default;
    ~AlsaPlaybackSink() { close(); }

    Status open( const AlsaPlaybackConfig& cfg,
                 const PlaybackPcmOps& ops,
                 AudioRing* aec_ref_ring = nullptr,
                 light_ai::platform::PiMutex* aec_ref_mu = nullptr,
                 const Log* log = nullptr ) noexcept;
    Status open_system( const AlsaPlaybackConfig& cfg,
                        AudioRing* aec_ref_ring = nullptr,
                        light_ai::platform::PiMutex* aec_ref_mu = nullptr,
                        const char* soname = "libasound.so.2",
                        const Log* log = nullptr ) noexcept;
    void close() noexcept;

    // Upsamples 24 kHz float audio to 48 kHz S16_LE for playback and downsamples to 16 kHz S16_LE
    // efference-copy frames pushed into `aec_ref_ring` (guarded by `aec_ref_mu` when non-null).
    // Locks per chunk (<= 256 samples) so concurrent barge_in_abort() completes with bounded latency.
    // Returns Errc::Busy when barge-in abort is latched; fail-closed on invalid/non-finite input.
    Status write_24k_float( const float* pcm_24k, std::size_t count ) noexcept;

    // Note: non-owning pointers (aec_ref_ring, aec_ref_mu, log) must outlive the open sink until close().
    // Graceful end-of-utterance flush via snd_pcm_drain() + close/open/set_params reopen.
    Status drain() noexcept;

    // Click-free barge-in abort: latches barge-in atomically before locking, rewinds queued ALSA
    // frames near the HW pointer (or drops+prepares if rewind is unavailable), writes a 5-10 ms
    // fade-out ramp plus a full-ring silence tail (2048 frames), drains (or drops on fallback), then reopens.
    Status barge_in_abort() noexcept;
    void clear_barge_in() noexcept;

    // Resets per-utterance reopen retry cap and backoff when reopen is pending so the next phrase retries immediately.
    void reset_reopen_budget() noexcept;

    // True while PCM handle is open OR temporarily closed awaiting reopen (false before open or after close()).
    bool is_open() const noexcept;
    bool reopen_pending() const noexcept;
    bool barge_in_latched() const noexcept { return barge_in_latched_.load( std::memory_order_acquire ); }
    uint32_t active_channels() const noexcept;
    uint64_t frames_written_48k() const noexcept;
    uint64_t barge_in_count() const noexcept;
    uint64_t xrun_count() const noexcept;

private:
    Status open_locked( const AlsaPlaybackConfig& cfg,
                        const PlaybackPcmOps& ops,
                        AudioRing* aec_ref_ring,
                        light_ai::platform::PiMutex* aec_ref_mu,
                        const Log* log ) noexcept;
    void close_pcm_locked() noexcept;
    int64_t mono_now_ns_locked() const noexcept;
    void reset_reopen_budget_locked() noexcept;
    bool reopen_pcm_locked( bool apply_backoff ) noexcept;
    void try_reopen_if_pending_locked() noexcept;
    void log_reopen_error_locked( const char* stage, int rc ) const noexcept;
    Status check_writable_locked() const noexcept;
    void reset_stream_state_locked() noexcept;
    void record_recent_48k_locked( const int16_t* mono_48k, std::size_t frame_count ) noexcept;
    void build_history_fade_locked( std::size_t rewind_frames, uint32_t fade_len ) noexcept;
    bool recover_suspend_locked( bool allow_during_barge_in ) noexcept;
    bool handle_write_error_locked( long rc,
                                    int& xrun_retries,
                                    int& transient_retries,
                                    bool allow_during_barge_in ) noexcept;
    Status write_pcm_frames_locked( const int16_t* mono_48k,
                                    std::size_t frame_count,
                                    bool record_history,
                                    bool allow_during_barge_in ) noexcept;
    bool write_fade_silence_drain_locked( uint32_t fade_len, std::size_t silence_frames ) noexcept;
    bool try_rewind_fade_locked( bool& ok_out ) noexcept;
    void push_aec_ref_chunk_locked( const float* pcm_24k, std::size_t count ) noexcept;

private:
    mutable light_ai::platform::PiMutex mx_ {};
    AlsaPlaybackLibHandle owned_lib_ {};
    PlaybackPcmOps ops_ {};
    void* pcm_ = nullptr;
    AudioRing* aec_ref_ring_ = nullptr;
    light_ai::platform::PiMutex* aec_ref_mu_ = nullptr;
    const Log* log_ = nullptr;
    AlsaPlaybackConfig saved_cfg_ {};
    bool reopen_pending_ = false;
    int reopen_failures_ = 0;
    bool has_reopen_backoff_ = false;
    int64_t last_reopen_fail_ns_ = 0LL;
    uint32_t active_channels_ = 1u;
    uint32_t fade_samples_ = 360u;
    FadeCurve fade_curve_ = FadeCurve::RaisedCosine;
    int16_t last_sample_48k_ = 0;
    std::atomic<bool> barge_in_latched_ { false };
    uint64_t frames_written_48k_ = 0uLL;
    uint64_t barge_in_count_ = 0uLL;
    uint64_t xrun_count_ = 0uLL;

    Upsampler24To48 upsampler_ {};
    Downsampler24To16 downsampler_ {};
    std::array<int16_t, kPlaybackHistoryFrames> recent_48k_ {};
    std::size_t recent_write_pos_ = 0u;
    std::size_t recent_filled_ = 0u;
    std::array<int16_t, kPlaybackMaxChunk24k * 2u> mono_48k_buf_ {};
    std::array<int16_t, kPlaybackMaxChunk24k * 4u> stereo_48k_buf_ {};
    std::array<int16_t, kPlaybackMaxFadeSamples> fade_48k_buf_ {};
    std::array<int16_t, kPlaybackDrainSilenceChunkFrames> silence_48k_buf_ {};
    std::array<int16_t, kPlaybackMaxChunk24k> ref_16k_tmp_ {};
    std::array<int16_t, kAudioFrameSamples> ref_16k_frame_ {};
    std::size_t ref_16k_fill_ = 0u;
};

}  // namespace light_ai::audio
