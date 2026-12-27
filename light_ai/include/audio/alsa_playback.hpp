// SPDX-License-Identifier: MIT
// include/audio/alsa_playback.hpp
// ALSA playback sink for light-ai-voice (plughw:2,0, 24->48 kHz playback, 16 kHz AEC efference copy,
// click-free 5-10 ms fade-out barge-in abort, and optional continuous feeder stream for Entry 083).

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "audio/resampler_24k.hpp"
#include "core/audio_ring.hpp"
#include "core/non_copyable.hpp"
#include "core/spsc_ring.hpp"
#include "core/status.hpp"
#include "platform/event_fd.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/stack_thread.hpp"

class Log;

namespace light_ai::audio
{

constexpr int kSndPcmStreamPlayback = 0;
constexpr int kPlaybackFormatS16Le = 2;
constexpr int kPlaybackAccessRwInterleaved = 3;
constexpr uint32_t kPlaybackRateHz = 48000u;
constexpr uint32_t kPlaybackMinFadeSamples = 240u;               // 5 ms @ 48 kHz
constexpr uint32_t kPlaybackMaxFadeSamples = 480u;               // 10 ms @ 48 kHz
constexpr std::size_t kPlaybackMaxChunk24k = 256u;               // 1 Vocos hop = 256 @ 24 kHz -> 512 @ 48 kHz
constexpr std::size_t kPlaybackFeederChunk24k = 240u;            // 10 ms @ 24 kHz
constexpr std::size_t kPlaybackFeederChunk48k = 480u;            // 10 ms @ 48 kHz
constexpr std::size_t kPlaybackFeederChunk16k = 160u;            // 10 ms @ 16 kHz (kAudioFrameSamples)
constexpr std::size_t kPlaybackTxRingSamples = 16384u;           // ~682 ms @ 24 kHz (64 KiB, power of 2)
constexpr std::size_t kPlaybackDefaultPrebufferSamples24k = 3u * kPlaybackMaxChunk24k;  // 768 @ 24 kHz (32 ms)
constexpr std::size_t kPlaybackPrebufferMaxWaitTicks = 4u;       // 4 unchanged ticks ceiling for undrained phrases
constexpr std::size_t kPlaybackPrebufferMaxTotalWaitTicks = 8u;  // 80 ms total ceiling for slow trickle producers
constexpr std::size_t kPlaybackFeederStackBytes = 131072u;       // 128 KiB StackThread stack
// Emergency reopen silence warm-up (40.0 ms = 4 * 480 @ 48 kHz, M3).
constexpr std::size_t kPlaybackWarmupSilenceFrames = 1920u;
constexpr int kPlaybackFeederBackoffPollMs = 10;                 // EventFd poll timeout when awaiting emergency reopen
constexpr std::size_t kPlaybackHistoryFrames = 2048u;            // Power of 2 (~42.7 ms @ 48 kHz), zero-alloc ring
constexpr std::size_t kPlaybackDrainSilenceChunkFrames = 512u;   // Chunk size for zero-alloc silence padding
constexpr std::size_t kPlaybackDrainSilenceTotalFrames = 2048u;  // Full DMA ring clear (>= 42.67 ms @ 48 kHz)
constexpr uint32_t kPlaybackMaxLatencyUs = 42666u;               // Caps ALSA ring <= kPlaybackDrainSilenceTotalFrames
constexpr long kPlaybackRewindMarginFrames = 96;                 // 2 ms @ 48 kHz safety margin before HW pointer
constexpr int64_t kPlaybackReopenBackoffNs = 200000000LL;        // 200 ms non-blocking reopen retry interval
constexpr int64_t kPlaybackReopenSlowBackoffNs = 1500000000LL;   // 1.5 s slow reopen probe after fast retries (M2)
constexpr int64_t kPlaybackWriteErrLogIntervalNs = 1000000000LL; // 1 s rate limit on unrecoverable write error logs
// 60 s rate limit on saturated slow reopen error logs.
constexpr int64_t kPlaybackReopenErrLogIntervalNs = 60000000000LL;
static_assert( kPlaybackFeederChunk48k <= kPlaybackDrainSilenceChunkFrames,
               "feeder chunk must fit in silence_48k_buf_" );
static_assert( kPlaybackWarmupSilenceFrames % kPlaybackFeederChunk48k == 0u,
               "kPlaybackWarmupSilenceFrames must be an exact multiple of kPlaybackFeederChunk48k" );
static_assert( kPlaybackDrainSilenceChunkFrames * 2u <= kPlaybackMaxChunk24k * 4u,
               "stereo_48k_buf_ must fit silence_48k_buf_" );
static_assert( kPlaybackMaxLatencyUs <= ( kPlaybackDrainSilenceTotalFrames * 1000000u ) / kPlaybackRateHz,
               "kPlaybackDrainSilenceTotalFrames must cover full ALSA ring at kPlaybackMaxLatencyUs" );
static_assert( kPlaybackMaxFadeSamples * 2u <= kPlaybackMaxChunk24k * 4u,
               "stereo_48k_buf_ must fit fade_48k_buf_" );
static_assert( kPlaybackMaxFadeSamples <= kPlaybackHistoryFrames,
               "recent_48k_ must fit fade_48k_buf_" );
static_assert( kPlaybackFeederChunk48k <= kPlaybackMaxChunk24k * 2u,
               "mono_48k_buf_ must fit a 10 ms continuous feeder chunk" );
static_assert( kPlaybackFeederChunk16k == kAudioFrameSamples,
               "Continuous feeder 16 kHz chunk must match AudioFrame sample count" );
static_assert( kPlaybackDefaultPrebufferSamples24k <= kPlaybackTxRingSamples / 2u,
               "Default startup prebuffer must fit comfortably in tx_24k_ring_" );

enum class FadeCurve : uint8_t
{
    Linear = 0,
    RaisedCosine = 1,
};

inline constexpr int64_t kTimingDelayUnknown = -1LL;

struct PlaybackTimingSnapshot
{
    uint64_t reopen_epoch = 0uLL;
    int64_t last_writei_ns = 0LL;
    int64_t delay_frames_48k = kTimingDelayUnknown;
    uint64_t xrun_count = 0uLL;
    bool continuous = false;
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
    bool continuous_stream = false;   // Entry 083 continuous silence-in-pauses feeder stream
    bool manual_feeder_step = false;  // Deterministic test mode: continuous state without spawning OS thread
    std::size_t startup_prebuffer_samples_24k = kPlaybackDefaultPrebufferSamples24k;  // 0 disables phrase prebuffering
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
    // In continuous mode, pushes into a lock-free SPSC ring without blocking on ALSA or a shared mutex.
    // Returns Errc::Busy when barge-in abort is latched (or ring full); fail-closed on invalid/non-finite input.
    Status write_24k_float( const float* pcm_24k, std::size_t count ) noexcept;

    // Note: non-owning pointers (aec_ref_ring, aec_ref_mu, log) must outlive the open sink until close().
    // Graceful end-of-utterance flush: in continuous mode keeps stream open (transitions to silence);
    // in synchronous mode drains and reopens PCM.
    Status drain() noexcept;

    // Click-free barge-in abort: in continuous mode signals atomic abort epoch so the feeder discards
    // queued audio and fades out in-stream without drop/close/open; in synchronous mode rewinds+fades+reopens.
    Status barge_in_abort() noexcept;
    void clear_barge_in() noexcept;

    // Resets per-utterance reopen retry cap and backoff when reopen is pending so the next phrase retries immediately.
    void reset_reopen_budget() noexcept;

    // Advances the continuous feeder by one 10 ms tick when `manual_feeder_step` is enabled (tests only).
    bool step_continuous_feeder_once() noexcept;

    // Lock-free atomic accessors (safe from main loop while continuous feeder thread is running).
    bool is_open() const noexcept { return open_state_.load( std::memory_order_acquire ); }
    bool is_continuous() const noexcept { return continuous_active_.load( std::memory_order_acquire ); }
    bool reopen_pending() const noexcept { return reopen_pending_atomic_.load( std::memory_order_acquire ); }
    bool barge_in_latched() const noexcept { return barge_in_latched_.load( std::memory_order_acquire ); }
    uint32_t active_channels() const noexcept { return active_channels_atomic_.load( std::memory_order_acquire ); }
    uint64_t frames_written_48k() const noexcept { return frames_written_atomic_.load( std::memory_order_acquire ); }
    uint64_t barge_in_count() const noexcept { return barge_in_count_atomic_.load( std::memory_order_acquire ); }
    uint64_t xrun_count() const noexcept { return xrun_count_atomic_.load( std::memory_order_acquire ); }
    uint64_t reopen_epoch() const noexcept { return reopen_epoch_atomic_.load( std::memory_order_acquire ); }
    uint64_t write_error_count() const noexcept { return write_error_count_atomic_.load( std::memory_order_acquire ); }
    uint64_t partial_write_count() const noexcept { return partial_write_count_atomic_.load( std::memory_order_acquire ); }
    uint64_t partial_write_error_count() const noexcept
    {
        return partial_write_error_count_atomic_.load( std::memory_order_acquire );
    }
    uint64_t delay_error_count() const noexcept { return delay_error_count_atomic_.load( std::memory_order_acquire ); }
    PlaybackTimingSnapshot timing_snapshot() const noexcept;
    // Reads the consistent timing snapshot while the caller already holds `*aec_ref_mu` (atomic with ring size).
    PlaybackTimingSnapshot timing_snapshot_under_ref_lock() const noexcept;

private:
    Status open_locked( const AlsaPlaybackConfig& cfg,
                        const PlaybackPcmOps& ops,
                        AudioRing* aec_ref_ring,
                        light_ai::platform::PiMutex* aec_ref_mu,
                        const Log* log ) noexcept;
    void stop_feeder_unlocked() noexcept;
    Status start_feeder_if_needed( const AlsaPlaybackConfig& cfg ) noexcept;
    void feeder_loop() noexcept;
    bool feeder_tick() noexcept;
    void feeder_wait_backoff() noexcept;
    void begin_stream_fade( uint64_t req_epoch ) noexcept;
    void reset_prebuffer_state( uint64_t synced_drain_epoch ) noexcept;
    std::size_t pop_feeder_24k_chunk() noexcept;
    bool fill_feeder_chunk( bool& push_ref_out ) noexcept;
    void push_ref_frame_direct_locked( int64_t writei_ns ) noexcept;
    int64_t query_delay_frames_locked() noexcept;
    void publish_timing_snapshot_locked( int64_t writei_ns, int64_t delay_frames_48k, bool lock_ref_mu ) noexcept;
    void log_write_error_rate_limited_locked( long rc, std::size_t partial_offset, std::size_t frame_count ) noexcept;
    void route_unrecoverable_write_error_locked( long rc, std::size_t partial_offset, std::size_t frame_count ) noexcept;
    void close_pcm_locked() noexcept;
    int64_t mono_now_ns_locked() const noexcept;
    void reset_reopen_budget_locked() noexcept;
    void write_warmup_silence_no_reopen_locked() noexcept;
    bool reopen_pcm_locked( bool apply_backoff ) noexcept;
    Status enqueue_24k_continuous( const float* pcm_24k, std::size_t count ) noexcept;
    void try_reopen_if_pending_locked( bool ignore_barge_in = false ) noexcept;
    void log_reopen_error_locked( const char* stage, int rc, bool already_saturated ) noexcept;
    void emit_aec_ref_frame_locked( AudioFrame& frame, bool publish_non_continuous ) noexcept;
    Status check_writable_locked() const noexcept;
    void reset_stream_state_locked() noexcept;
    void record_recent_48k_locked( const int16_t* mono_48k, std::size_t frame_count ) noexcept;
    void build_history_fade_locked( std::size_t rewind_frames, uint32_t fade_len ) noexcept;
    bool recover_suspend_locked( bool allow_during_barge_in ) noexcept;
    bool handle_write_error_locked( long rc,
                                    int& xrun_retries,
                                    int& transient_retries,
                                    bool allow_during_barge_in ) noexcept;
    const int16_t* prepare_write_source_locked( const int16_t* mono_48k, std::size_t frame_count ) noexcept;
    void record_write_progress_locked( const int16_t* mono_48k,
                                       std::size_t offset,
                                       std::size_t wrote,
                                       std::size_t rem,
                                       bool record_history ) noexcept;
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
    std::atomic<bool> continuous_active_ { false };
    std::atomic<bool> open_state_ { false };
    std::atomic<bool> reopen_pending_atomic_ { false };
    std::atomic<uint32_t> active_channels_atomic_ { 1u };
    std::atomic<uint64_t> frames_written_atomic_ { 0uLL };
    std::atomic<uint64_t> barge_in_count_atomic_ { 0uLL };
    std::atomic<uint64_t> xrun_count_atomic_ { 0uLL };
    std::atomic<uint64_t> reopen_epoch_atomic_ { 0uLL };
    std::atomic<int64_t> last_writei_ns_atomic_ { 0LL };
    std::atomic<int64_t> last_delay_frames_atomic_ { kTimingDelayUnknown };
    std::atomic<uint64_t> write_error_count_atomic_ { 0uLL };
    std::atomic<uint64_t> partial_write_count_atomic_ { 0uLL };
    std::atomic<uint64_t> partial_write_error_count_atomic_ { 0uLL };
    std::atomic<uint64_t> delay_error_count_atomic_ { 0uLL };
    PlaybackTimingSnapshot published_timing_ {};
    int64_t last_write_err_log_ns_ = 0LL;
    int64_t last_reopen_err_log_ns_ = 0LL;
    int64_t last_writei_ns_local_ = 0LL;
    std::atomic<uint64_t> abort_req_epoch_ { 0uLL };
    std::atomic<uint64_t> drain_req_epoch_ { 0uLL };
    std::atomic<bool> reset_reopen_req_ { false };
    std::atomic<bool> feeder_stop_ { false };
    light_ai::platform::EventFd stop_efd_ {};
    StackThread feeder_thread_ {};
    SpscRing<float, kPlaybackTxRingSamples> tx_24k_ring_ {};
    uint64_t frames_written_48k_ = 0uLL;
    uint64_t barge_in_count_ = 0uLL;
    uint64_t xrun_count_ = 0uLL;

    // Feeder-thread-only state (owned exclusively by feeder while continuous_active_ is true).
    uint64_t seen_abort_epoch_ = 0uLL;
    uint64_t seen_drain_epoch_ = 0uLL;
    bool prebuffering_ = true;
    std::size_t prebuffer_stall_ticks_ = 0u;
    std::size_t prebuffer_total_ticks_ = 0u;
    std::size_t prebuffer_last_avail_ = 0u;
    uint32_t active_fade_rem_ = 0u;
    uint32_t active_fade_pos_ = 0u;
    int16_t active_fade_start_ = 0;
    std::size_t warmup_silence_rem_ = 0u;
    std::array<float, kPlaybackFeederChunk24k> feeder_24k_buf_ {};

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
