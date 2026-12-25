// SPDX-License-Identifier: MIT
// include/audio/speex_aec.hpp
// Mockable dlopen("libspeexdsp.so.1") wrapper for SpeexDSP acoustic echo cancellation (16 kHz, 160-sample frames).

#pragma once

#include <cstddef>
#include <cstdint>

#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kSpeexAecSampleRateHz = 16000u;
constexpr uint32_t kSpeexAecFrameSamples = 160u;
constexpr uint32_t kSpeexAecMinFilterLen = 160u;
constexpr uint32_t kSpeexAecMaxFilterLen = 4800u;
constexpr int kSpeexEchoSetSamplingRate = 24;
constexpr float kAecDefaultMinErleDb = 6.0f;
constexpr uint32_t kAecDefaultErleDebounceFrames = 100u;  // 1.0 s sustained collapse (> convergence time)
constexpr uint32_t kAecDefaultConvergeFrames = 20u;       // 200 ms healthy ERLE before reset monitor arms
static_assert( kAecDefaultErleDebounceFrames > kAecDefaultConvergeFrames,
               "ERLE collapse debounce must exceed convergence window" );
constexpr float kAecDefaultMinRefRms = 250.0f;
constexpr float kAecDefaultDoubleTalkRatioMax = 1.5f;

struct AecErleMonitorConfig
{
    float min_erle_db = kAecDefaultMinErleDb;
    uint32_t debounce_frames = kAecDefaultErleDebounceFrames;
    uint32_t converge_frames = kAecDefaultConvergeFrames;
    float min_ref_rms = kAecDefaultMinRefRms;
    float double_talk_ratio_max = kAecDefaultDoubleTalkRatioMax;
};

struct AecErleStats
{
    float last_erle_db = 0.0f;
    uint32_t collapsed_streak = 0u;
    uint32_t reset_count = 0u;
    uint32_t double_talk_frames = 0u;
    bool converged = false;
    bool reset_triggered = false;
    bool valid = false;
};

// C-style function pointer table for SpeexDSP echo canceller (backed by dlopen or unit-test mock).
struct SpeexAecOps
{
    const void* ctx = nullptr;
    void* ( *state_init )( const void* ctx, int frame_size, int filter_length ) = nullptr;
    void ( *state_destroy )( const void* ctx, void* state ) = nullptr;
    void ( *state_reset )( const void* ctx, void* state ) = nullptr;
    void ( *cancellation )( const void* ctx,
                            void* state,
                            const int16_t* rec,
                            const int16_t* play,
                            int16_t* out ) = nullptr;
    int ( *ctl )( const void* ctx, void* state, int request, void* ptr ) = nullptr;
};

// Runtime loader for libspeexdsp.so.1 via dlopen (zero compile-time speexdsp header dependency).
class SpeexLibHandle : private NonMovable<SpeexLibHandle>
{
public:
    using StateInitFn = void* ( * )( int, int );
    using StateDestroyFn = void ( * )( void* );
    using StateResetFn = void ( * )( void* );
    using CancellationFn = void ( * )( void*, const int16_t*, const int16_t*, int16_t* );
    using CtlFn = int ( * )( void*, int, void* );

    SpeexLibHandle() noexcept = default;
    ~SpeexLibHandle() { unload(); }

    Status load( const char* soname = "libspeexdsp.so.1" ) noexcept;
    void unload() noexcept;
    void swap( SpeexLibHandle& other ) noexcept;
    bool loaded() const noexcept { return dl_handle_ != nullptr; }
    SpeexAecOps make_ops() noexcept;

public:
    StateInitFn state_init_fn = nullptr;
    StateDestroyFn state_destroy_fn = nullptr;
    StateResetFn state_reset_fn = nullptr;
    CancellationFn cancellation_fn = nullptr;
    CtlFn ctl_fn = nullptr;

private:
    void* dl_handle_ = nullptr;
};

// Computes deterministic RMS of an S16_LE PCM frame (returns 0.0f on null or zero samples).
float compute_rms_i16( const int16_t* samples_in, std::size_t samples ) noexcept;

// Computes deterministic Echo Return Loss Enhancement in dB: 10 * log10(E_mic / E_clean).
// Fails closed without mutating `out_erle_db` on null pointers, zero samples, or non-positive/non-finite energy.
bool compute_erle_db( const int16_t* mic_in,
                      const int16_t* clean_out,
                      std::size_t samples,
                      float& out_erle_db ) noexcept;

class SpeexAec : private NonMovable<SpeexAec>
{
public:
    SpeexAec() noexcept = default;
    ~SpeexAec() { shutdown(); }

    Status init( uint32_t frame_size,
                 uint32_t filter_length,
                 uint32_t sample_rate_hz,
                 const SpeexAecOps& ops ) noexcept;
    Status init_system( uint32_t frame_size,
                        uint32_t filter_length,
                        uint32_t sample_rate_hz,
                        const char* soname = "libspeexdsp.so.1" ) noexcept;
    void shutdown() noexcept;
    void reset() noexcept;

    // Cancels acoustic echo from `mic_in` using `ref_in` (16 kHz S16_LE, `frame_size` samples).
    // Fail-closed with zero mutation of `clean_out` on invalid state, null pointers, or size mismatch.
    Status cancel( const int16_t* mic_in,
                   const int16_t* ref_in,
                   int16_t* clean_out,
                   std::size_t samples ) noexcept;

    // Cancels acoustic echo and monitors ERLE with double-talk protection and debounced reset
    // (Risk #30e: guards against +-50..100 ppm clock drift without false resets during double-talk).
    Status cancel_monitored( const int16_t* mic_in,
                             const int16_t* ref_in,
                             int16_t* clean_out,
                             std::size_t samples,
                             const AecErleMonitorConfig& cfg,
                             AecErleStats& out_stats ) noexcept;

    bool initialized() const noexcept { return state_ != nullptr; }
    bool converged() const noexcept { return erle_converged_; }
    uint32_t frame_size() const noexcept { return frame_size_; }
    uint32_t filter_length() const noexcept { return filter_length_; }

private:
    void destroy_state() noexcept;
    void update_erle_state( double erle_db, const AecErleMonitorConfig& cfg, AecErleStats& stats ) noexcept;

private:
    SpeexLibHandle owned_lib_ {};
    SpeexAecOps ops_ {};
    void* state_ = nullptr;
    uint32_t frame_size_ = 0u;
    uint32_t filter_length_ = 0u;
    uint32_t erle_collapsed_streak_ = 0u;
    uint32_t erle_converge_streak_ = 0u;
    uint32_t erle_reset_count_ = 0u;
    uint32_t double_talk_frames_ = 0u;
    bool erle_converged_ = false;
};

}  // namespace light_ai::audio
