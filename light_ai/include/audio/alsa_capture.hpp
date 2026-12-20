// SPDX-License-Identifier: MIT
// include/audio/alsa_capture.hpp
// Low-power ALSA audio capture on A55 (0-3) with USB webcam mic auto-detection,
// dlopen("libasound.so.2") runtime binding, VadTrigger, AudioRing, and EventFd wake.

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "audio/vad_trigger.hpp"
#include "core/audio_ring.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "platform/event_fd.hpp"
#include "platform/pi_mutex.hpp"
#include "platform/stack_thread.hpp"

class Log;

namespace light_ai::audio
{

constexpr uint32_t kAlsaMinPeriods = 4u;
constexpr uint32_t kAlsaMaxPeriods = 8u;
constexpr uint32_t kAlsaMaxChannels = 2u;
constexpr std::size_t kAlsaMaxDmaBufferBytes = 65536u;
constexpr int kAlsaMinWaitTimeoutMs = 1;
constexpr int kAlsaMaxWaitTimeoutMs = 200;
constexpr std::size_t kAlsaDefaultThreadStackBytes = 512u * 1024u;

// ALSA ABI constants matching libasound2 (alsa-lib 1.2.x).
constexpr int kSndPcmStreamCapture = 1;
constexpr int kSndPcmFormatS16Le = 2;
constexpr int kSndPcmAccessRwInterleaved = 3;
constexpr int kSndPcmNonblock = 0x00000001;

// C-style function pointer table for ALSA PCM calls (backed by dlopen or unit-test mock).
struct PcmOps
{
    const void* ctx = nullptr;
    int ( *open )( const void* ctx, void** pcm_out, const char* name, int stream, int mode ) = nullptr;
    int ( *close )( const void* ctx, void* pcm ) = nullptr;
    int ( *set_params )( const void* ctx, void* pcm, int format, int access, unsigned int channels, unsigned int rate,
                         int soft_resample, unsigned int latency_us ) = nullptr;
    int ( *prepare )( const void* ctx, void* pcm ) = nullptr;
    int ( *start )( const void* ctx, void* pcm ) = nullptr;
    int ( *resume )( const void* ctx, void* pcm ) = nullptr;
    int ( *wait )( const void* ctx, void* pcm, int timeout_ms ) = nullptr;
    long ( *readi )( const void* ctx, void* pcm, void* buffer, unsigned long size ) = nullptr;
    int ( *drop )( const void* ctx, void* pcm ) = nullptr;
};

// Runtime loader for libasound.so.2 via dlopen (zero compile-time ALSA header dependency).
class AlsaLibHandle : private NonMovable<AlsaLibHandle>
{
public:
    using OpenFn = int ( * )( void**, const char*, int, int );
    using CloseFn = int ( * )( void* );
    using SetParamsFn = int ( * )( void*, int, int, unsigned int, unsigned int, int, unsigned int );
    using PrepareFn = int ( * )( void* );
    using StartFn = int ( * )( void* );
    using ResumeFn = int ( * )( void* );
    using WaitFn = int ( * )( void*, int );
    using ReadiFn = long ( * )( void*, void*, unsigned long );
    using DropFn = int ( * )( void* );

    AlsaLibHandle() noexcept = default;
    ~AlsaLibHandle() { unload(); }

    Status load( const char* soname = "libasound.so.2" ) noexcept;
    void unload() noexcept;
    bool loaded() const noexcept { return dl_handle_ != nullptr; }
    PcmOps make_ops() noexcept;

public:
    OpenFn open_fn = nullptr;
    CloseFn close_fn = nullptr;
    SetParamsFn set_params_fn = nullptr;
    PrepareFn prepare_fn = nullptr;
    StartFn start_fn = nullptr;
    ResumeFn resume_fn = nullptr;
    WaitFn wait_fn = nullptr;
    ReadiFn readi_fn = nullptr;
    DropFn drop_fn = nullptr;

private:
    void* dl_handle_ = nullptr;
};

struct AlsaCaptureConfig
{
    std::string device_name = "auto";
    std::string proc_cards_path = "/proc/asound/cards";
    uint32_t sample_rate_hz = kAudioSampleRateHz;
    uint32_t channels = 1u;
    bool allow_stereo_fallback = true;
    uint32_t period_frames = kAudioFrameSamples;
    uint32_t periods = kAlsaMinPeriods;
    int wait_timeout_ms = 50;
    std::size_t thread_stack_bytes = kAlsaDefaultThreadStackBytes;
    VadConfig vad {};
};

struct AlsaCaptureStats
{
    uint64_t frames_captured = 0;
    uint64_t frames_dropped = 0;
    uint64_t xrun_recoveries = 0;
    uint64_t wake_triggers = 0;
    uint64_t silence_ns = 0;
    uint32_t active_channels = 0;
    Errc last_error = Errc::Ok;
    bool speech_active = false;
    bool running = false;
};

// Parses /proc/asound/cards text and selects the first USB-Audio capture card
// (e.g. " 3 [Webcam ]: USB-Audio - Canyon CNS CWC5 Webcam" -> "plughw:CARD=Webcam,DEV=0").
// Fail-closed: leaves out_device untouched when no valid USB-Audio card is found.
Status select_usb_card_from_text( std::string_view cards_text, std::string& out_device );

// Reads proc_cards_path (bounded to 16 KiB) and resolves a USB-Audio ALSA device string.
Status detect_usb_capture_device( std::string& out_device, const char* proc_cards_path = "/proc/asound/cards" );

// Validates AlsaCaptureConfig fail-closed against sample rate, channel, period, DMA, and VAD budgets.
Status validate_alsa_capture_config( const AlsaCaptureConfig& cfg ) noexcept;

// Overflow-safe stereo S16_LE to mono S16_LE downmix (caller guarantees dst has >= frames slots
// and src has >= frames * 2 slots).
void downmix_stereo_to_mono( const int16_t* interleaved_stereo, int16_t* mono_out, std::size_t frames ) noexcept;

// Single-owner lifecycle contract: start(), stop(), ~AlsaCapture(), resolved_device(), wake_fd(),
// and drain_wake() must be serialized by the owning thread. pop_frame() and stats() are thread-safe.
// After a fatal capture error (stats().running == false), call stop() before calling start() again.
class AlsaCapture : private NonMovable<AlsaCapture>
{
public:
    AlsaCapture() noexcept = default;
    ~AlsaCapture() { stop(); }

    // Starts ALSA capture thread on A55 (0-3). Fail-closed: leaves object stopped on error.
    // external_wake_efd (optional, caller-owned) must outlive stop().
    Status start( const AlsaCaptureConfig& cfg, const Log* log = nullptr,
                  light_ai::platform::EventFd* external_wake_efd = nullptr,
                  const PcmOps* ops_override = nullptr ) noexcept;

    // Idempotent, safe to call multiple times or when not started.
    void stop() noexcept;

    bool pop_frame( AudioFrame& out ) noexcept;
    AlsaCaptureStats stats() const noexcept;
    const std::string& resolved_device() const noexcept { return resolved_device_; }
    int wake_fd() const noexcept { return wake_efd_.fd(); }
    void drain_wake() const noexcept { wake_efd_.drain(); }

private:
    Status resolve_device_and_ops( const AlsaCaptureConfig& cfg, const PcmOps* ops_override, std::string& out_device,
                                   PcmOps& out_ops ) noexcept;
    Status open_and_configure_pcm( const AlsaCaptureConfig& cfg, const std::string& device, const PcmOps& ops,
                                   void*& out_pcm, uint32_t& out_channels ) noexcept;
    Status commit_and_launch_worker( AlsaCaptureConfig&& cfg_copy, std::string&& device, const PcmOps& ops,
                                     void* pcm, uint32_t chosen_ch, const VadTrigger& new_vad, const Log* log,
                                     light_ai::platform::EventFd* external_wake_efd ) noexcept;
    void rollback_start_failure() noexcept;
    void capture_loop() noexcept;
    bool poll_and_read_step( uint32_t& staged_frames, bool& pending_xrun ) noexcept;
    bool recover_suspend() noexcept;
    bool handle_read_error( long rc, bool& pending_xrun_flag ) noexcept;
    void publish_frame( uint32_t sample_count, bool xrun_recovered ) noexcept;
    void close_pcm() noexcept;

private:
    mutable light_ai::platform::PiMutex mx_;
    AudioRing ring_;
    AlsaCaptureStats stats_ {};

    AlsaCaptureConfig cfg_ {};
    std::string resolved_device_;
    AlsaLibHandle lib_;
    PcmOps ops_ {};
    void* pcm_ = nullptr;
    uint32_t active_channels_ = 1u;

    VadTrigger vad_;
    light_ai::platform::EventFd wake_efd_;
    light_ai::platform::EventFd* external_wake_efd_ = nullptr;
    const Log* log_ = nullptr;

    std::atomic<bool> stop_req_ { false };
    StackThread worker_;
    bool started_ = false;

    std::array<int16_t, kAudioFrameSamples * kAlsaMaxChannels> raw_pcm_ {};
    AudioFrame scratch_frame_ {};
};

}  // namespace light_ai::audio
