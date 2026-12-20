// SPDX-License-Identifier: MIT
// include/audio/mel_frontend.hpp
// Fixed-capacity, zero-heap 80-bin log-Mel spectrogram frontend for 16 kHz mono S16_LE audio.
// Runs deterministically on Cortex-A55 (0-3) with 25 ms window (400 samples), 10 ms hop (160 samples),
// and 512-point radix-2 FFT. SDK-free: C++17 standard library and core/* headers only.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/audio_ring.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kMelSampleRateHz = kAudioSampleRateHz;
constexpr std::size_t kMelWindowSamples = 400u;
constexpr std::size_t kMelHopSamples = kAudioFrameSamples;
constexpr std::size_t kMelFftSize = 512u;
constexpr std::size_t kMelFftLog2 = 9u;
constexpr std::size_t kMelSpectrumBins = ( kMelFftSize / 2u ) + 1u;
constexpr std::size_t kMelBins = 80u;
constexpr std::size_t kMelMaxFilterWeights = kMelSpectrumBins * 2u;
constexpr float kMelDefaultFminHz = 0.0f;
constexpr float kMelDefaultFmaxHz = 8000.0f;
constexpr float kMelDefaultLogFloor = 1.0e-10f;
constexpr float kMelDefaultPreemphasis = 0.0f;

enum class MelScale : uint8_t
{
    Htk = 0,
    Slaney = 1,
};

struct MelConfig
{
    uint32_t sample_rate_hz = kMelSampleRateHz;
    float fmin_hz = kMelDefaultFminHz;
    float fmax_hz = kMelDefaultFmaxHz;
    float log_floor = kMelDefaultLogFloor;
    float preemphasis = kMelDefaultPreemphasis;
    MelScale scale = MelScale::Htk;
    bool slaney_area_norm = false;
};

struct MelFrame
{
    int64_t timestamp_ns = 0;
    uint64_t seq = 0;
    std::array<float, kMelBins> bins {};
};

struct MelFilterBand
{
    uint16_t fft_bin_start = 0;
    uint16_t fft_bin_count = 0;
    uint16_t weight_offset = 0;
};

// Validates MelConfig fail-closed against sample rate, frequency range, log floor, and pre-emphasis bounds.
Status validate_mel_config( const MelConfig& cfg ) noexcept;

// Converts frequency in Hz to Mel scale (HTK or Slaney) and back.
float hz_to_mel( float hz, MelScale scale ) noexcept;
float mel_to_hz( float mel, MelScale scale ) noexcept;

// Zero-heap 80-bin log-Mel frontend. After configure(), push_hop(), push_frame(), and compute_window()
// perform zero dynamic memory allocations and mutate no caller outputs on error.
class MelFrontend : private NonMovable<MelFrontend>
{
public:
    MelFrontend() noexcept;
    ~MelFrontend() = default;

    // Reconfigures window, FFT twiddles, and sparse 80-bin triangular Mel filterbank.
    // Fail-closed: leaves prior configuration and state intact if cfg is invalid.
    Status configure( const MelConfig& cfg ) noexcept;

    // Clears streaming overlap ring and frame counters without rebuilding filterbank tables.
    void reset() noexcept;

    // Computes one 80-bin log-Mel frame directly from kMelWindowSamples (400) S16_LE PCM samples.
    // Fail-closed: leaves out_bins untouched if pcm == nullptr.
    Status compute_window( const int16_t* pcm, std::array<float, kMelBins>& out_bins ) noexcept;

    // Feeds one 10 ms hop (kMelHopSamples == 160 S16_LE samples).
    // Returns true and writes out_frame once at least kMelWindowSamples (400) have been accumulated
    // (starting on the 3rd hop). Leaves out_frame untouched while warming up or on null pcm.
    bool push_hop( const int16_t* pcm, int64_t timestamp_ns, uint64_t seq, MelFrame& out_frame ) noexcept;

    // Convenience wrapper accepting a 10 ms AudioFrame from AlsaCapture / AudioRing.
    // Rejects frames with sample_count != kMelHopSamples without mutating out_frame.
    bool push_frame( const AudioFrame& frame, MelFrame& out_frame ) noexcept;

    const MelConfig& config() const noexcept { return cfg_; }
    uint64_t frames_emitted() const noexcept { return frames_emitted_; }
    std::size_t filter_weight_count() const noexcept { return filter_weight_count_; }

private:
    void init_window_and_fft_tables() noexcept;
    void build_filterbank( const MelConfig& cfg ) noexcept;
    void apply_window_and_fft( const int16_t* pcm ) noexcept;
    void fft_butterfly_stage( std::size_t len ) noexcept;
    void project_mel_bins( std::array<float, kMelBins>& out_bins ) const noexcept;

private:
    MelConfig cfg_ {};
    std::array<float, kMelWindowSamples> hann_window_ {};
    std::array<uint16_t, kMelFftSize> bit_rev_ {};
    std::array<float, kMelFftSize / 2u> twiddle_cos_ {};
    std::array<float, kMelFftSize / 2u> twiddle_sin_ {};

    std::array<MelFilterBand, kMelBins> filter_bands_ {};
    std::array<float, kMelMaxFilterWeights> filter_weights_ {};
    std::size_t filter_weight_count_ = 0;

    std::array<int16_t, kMelWindowSamples> overlap_pcm_ {};
    std::size_t filled_samples_ = 0;
    uint64_t frames_emitted_ = 0;

    std::array<float, kMelFftSize> fft_re_ {};
    std::array<float, kMelFftSize> fft_im_ {};
    std::array<float, kMelSpectrumBins> power_spec_ {};
};

}  // namespace light_ai::audio
