// SPDX-License-Identifier: MIT
// include/audio/vocos_istft.hpp
// Zero-allocation Vocos iSTFT synthesis (n_fft=1024, hop=256, 513 Hermitian bins, periodic Hann OLA).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace light_ai::audio
{

constexpr std::size_t kVocosFftSize = 1024u;
constexpr std::size_t kVocosFreqBins = ( kVocosFftSize / 2u ) + 1u;  // 513
constexpr std::size_t kVocosHopSize = 256u;
constexpr std::size_t kVocosTailSize = kVocosFftSize - kVocosHopSize;  // 768
constexpr float kVocosMagClampMin = -11.0f;
constexpr float kVocosMagClampMax = 11.0f;
constexpr float kVocosMaxMagnitude = 100.0f;  // Vocos ISTFTHead clip(exp(mag), max=1e2)

class VocosIstft
{
public:
    VocosIstft() noexcept;

    void reset() noexcept;

    // Synthesizes one 256-sample hop at 24 kHz from FP16 log-magnitude and phase bins (513 bins each).
    // Fail-closed with zero mutation of out_hop_256 or OLA tail on invalid arguments or non-finite inputs.
    Status synthesize_mag_phase_fp16( const uint16_t* mag_fp16,
                                      const uint16_t* phase_fp16,
                                      std::size_t bin_count,
                                      float* out_hop_256,
                                      std::size_t out_cap ) noexcept;

    // Synthesizes one 256-sample hop at 24 kHz from FP32 complex spectrum (513 Hermitian bins).
    // Fail-closed with zero mutation of out_hop_256 or OLA tail on invalid arguments or non-finite inputs.
    Status synthesize_real_imag_fp32( const float* real_bins,
                                      const float* imag_bins,
                                      std::size_t bin_count,
                                      float* out_hop_256,
                                      std::size_t out_cap ) noexcept;

private:
    bool run_ifft_and_ola( float* out_hop_256 ) noexcept;

    std::array<uint16_t, kVocosFftSize> bit_rev_ {};
    std::array<float, kVocosFftSize / 2u> twiddle_cos_ {};
    std::array<float, kVocosFftSize / 2u> twiddle_sin_ {};
    std::array<float, kVocosFftSize> hann_window_ {};
    std::array<float, kVocosFftSize> work_re_ {};
    std::array<float, kVocosFftSize> work_im_ {};
    std::array<float, kVocosTailSize> ola_tail_ {};
};

}  // namespace light_ai::audio
