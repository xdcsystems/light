// SPDX-License-Identifier: MIT
// include/audio/voice_sdr_zipformer.hpp
// PR-W4-07 (PR-VOICE-SDR-ZIPFORMER): SdrEncoder (256 x k=24, R/D/T modes, 300 ms look-back,
// onset+offset delta branch, bit-packed 8 KiB W, 256 B STDP trace, 3-condition EMA c_sil),
// and SDR gate diagnostics (Jaccard, MP+JL).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "audio/mel_frontend.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

constexpr uint32_t kSdrDim = 256u;
constexpr uint32_t kSdrWords = kSdrDim / 64u;
constexpr uint32_t kSdrDefaultK = 24u;
constexpr uint32_t kSdrLookbackMs = 300u;
constexpr uint32_t kSdrLookbackFrames = 30u;  // 30 x 10 ms hop = 300 ms
constexpr std::size_t kSdrPackedWWords = ( kSdrDim * kSdrDim ) / 64u;  // 1024 x 8 B = 8 KiB
constexpr std::size_t kSdrPackedWBytes = kSdrPackedWWords * sizeof( uint64_t );
constexpr std::size_t kSdrStdpTraceBytes = kSdrDim;
constexpr std::size_t kSdrReadoutBudgetBytes = 88u * 1024u;
static_assert( ( kSdrDim % 64u ) == 0u, "kSdrDim must be a multiple of 64" );
static_assert( ( 3u * kMelBins ) <= kSdrDim, "3*kMelBins feature vector must fit inside kSdrDim" );

enum class SdrMode : uint8_t
{
    Recall = 0,
    Discovery = 1,
    Training = 2,
};

struct SdrCode
{
    std::array<uint64_t, kSdrWords> bits {};
    uint16_t active_count = 0u;
    SdrMode mode = SdrMode::Recall;
};

struct SdrEncoderConfig
{
    uint32_t k_active = kSdrDefaultK;
    uint32_t lookback_frames = kSdrLookbackFrames;
    float silence_ema_alpha = 0.05f;
    float onset_weight = 0.65f;
    float offset_weight = 0.35f;
    float stdp_decay = 0.90f;
    uint8_t stdp_pulse = 24u;
    uint64_t seed = 0x517CC1B727220A95uLL;
};

struct SdrHealthStats
{
    uint64_t frames_encoded = 0u;
    uint64_t silence_updates = 0u;
    uint32_t dead_units = 0u;
    uint32_t min_active_k = 0u;
    uint32_t max_active_k = 0u;
    float max_c_sil_drift = 0.0f;
};

struct SdrJaccardReport
{
    double intra_mean = 0.0;
    double inter_mean = 0.0;
    bool passed = false;
};

Status validate_sdr_config( const SdrEncoderConfig& cfg ) noexcept;

uint32_t sdr_popcount( const SdrCode& code ) noexcept;
double sdr_jaccard( const SdrCode& a, const SdrCode& b ) noexcept;
Status pool_utterance_sdr( const SdrCode* frames, std::size_t count, uint32_t k_active, SdrCode& out ) noexcept;
Status evaluate_two_level_jaccard( const SdrCode* codes, const uint32_t* class_ids, std::size_t count,
                                   double min_intra, double max_inter, SdrJaccardReport& out ) noexcept;

double marchenko_pastur_upper_edge( uint32_t n_samples, uint32_t dim, double sigma2 ) noexcept;
uint32_t corrected_jl_min_dim( uint32_t n_points, double eps ) noexcept;

class SdrEncoder : private NonCopyable<SdrEncoder>
{
public:
    SdrEncoder() noexcept = default;
    ~SdrEncoder() = default;

    Status configure( const SdrEncoderConfig& cfg ) noexcept;
    void reset() noexcept;

    // 3-condition EMA c_sil: updates ONLY when vad_silence && !playback_active && !consolidation_active.
    Status update_silence_ema( const std::array<float, kMelBins>& mel_bins, bool vad_silence,
                               bool playback_active, bool consolidation_active ) noexcept;

    Status encode_frame( const std::array<float, kMelBins>& mel_bins, SdrMode mode, SdrCode& out ) noexcept;

    SdrHealthStats health_stats() const noexcept;
    const std::array<float, kMelBins>& silence_ema() const noexcept { return c_sil_; }
    const std::array<uint8_t, kSdrStdpTraceBytes>& stdp_trace() const noexcept { return stdp_trace_; }
    uint32_t lookback_filled() const noexcept { return lookback_count_; }
    bool configured() const noexcept { return configured_; }

private:
    void init_packed_weights( uint64_t seed ) noexcept;
    void push_lookback_frame( const std::array<float, kMelBins>& centered ) noexcept;
    void compute_projections( const std::array<float, kMelBins>& centered,
                              std::array<float, kSdrDim>& scores ) const noexcept;
    void select_kwta( const std::array<float, kSdrDim>& scores, SdrMode mode, SdrCode& out ) noexcept;
    void update_stdp_trace( const SdrCode& code, SdrMode mode ) noexcept;

    bool configured_ = false;
    bool has_prev_frame_ = false;
    bool has_silence_ema_ = false;
    SdrEncoderConfig cfg_ {};
    uint32_t lookback_head_ = 0u;
    uint32_t lookback_count_ = 0u;
    uint64_t frames_encoded_ = 0u;
    uint64_t silence_updates_ = 0u;
    uint32_t min_active_k_ = kSdrDim;
    uint32_t max_active_k_ = 0u;
    float max_c_sil_drift_ = 0.0f;

    std::array<uint64_t, kSdrPackedWWords> w_packed_ {};  // 8 KiB bit-packed projection matrix
    std::array<uint8_t, kSdrStdpTraceBytes> stdp_trace_ {};  // 256 B STDP trace
    std::array<uint32_t, kSdrDim> activation_counts_ {};
    std::array<float, kMelBins> c_sil_ {};
    std::array<float, kMelBins> c_sil_initial_ {};
    std::array<float, kMelBins> prev_centered_ {};
    std::array<std::array<float, kMelBins>, kSdrLookbackFrames> lookback_ring_ {};
};

static_assert( kSdrPackedWBytes == 8192u, "Bit-packed W must be exactly 8 KiB" );
static_assert( sizeof( SdrEncoder ) <= kSdrReadoutBudgetBytes, "SdrEncoder must stay within 88 KiB budget" );

}  // namespace light_ai::audio
