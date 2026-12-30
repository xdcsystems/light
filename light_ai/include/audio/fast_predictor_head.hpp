// SPDX-License-Identifier: MIT
// include/audio/fast_predictor_head.hpp
// Wave 8 (PR-W8-02 + K-53 Task 2): Zero-heap C++17 online fast predictor head (< 8 KiB, D=64, C<=8, tau, trust_q16)
// with VAD <= 10 Hz gate, self-voice veto, PlayingA/PlayingB/EventBargeIn reset, exponential trust decay,
// atomic CRC32C A/B .fpred persistence with paired_bion_gen_id split-brain guard, and atomic PairManifest A/B.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

#include "audio/companion_s2s_arbiter.hpp"
#include "core/audio_ring.hpp"
#include "core/ipc_contracts.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

inline constexpr std::size_t kFastPredFeatureDim = 64u;
inline constexpr std::size_t kFastPredMaxClasses = 8u;
inline constexpr uint64_t kFastPredMinVadIntervalNs = 100'000'000uLL;  // <= 10 Hz
inline constexpr float kFastPredMinTau = 0.05f;
inline constexpr float kFastPredMaxTau = 10.0f;
inline constexpr float kFastPredAgreementThreshold = 0.60f;
inline constexpr float kFastPredTrustDecayFactor = 0.75f;
inline constexpr uint16_t kFastPredMinTrustQ16 = 16384u;  // 0.25 fail-closed threshold
inline constexpr uint16_t kFastPredMaxTrustQ16 = 65535u;
inline constexpr uint32_t kFpredMagic = 0x44525046u;  // "FPRD"
inline constexpr uint32_t kFpredFormatVersion = 2u;
inline constexpr uint32_t kPairManifestMagic = 0x4D525042u;  // "BPRM"
inline constexpr uint32_t kPairManifestVersion = 1u;

enum class FastPredStepVeto : uint8_t
{
    None = 0u,
    NotLoaded = 1u,
    VadInactive = 2u,
    RateLimited = 3u,
    SelfVoice = 4u,
    PlaybackOrBargeIn = 5u,
    LowTrust = 6u,
    NonFiniteInput = 7u,
};

enum class FpredPairMatch : uint8_t
{
    kMatchedPrimary = 0u,
    kMatchedFallbackSlot = 1u,
    kMismatchFailClosed = 2u,
    kIoError = 3u,
};

struct alignas( 8 ) FastPredictorHeadParams
{
    uint32_t num_classes = 0u;
    float tau = 1.0f;
    uint16_t trust_q16 = kFastPredMaxTrustQ16;
    uint16_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
    std::array<float, kFastPredMaxClasses * kFastPredFeatureDim> weights {};
    std::array<float, kFastPredMaxClasses> biases {};
};
static_assert( sizeof( FastPredictorHeadParams ) < 4096u );
static_assert( std::is_trivially_copyable_v<FastPredictorHeadParams> );

struct alignas( 8 ) FpredFileImage
{
    uint32_t magic = kFpredMagic;
    uint32_t version = kFpredFormatVersion;
    uint64_t generation = 0uLL;
    uint64_t paired_bion_gen_id = 0uLL;
    FastPredictorHeadParams params {};
    uint32_t crc32c = 0u;
    uint32_t pad0 = 0u;
};
static_assert( sizeof( FpredFileImage ) == 2128u );
static_assert( offsetof( FpredFileImage, crc32c ) == 2120u );
static_assert( std::is_trivially_copyable_v<FpredFileImage> );

struct alignas( 8 ) PairManifest
{
    uint32_t magic = kPairManifestMagic;
    uint32_t version = kPairManifestVersion;
    uint64_t pair_seq = 0uLL;
    uint64_t bion_gen_id = 0uLL;
    uint64_t fpred_gen_id = 0uLL;
    uint32_t fpred_crc32c = 0u;
    uint32_t crc32c = 0u;
};
static_assert( sizeof( PairManifest ) == 40u );
static_assert( offsetof( PairManifest, crc32c ) == 36u );
static_assert( std::is_trivially_copyable_v<PairManifest> );

struct FastPredictorPrediction
{
    uint16_t pred_class = 0u;
    uint16_t trust_q16 = 0u;
    float confidence = 0.0f;
    float margin = 0.0f;
    std::array<float, kFastPredMaxClasses> probs {};
    bool triggered = false;
    FastPredStepVeto veto = FastPredStepVeto::None;
};

struct FastPredictorHeadConfig
{
    uint16_t min_trust_q16 = kFastPredMinTrustQ16;
    float agreement_threshold = kFastPredAgreementThreshold;
    float trust_decay_factor = kFastPredTrustDecayFactor;
    float min_confidence = 0.50f;
};

// Validates head parameters (1 <= num_classes <= 8, finite tau in [0.05, 10], all weights/biases finite).
Status validate_fast_predictor_params( const FastPredictorHeadParams& params ) noexcept;

// Computes deterministic CRC32C of the serialized FpredFileImage payload for PairManifest binding.
uint32_t compute_fpred_image_crc32c( const FastPredictorHeadParams& params,
                                     uint64_t generation,
                                     uint64_t paired_bion_gen_id ) noexcept;

// Computes deterministic softmax inference on a 64-dim feature vector (zero heap).
Status infer_fast_predictor_head( const FastPredictorHeadParams& params,
                                  const std::array<float, kFastPredFeatureDim>& features,
                                  FastPredictorPrediction& out_pred ) noexcept;

// Zero-heap online predictor head (< 8 KiB total footprint).
class FastPredictorOnlineHead
{
public:
    FastPredictorOnlineHead() noexcept = default;

    Status load_params( const FastPredictorHeadParams& params, const FastPredictorHeadConfig& cfg = {} ) noexcept;
    void reset_runtime_state() noexcept;
    // Fail-closed trust zeroing when .bion/.fpred generation pairing mismatches (Window W1).
    void disable_trust_fail_closed() noexcept;

    // Instant state reset on PlayingA / PlayingB or EventBargeIn.
    void on_arbiter_state( ArbiterState arbiter_state ) noexcept;
    void on_barge_in( const ipc::EventBargeIn& ev ) noexcept;

    // Evaluates one audio/VAD frame strictly under VAD <= 10 Hz, !(flags & kAudioFlagSelfVoice),
    // non-playback arbiter state, and trust_q16 >= min_trust_q16. Zero heap allocations.
    FastPredictorPrediction step( uint64_t now_mono_ns,
                                  bool vad_active,
                                  uint32_t audio_frame_flags,
                                  ArbiterState arbiter_state,
                                  const std::array<float, kFastPredFeatureDim>& features ) noexcept;

    // Updates trust_q16 from slow-path agreement ratio in [0, 1].
    // Agreement < agreement_threshold (0.6) applies exponential decay; below min_trust_q16 disables triggers.
    void observe_slow_path_agreement( float agreement_ratio ) noexcept;

    bool loaded() const noexcept { return loaded_; }
    uint16_t trust_q16() const noexcept { return params_.trust_q16; }
    bool trust_enabled() const noexcept { return loaded_ && params_.trust_q16 >= cfg_.min_trust_q16; }
    uint64_t reset_count() const noexcept { return reset_count_; }
    uint64_t inference_count() const noexcept { return inference_count_; }
    const FastPredictorHeadParams& params() const noexcept { return params_; }

private:
    FastPredictorHeadParams params_ {};
    FastPredictorHeadConfig cfg_ {};
    uint64_t last_vad_infer_ns_ = 0uLL;
    uint64_t reset_count_ = 0uLL;
    uint64_t inference_count_ = 0uLL;
    uint32_t last_barge_in_gen_ = 0u;
    bool loaded_ = false;
    bool has_inferred_ = false;
};
static_assert( sizeof( FastPredictorOnlineHead ) < 8192u );

// Atomic A/B .fpred persistence (O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC -> fsync -> rename -> dir fsync).
// Slots are <dir>/fast_pred_a.fpred and <dir>/fast_pred_b.fpred.
Status save_fpred_ab( std::string_view dir_path,
                      const FastPredictorHeadParams& params,
                      uint64_t generation,
                      std::string* out_written_path = nullptr,
                      uint64_t paired_bion_gen_id = 0uLL ) noexcept;

// Fail-closed load of the newest valid A/B .fpred slot (falls back to older slot on bad CRC/magic/NaN).
// Never mutates out_params or out_generation on error.
Status load_fpred_ab( std::string_view dir_path,
                      FastPredictorHeadParams& out_params,
                      uint64_t& out_generation,
                      char* out_slot_tag = nullptr ) noexcept;

// Fail-closed paired load matching expected_bion_gen_id across A/B .fpred slots (max generation among matches).
// Returns kMatchedPrimary when the newest valid slot matches, kMatchedFallbackSlot when an older valid slot
// matches (Window W2 rollback), kMismatchFailClosed when valid slots exist but none match (Window W1; caller
// must zero trust_q16 = 0 and disable FastPredictorFeedback), or kIoError when neither slot is valid.
// Never mutates out_params or out_generation on kMismatchFailClosed or kIoError.
FpredPairMatch load_fpred_ab_for_bion( std::string_view dir_path,
                                       uint64_t expected_bion_gen_id,
                                       FastPredictorHeadParams& out_params,
                                       uint64_t& out_generation,
                                       char* out_slot_tag = nullptr ) noexcept;

// Atomic A/B PairManifest persistence (<dir>/pair_manifest_a.bin and <dir>/pair_manifest_b.bin).
// Uses O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC, mode 0644, tmp -> fsync -> rename -> dir fsync; rejects symlinks.
Status save_pair_manifest_ab( std::string_view dir_path,
                              const PairManifest& manifest,
                              std::string* out_written_path = nullptr ) noexcept;

// Fail-closed A/B PairManifest load: validates both slots (O_NOFOLLOW, size, magic, version, CRC32C)
// and returns the valid slot with maximum pair_seq. Never mutates out_manifest on error.
Status load_pair_manifest_ab( std::string_view dir_path,
                              PairManifest& out_manifest,
                              char* out_slot_tag = nullptr ) noexcept;

}  // namespace light_ai::audio
