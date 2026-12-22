// SPDX-License-Identifier: MIT
// include/vision/vision_latent_sdr.hpp
// PR-W4-09 (PR-VISION-LATENT-SDR): Auxiliary textless ventral stream (Vision -> SDR).
// Preserves retina_y8 + RetinaTemporalDiff as primary dorsal stream; adds:
//   - AC-09-N1: SeqlockBox<VisionEmbeddingMailbox> (1088 B, 512xFP16) + MpmcRing256<64> latest-frame-wins transport
//   - Phase A: Frozen deterministic linear/PCA projection (128..512 -> 256, < 0.25 ms, <= 2 MiB RAM, 0 CMA, noexcept)
//   - Phase A calibration gate: 2-scene separability (intra_cos >= 0.90, inter_cos <= 0.50, gap >= 0.40)
//   - Phase B: Sparse coding (256 x k=24, reusing audio::SdrCode) + cortical injection with BG [208, 256) == 0.0f
//   - AC-09-N4 (Risk #17): Cross-modal isolation (modality tagging + disjoint cortical masks, zero shared state with voice)
//   - AC-09-N5: Strict CORE_0 / CORE_1 / CORE_0_1 enforcement (0 CORE_2 touches)

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "app/memory_index_bridge.hpp"
#include "audio/voice_sdr_zipformer.hpp"
#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"
#include "npu/rknn_tensor_attr.hpp"

namespace light_ai::vision
{

inline constexpr uint32_t kVisionEmbMinDim = rknn_tensor::kVisionEmbMinDim;
inline constexpr uint32_t kVisionEmbMaxDim = rknn_tensor::kVisionEmbMaxDim;
inline constexpr uint32_t kVisionSdrDim = audio::kSdrDim;
inline constexpr uint32_t kVisionSdrWords = audio::kSdrWords;
inline constexpr uint32_t kVisionSdrDefaultK = audio::kSdrDefaultK;
inline constexpr uint32_t kVisionBgMotorSliceBegin = 208u;
inline constexpr uint32_t kVisionBgMotorSliceEnd = 256u;
inline constexpr uint32_t kVisionRingCapacity = 64u;
inline constexpr uint16_t kVisionNotifyMsgType = 101u;
inline constexpr uint16_t kVisionMailboxFlagValid = 1u << 0u;
inline constexpr uint16_t kVisionMailboxFlagL2Norm = 1u << 1u;
inline constexpr std::size_t kVisionRamBudgetBytes = 2u * 1024u * 1024u;
inline constexpr double kCalibMinIntraCos = 0.90;
inline constexpr double kCalibMaxInterCos = 0.50;
inline constexpr double kCalibMinGap = 0.40;

static_assert( kVisionBgMotorSliceBegin < kVisionBgMotorSliceEnd, "BG motor slice must be non-empty" );
static_assert( kVisionBgMotorSliceEnd == kVisionSdrDim, "BG motor slice must end at kVisionSdrDim" );

// Disjoint cortical bank masks (Risk #17):
//   - Full cortical mask: bits [0, 208) set, BG motor slice [208, 256) strictly 0.
//   - Disjoint voice bank: bits [0, 104) set.
//   - Disjoint vision bank: bits [104, 208) set (104 neurons, 0 overlap with voice or BG).
constexpr std::array<uint64_t, kVisionSdrWords> make_cortical_mask() noexcept
{
    return {
        0xFFFFFFFFFFFFFFFFuLL,  // [0..63]
        0xFFFFFFFFFFFFFFFFuLL,  // [64..127]
        0xFFFFFFFFFFFFFFFFuLL,  // [128..191]
        0x000000000000FFFFuLL,  // [192..207], [208..255] == 0
    };
}

constexpr std::array<uint64_t, kVisionSdrWords> make_disjoint_voice_mask() noexcept
{
    return {
        0xFFFFFFFFFFFFFFFFuLL,  // [0..63]
        0x000000FFFFFFFFFFuLL,  // [64..103]
        0x0000000000000000uLL,  // [128..191]
        0x0000000000000000uLL,  // [192..255]
    };
}

constexpr std::array<uint64_t, kVisionSdrWords> make_disjoint_vision_mask() noexcept
{
    return {
        0x0000000000000000uLL,  // [0..63]
        0xFFFFFF0000000000uLL,  // [104..127]
        0xFFFFFFFFFFFFFFFFuLL,  // [128..191]
        0x000000000000FFFFuLL,  // [192..207], [208..255] == 0
    };
}

// AC-09-N1: Seqlock mailbox for 128..512-dim FP16 penultimate vision embeddings (> kRingPayloadMaxBytes = 248 B).
struct alignas( 64 ) VisionEmbeddingMailbox
{
    uint32_t seq;                // offset 0: even/odd seqlock counter
    uint32_t crc32c;             // offset 4: CRC32C over bytes [8..1088)
    uint32_t frame_id;           // offset 8
    uint16_t dim;                // offset 12: [128, 512]
    uint16_t npu_core_mask;      // offset 14: strictly CORE_0 (1), CORE_1 (2), or CORE_0_1 (3)
    uint16_t flags;              // offset 16: kVisionMailboxFlag*
    uint16_t pad0;               // offset 18
    uint32_t pad1;               // offset 20
    uint64_t t_capture_ns;       // offset 24: CLOCK_MONOTONIC
    uint64_t t_rga_done_ns;      // offset 32: CLOCK_MONOTONIC
    uint64_t t_npu_done_ns;      // offset 40: CLOCK_MONOTONIC
    uint64_t t_adapter_done_ns;  // offset 48: CLOCK_MONOTONIC
    uint64_t t_mali_inject_ns;   // offset 56: CLOCK_MONOTONIC
    uint16_t emb_fp16[kVisionEmbMaxDim];  // offset 64..1088 (1024 B)
};

static_assert( sizeof( VisionEmbeddingMailbox ) == 1088u, "VisionEmbeddingMailbox must be 1088 B (17 cache lines)" );
static_assert( offsetof( VisionEmbeddingMailbox, seq ) == 0u, "seq must be at offset 0 for SeqlockBox" );
static_assert( offsetof( VisionEmbeddingMailbox, crc32c ) == 4u, "crc32c must be at offset 4" );
static_assert( offsetof( VisionEmbeddingMailbox, frame_id ) == 8u, "payload CRC starts at offset 8" );
static_assert( ( sizeof( VisionEmbeddingMailbox ) % sizeof( uint32_t ) ) == 0u, "size must be multiple of 4" );
static_assert( std::is_trivially_copyable_v<VisionEmbeddingMailbox>, "mailbox must be trivially copyable" );

// Compact MpmcRing256 notification paired with SeqlockBox<VisionEmbeddingMailbox>.
struct alignas( 8 ) VisionMailboxNotification
{
    uint64_t t_npu_done_ns;
    uint32_t frame_id;
    uint32_t mailbox_seq;
    uint16_t dim;
    uint16_t npu_core_mask;
    uint32_t pad;
};

static_assert( sizeof( VisionMailboxNotification ) == 24u, "VisionMailboxNotification must be 24 B" );
static_assert( sizeof( VisionMailboxNotification ) <= ipc::kRingPayloadMaxBytes, "must fit in RingSlot256" );
static_assert( std::is_trivially_copyable_v<VisionMailboxNotification>, "notification must be trivially copyable" );

struct VisionTimestampChain
{
    uint64_t t_capture_ns = 0u;
    uint64_t t_rga_done_ns = 0u;
    uint64_t t_npu_done_ns = 0u;
    uint64_t t_adapter_done_ns = 0u;
    uint64_t t_mali_inject_ns = 0u;
};

struct VisionChannelStats
{
    uint64_t published_frames = 0u;
    uint64_t dropped_oldest_notifications = 0u;
    uint64_t notify_push_failed = 0u;
    uint64_t read_success = 0u;
    uint64_t read_retries = 0u;
    uint64_t read_aborts = 0u;
    uint64_t torn_reads = 0u;
};

// Modality-tagged SDR code reusing audio::SdrCode without modifying PR-W4-07 layout.
struct TaggedSdrCode
{
    audio::SdrCode code {};
    uint8_t context_modality = app::kMemoryModalityVision;
    uint32_t frame_id = 0u;
};

struct VisionSdrConfig
{
    uint32_t input_dim = 256u;
    uint32_t k_active = kVisionSdrDefaultK;
    unsigned npu_core_mask = rknn_tensor::kCoreMask01;
    uint64_t projection_seed = 0x9E3779B97F4A7C15uLL;
    float cortical_gain_na = 1.0f;
    float cortical_clamp_na = 10.0f;
    // Optional cortical unit mask; all-zero defaults to make_cortical_mask().
    // Fail-closed: setting any BG motor slice bit [208, 256) is rejected with Errc::Invalid.
    std::array<uint64_t, kVisionSdrWords> active_unit_mask {};
};

struct VisionCalibrationReport
{
    double intra_cos = 0.0;
    double inter_cos = 0.0;
    double gap = 0.0;
    bool passed = false;
};

uint32_t compute_mailbox_crc32c( const VisionEmbeddingMailbox& mb ) noexcept;
bool is_monotonic_publish_chain( uint64_t t_capture_ns, uint64_t t_rga_done_ns, uint64_t t_npu_done_ns ) noexcept;
bool is_monotonic_timestamp_chain( const VisionTimestampChain& ts ) noexcept;
Status pack_fp32_to_mailbox( const float* emb,
                             uint32_t dim,
                             uint32_t frame_id,
                             unsigned npu_core_mask,
                             const VisionTimestampChain& ts,
                             VisionEmbeddingMailbox& out_mb ) noexcept;
Status validate_vision_sdr_config( const VisionSdrConfig& cfg ) noexcept;
Status evaluate_two_scene_separability( const std::array<float, kVisionSdrDim>* embeddings,
                                        const uint32_t* scene_ids,
                                        std::size_t count,
                                        double min_intra_cos,
                                        double max_inter_cos,
                                        double min_gap,
                                        VisionCalibrationReport& out_report ) noexcept;

// AC-09-N1: Lock-free SeqlockBox + MpmcRing256 transport with latest-frame-wins / drop-oldest overload policy.
class VisionLatentChannel : private NonCopyable<VisionLatentChannel>
{
public:
    VisionLatentChannel() noexcept;
    ~VisionLatentChannel() = default;

    // Quiescent-only reset (must not run concurrently with publish/try_read_latest).
    void reset() noexcept;
    Status publish( const VisionEmbeddingMailbox& src ) noexcept;
    bool try_read_latest( VisionEmbeddingMailbox& out_dst, uint32_t& out_retries, uint32_t max_retries = 8u ) noexcept;
    bool pop_notification( VisionMailboxNotification& out_notif ) noexcept;
    VisionChannelStats stats() const noexcept;

private:
    ipc::SeqlockBox<VisionEmbeddingMailbox> mailbox_ {};
    ipc::MpmcRing256<kVisionRingCapacity> notify_ring_ {};
    std::atomic<uint64_t> published_frames_ { 0u };
    std::atomic<bool> in_publish_ { false };
    std::atomic<uint64_t> dropped_oldest_ { 0u };
    std::atomic<uint64_t> notify_push_failed_ { 0u };
    std::atomic<uint64_t> read_success_ { 0u };
    std::atomic<uint64_t> read_retries_ { 0u };
    std::atomic<uint64_t> read_aborts_ { 0u };
    std::atomic<uint64_t> torn_reads_ { 0u };
};

// Phase A (frozen linear/PCA projection) + Phase B (256 x k=24 sparse coding & BG-safe cortical injection).
// Completely isolated from audio::SdrEncoder (0 shared weights, 0 shared STDP trace, 0 CMA, <= 2 MiB RAM).
class VisionSdrEncoder : private NonCopyable<VisionSdrEncoder>
{
public:
    VisionSdrEncoder() noexcept = default;
    ~VisionSdrEncoder() = default;

    Status configure( const VisionSdrConfig& cfg ) noexcept;
    Status configure_with_matrix( const VisionSdrConfig& cfg, const float* row_major_w, std::size_t count ) noexcept;
    void reset() noexcept;

    // Phase A: Deterministic frozen linear projection (128..512 -> 256, zero heap, noexcept).
    Status project_fp32( const float* emb, uint32_t dim, std::array<float, kVisionSdrDim>& out_latent ) const noexcept;
    Status project_fp16( const uint16_t* emb_fp16,
                         uint32_t dim,
                         std::array<float, kVisionSdrDim>& out_latent ) const noexcept;

    // Phase B: Top-k sparse coding with strict BG [208, 256) exclusion and optional disjoint modality mask.
    Status encode_latent( const std::array<float, kVisionSdrDim>& latent,
                          uint32_t frame_id,
                          TaggedSdrCode& out_sdr ) const noexcept;
    Status encode_fp32( const float* emb, uint32_t dim, uint32_t frame_id, TaggedSdrCode& out_sdr ) const noexcept;
    Status encode_from_mailbox( const VisionEmbeddingMailbox& mb,
                                uint64_t t_adapter_done_ns,
                                TaggedSdrCode& out_sdr ) const noexcept;

    // Cortical injection: writes finite clamped current only into active SDR bits in [0, 208);
    // strictly guarantees out_na[n] == 0.0f for all n in [208, 256) (BG motor slice).
    Status inject_into_cortical_current( const TaggedSdrCode& sdr,
                                         std::array<float, kVisionSdrDim>& out_na ) const noexcept;

    bool configured() const noexcept { return configured_; }
    const VisionSdrConfig& config() const noexcept { return cfg_; }
    const std::array<uint64_t, kVisionSdrWords>& effective_unit_mask() const noexcept { return effective_mask_; }

private:
    void init_deterministic_projection( uint64_t seed, uint32_t input_dim ) noexcept;

    bool configured_ = false;
    VisionSdrConfig cfg_ {};
    std::array<uint64_t, kVisionSdrWords> effective_mask_ {};
    std::array<float, static_cast<std::size_t>( kVisionSdrDim ) * kVisionEmbMaxDim> proj_w_ {};  // 512 KiB
};

static_assert( sizeof( VisionSdrEncoder ) <= kVisionRamBudgetBytes,
               "VisionSdrEncoder must fit strictly within <= 2 MiB RAM budget" );
static_assert( sizeof( VisionLatentChannel ) <= ( 128u * 1024u ),
               "VisionLatentChannel must stay compact (<= 128 KiB)" );

}  // namespace light_ai::vision
