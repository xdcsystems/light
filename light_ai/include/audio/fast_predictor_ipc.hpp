// SPDX-License-Identifier: MIT
// include/audio/fast_predictor_ipc.hpp
// Wave 8 (PR-W8-01): Read-only --bio-shm-name freshness validator (3 s core heartbeat, 500 ms telemetry,
// core_epoch check) and <= 4 Hz FastPredictorFeedback sender with RPE clamp [-0.25, +0.25].
#pragma once

#include <cstdint>
#include <string_view>

#include "core/ipc_contracts.hpp"
#include "core/non_copyable.hpp"
#include "core/status.hpp"

namespace light_ai::audio
{

inline constexpr uint64_t kFastPredMaxCoreHeartbeatAgeNs = 3'000'000'000uLL;
inline constexpr uint64_t kFastPredMaxTelemAgeNs = 500'000'000uLL;
inline constexpr uint64_t kFastPredFeedbackMinIntervalNs = 250'000'000uLL;  // <= 4 Hz
inline constexpr float kFastPredRpeMin = -0.25f;
inline constexpr float kFastPredRpeMax = 0.25f;

inline constexpr uint32_t kFastPredVetoNone = 0u;
inline constexpr uint32_t kFastPredVetoShmUnmapped = 1u << 0u;
inline constexpr uint32_t kFastPredVetoInvalidAbi = 1u << 1u;
inline constexpr uint32_t kFastPredVetoEpochMismatch = 1u << 2u;
inline constexpr uint32_t kFastPredVetoCoreHeartbeatStale = 1u << 3u;
inline constexpr uint32_t kFastPredVetoTelemStale = 1u << 4u;
inline constexpr uint32_t kFastPredVetoBioPhaseDisallowed = 1u << 5u;
inline constexpr uint32_t kFastPredVetoBargeInOrVocos = 1u << 6u;

struct BioShmFreshnessInput
{
    uint64_t now_mono_ns = 0uLL;
    uint32_t expected_core_epoch = 0u;
    uint32_t observed_core_epoch = 0u;
    uint64_t core_heartbeat_ns = 0uLL;
    ipc::TelemetrySnapshotShm snapshot {};
    bool snapshot_valid = false;
};

struct BioShmFreshnessResult
{
    uint32_t veto_mask = kFastPredVetoShmUnmapped;
    uint64_t core_heartbeat_age_ns = 0uLL;
    uint64_t telem_age_ns = 0uLL;
    bool allowed = false;
};

// Pure fail-closed freshness evaluator for --bio-shm-name + SharedControlBlock CL2.
// Any ABI mismatch, core_epoch mismatch, heartbeat > 3 s, telemetry > 500 ms, disallowed/unknown
// bio_phase, or clock underflow sets veto bits.
BioShmFreshnessResult evaluate_bio_shm_freshness( const BioShmFreshnessInput& in ) noexcept;

// Clamps raw RPE strictly to [-0.25, +0.25]. Non-finite inputs fail-closed to 0.0f.
float clamp_fast_predictor_rpe( float raw_rpe ) noexcept;

// Strict O_RDONLY + PROT_READ POSIX SHM mapper for --bio-shm-name (TelemetrySnapshotShm).
class BioShmRoValidator : private NonMovable<BioShmRoValidator>
{
public:
    BioShmRoValidator() noexcept = default;
    ~BioShmRoValidator();

    // Attaches strictly O_RDONLY + PROT_READ without O_CREAT. Zero-heap; validates POSIX name, S_ISREG, and size.
    Status attach( std::string_view shm_name ) noexcept;
    void detach() noexcept;
    bool is_attached() const noexcept { return map_ptr_ != nullptr; }

    // Reads TelemetrySnapshotShm via seqlock_read and core_heartbeat_ns inside a double core_epoch bracket.
    // Fails closed (allowed=false, veto_mask!=0) on unmapped SHM, torn seqlock, stale heartbeat/telem, or epoch mismatch.
    BioShmFreshnessResult validate( uint64_t now_mono_ns,
                                    uint32_t expected_core_epoch,
                                    const ipc::SharedControlBlock* ctrl,
                                    ipc::TelemetrySnapshotShm* out_snapshot = nullptr ) const noexcept;

private:
    void* map_ptr_ = nullptr;
};

// Zero-heap <= 4 Hz rate-limited FastPredictorFeedback emitter for voice_to_core MPMC ring.
// Thread safety: single-owner / single-thread only (counters and timestamps are non-atomic).
class FastPredictorFeedbackSender
{
public:
    FastPredictorFeedbackSender() noexcept = default;

    void reset() noexcept;

    // Attempts to clamp RPE (forced to 0.0f when veto_mask != 0) and push FastPredictorFeedback into
    // voice_to_core if >= 250 ms elapsed since last emit.
    // Returns Errc::Invalid when now_mono_ns == 0; Errc::Busy when rate-limited; Errc::NoMemory when ring is full.
    Status try_send( ipc::MpmcRing256<64>& voice_to_core,
                     uint64_t now_mono_ns,
                     float raw_rpe,
                     uint16_t pred_class,
                     uint16_t trust_q16,
                     uint32_t veto_mask,
                     uint32_t latency_us,
                     ipc::FastPredictorFeedback* out_sent = nullptr ) noexcept;

    uint64_t sent_count() const noexcept { return sent_count_; }
    uint64_t rate_limited_count() const noexcept { return rate_limited_count_; }
    uint64_t last_emit_mono_ns() const noexcept { return last_emit_mono_ns_; }

private:
    uint64_t last_emit_mono_ns_ = 0uLL;
    bool has_emitted_ = false;
    uint64_t sent_count_ = 0uLL;
    uint64_t rate_limited_count_ = 0uLL;
};

}  // namespace light_ai::audio
