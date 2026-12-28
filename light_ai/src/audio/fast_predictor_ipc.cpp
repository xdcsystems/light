// SPDX-License-Identifier: MIT
// src/audio/fast_predictor_ipc.cpp
// Wave 8 (PR-W8-01): Read-only --bio-shm-name freshness validator and <= 4 Hz FastPredictorFeedback sender.

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "audio/fast_predictor_ipc.hpp"
#include "platform/unique_fd.hpp"
#include "sys/core_ipc_shm.hpp"

namespace light_ai::audio
{

namespace
{

bool is_allowed_bio_phase( const uint8_t phase ) noexcept
{
    switch ( phase )
    {
        case static_cast<uint8_t>( ipc::BioPhase::Awake ):
        case static_cast<uint8_t>( ipc::BioPhase::QuietWatch ):
        case static_cast<uint8_t>( ipc::BioPhase::WakeOnDemand ):
            return true;
        default:
            return false;
    }
}

}  // namespace

BioShmFreshnessResult evaluate_bio_shm_freshness( const BioShmFreshnessInput& in ) noexcept
{
    BioShmFreshnessResult out {};
    out.veto_mask = kFastPredVetoNone;

    if ( !in.snapshot_valid )
    {
        out.veto_mask = kFastPredVetoShmUnmapped;
        out.allowed = false;
        return out;
    }

    if ( in.snapshot.abi_magic != ipc::kTelemetryMagic || in.snapshot.abi_version != ipc::kTelemetryAbiVersion )
        out.veto_mask |= kFastPredVetoInvalidAbi;

    if ( in.expected_core_epoch == 0u || in.observed_core_epoch == 0u ||
         in.expected_core_epoch != in.observed_core_epoch )
    {
        out.veto_mask |= kFastPredVetoEpochMismatch;
    }

    if ( in.core_heartbeat_ns == 0uLL || in.now_mono_ns < in.core_heartbeat_ns )
    {
        out.veto_mask |= kFastPredVetoCoreHeartbeatStale;
    }
    if ( in.core_heartbeat_ns != 0uLL && in.now_mono_ns >= in.core_heartbeat_ns )
    {
        out.core_heartbeat_age_ns = in.now_mono_ns - in.core_heartbeat_ns;
        if ( out.core_heartbeat_age_ns > kFastPredMaxCoreHeartbeatAgeNs )
            out.veto_mask |= kFastPredVetoCoreHeartbeatStale;
    }

    if ( in.snapshot.ts_mono_ns == 0uLL || in.now_mono_ns < in.snapshot.ts_mono_ns )
    {
        out.veto_mask |= kFastPredVetoTelemStale;
    }
    if ( in.snapshot.ts_mono_ns != 0uLL && in.now_mono_ns >= in.snapshot.ts_mono_ns )
    {
        out.telem_age_ns = in.now_mono_ns - in.snapshot.ts_mono_ns;
        if ( out.telem_age_ns > kFastPredMaxTelemAgeNs )
            out.veto_mask |= kFastPredVetoTelemStale;
    }

    if ( !is_allowed_bio_phase( in.snapshot.bio_phase ) )
        out.veto_mask |= kFastPredVetoBioPhaseDisallowed;

    out.allowed = ( out.veto_mask == kFastPredVetoNone );
    return out;
}

float clamp_fast_predictor_rpe( const float raw_rpe ) noexcept
{
    if ( !std::isfinite( raw_rpe ) )
        return 0.0f;
    return std::clamp( raw_rpe, kFastPredRpeMin, kFastPredRpeMax );
}

BioShmRoValidator::~BioShmRoValidator()
{
    detach();
}

Status BioShmRoValidator::attach( const std::string_view shm_name ) noexcept
{
    detach();
    if ( !light_ai::sys::is_valid_posix_shm_name( shm_name ) )
        return make_status( Errc::Invalid, "invalid --bio-shm-name POSIX SHM name" );

    std::array<char, static_cast<std::size_t>( NAME_MAX ) + 2u> name_buf {};
    if ( shm_name.size() >= name_buf.size() )
        return make_status( Errc::Invalid, "--bio-shm-name exceeds POSIX NAME_MAX" );
    std::memcpy( name_buf.data(), shm_name.data(), shm_name.size() );
    name_buf[shm_name.size()] = '\0';

    const light_ai::platform::UniqueFd fd( ::shm_open( name_buf.data(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW, 0 ) );
    if ( !fd.valid() )
        return make_status( Errc::Absent, "cannot open --bio-shm-name read-only" );

    struct stat st {};
    if ( ::fstat( fd.get(), &st ) != 0 || !S_ISREG( st.st_mode ) )
        return make_status( Errc::Invalid, "--bio-shm-name is not a regular SHM segment" );
    if ( st.st_size < static_cast<off_t>( sizeof( ipc::TelemetrySnapshotShm ) ) )
        return make_status( Errc::Invalid, "--bio-shm-name segment smaller than TelemetrySnapshotShm" );

    void* const ptr = ::mmap( nullptr, sizeof( ipc::TelemetrySnapshotShm ), PROT_READ, MAP_SHARED, fd.get(), 0 );
    if ( ptr == reinterpret_cast<void*>( -1 ) || ptr == nullptr )
        return make_status( Errc::Failed, "mmap PROT_READ failed for --bio-shm-name" );

    map_ptr_ = ptr;
    return {};
}

void BioShmRoValidator::detach() noexcept
{
    if ( map_ptr_ != nullptr )
    {
        ::munmap( map_ptr_, sizeof( ipc::TelemetrySnapshotShm ) );
        map_ptr_ = nullptr;
    }
}

BioShmFreshnessResult BioShmRoValidator::validate( const uint64_t now_mono_ns,
                                                   const uint32_t expected_core_epoch,
                                                   const ipc::SharedControlBlock* const ctrl,
                                                   ipc::TelemetrySnapshotShm* const out_snapshot ) const noexcept
{
    BioShmFreshnessInput in {};
    in.now_mono_ns = now_mono_ns;
    in.expected_core_epoch = expected_core_epoch;

    if ( map_ptr_ == nullptr || ctrl == nullptr )
    {
        in.snapshot_valid = false;
        return evaluate_bio_shm_freshness( in );
    }

    const uint32_t epoch_before = ipc::atomic_load_acquire( ctrl->core_epoch );
    const auto* const box = static_cast<const ipc::SeqlockBox<ipc::TelemetrySnapshotShm>*>( map_ptr_ );
    ipc::TelemetrySnapshotShm snap {};
    if ( !ipc::seqlock_read( *box, snap ) )
    {
        // Torn/contended seqlock read fails closed with kFastPredVetoShmUnmapped.
        in.snapshot_valid = false;
        return evaluate_bio_shm_freshness( in );
    }

    in.core_heartbeat_ns = ipc::atomic_load_acquire( ctrl->core_heartbeat_ns );
    const uint32_t epoch_after = ipc::atomic_load_acquire( ctrl->core_epoch );
    in.observed_core_epoch = ( epoch_before == epoch_after ) ? epoch_after : 0u;
    in.snapshot = snap;
    in.snapshot_valid = true;

    const BioShmFreshnessResult res = evaluate_bio_shm_freshness( in );
    if ( out_snapshot != nullptr && res.allowed )
        *out_snapshot = snap;
    return res;
}

void FastPredictorFeedbackSender::reset() noexcept
{
    last_emit_mono_ns_ = 0uLL;
    has_emitted_ = false;
    sent_count_ = 0uLL;
    rate_limited_count_ = 0uLL;
}

Status FastPredictorFeedbackSender::try_send( ipc::MpmcRing256<64>& voice_to_core,
                                              const uint64_t now_mono_ns,
                                              const float raw_rpe,
                                              const uint16_t pred_class,
                                              const uint16_t trust_q16,
                                              const uint32_t veto_mask,
                                              const uint32_t latency_us,
                                              ipc::FastPredictorFeedback* const out_sent ) noexcept
{
    if ( now_mono_ns == 0uLL )
        return make_status( Errc::Invalid, "FastPredictorFeedback requires non-zero monotonic timestamp" );

    if ( has_emitted_ )
    {
        if ( now_mono_ns < last_emit_mono_ns_ ||
             ( now_mono_ns - last_emit_mono_ns_ ) < kFastPredFeedbackMinIntervalNs )
        {
            ++rate_limited_count_;
            return make_status( Errc::Busy, "FastPredictorFeedback rate-limited to <= 4 Hz" );
        }
    }

    ipc::FastPredictorFeedback msg {};
    msg.ts_mono_ns = now_mono_ns;
    msg.rpe_clamped = ( veto_mask == kFastPredVetoNone ) ? clamp_fast_predictor_rpe( raw_rpe ) : 0.0f;
    msg.pred_class = pred_class;
    msg.trust_q16 = trust_q16;
    msg.veto_mask = veto_mask;
    msg.latency_us = latency_us;

    if ( !ipc::ring_try_push( voice_to_core, static_cast<uint16_t>( ipc::VoiceToCoreType::FastPredictorFeedback ), msg ) )
        return make_status( Errc::NoMemory, "voice_to_core ring is full" );

    last_emit_mono_ns_ = now_mono_ns;
    has_emitted_ = true;
    ++sent_count_;
    if ( out_sent != nullptr )
        *out_sent = msg;
    return {};
}

}  // namespace light_ai::audio
