// SPDX-License-Identifier: MIT
// SDK-free core/ deterministic nightly sleep FSM (S0..S7) with KWS wake
// handling, atomic S5 barrier, S3/S4 rollback, and kill-9 recovery (K-56 Task 1).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace light_ai
{

inline constexpr std::size_t kNightlyFsmLogCapacity = 64u;
inline constexpr uint8_t kNightlyFlagReject = 0x01u;
inline constexpr uint8_t kNightlyFlagCommitAborted = 0x02u;
inline constexpr uint8_t kNightlyFlagKeptPrevious = 0x04u;
inline constexpr uint8_t kNightlyFlagWakeDeferred = 0x08u;

enum class NightlySleepPhase : uint8_t
{
    kIdle = 0u,
    kS0Snapshot = 1u,
    kS1NremRem = 2u,
    kS2EwcFisher = 3u,
    kS2_5HomeoRecal = 4u,
    kS3FpredRetrain = 5u,
    kS4Gates = 6u,
    kS5AtomicCommit = 7u,
    kS6WalVacuum = 8u,
    kS7SelfCheck = 9u,
    kSuspended = 10u,
    kAbortedRollback = 11u,
};

enum class NightlyWakeAction : uint8_t
{
    kNoOp = 0u,
    kAbortCleanToIdle = 1u,
    kSuspendAtTick = 2u,
    kAbortRollback = 3u,
    kDeferWakeUntilCommitDone = 4u,
    kDeferMaintenanceToIdle = 5u,
};

enum class NightlyEvent : uint8_t
{
    kStartCycle = 0u,
    kAdvance = 1u,
    kRejectSkip = 2u,
    kKwsWake = 3u,
    kResumeAfterWake = 4u,
    kS3FpredRejected = 5u,
    kS4GateFailed = 6u,
    kRecoverKill9 = 7u,
    kResetToIdle = 8u,
};

struct NightlyTransitionRecord
{
    NightlySleepPhase from_phase = NightlySleepPhase::kIdle;
    NightlySleepPhase to_phase = NightlySleepPhase::kIdle;
    NightlyEvent event = NightlyEvent::kStartCycle;
    uint8_t flags = 0u;
};

struct NightlyWakeResult
{
    NightlyWakeAction action = NightlyWakeAction::kNoOp;
    NightlySleepPhase phase = NightlySleepPhase::kIdle;
    bool commit_aborted = false;
    bool active_pair_kept_previous = true;
    bool wake_deferred = false;
};

struct NightlyCommitOutcome
{
    NightlySleepPhase target_phase = NightlySleepPhase::kIdle;
    bool commit_aborted = false;
    bool active_pair_kept_previous = true;
    bool new_pair_active = false;
    bool maintenance_deferred = false;
    bool wal_recoverable = false;
};

inline NightlySleepPhase next_sequential_phase( NightlySleepPhase phase ) noexcept
{
    switch ( phase )
    {
        case NightlySleepPhase::kIdle:
            return NightlySleepPhase::kS0Snapshot;
        case NightlySleepPhase::kS0Snapshot:
            return NightlySleepPhase::kS1NremRem;
        case NightlySleepPhase::kS1NremRem:
            return NightlySleepPhase::kS2EwcFisher;
        case NightlySleepPhase::kS2EwcFisher:
            return NightlySleepPhase::kS2_5HomeoRecal;
        case NightlySleepPhase::kS2_5HomeoRecal:
            return NightlySleepPhase::kS3FpredRetrain;
        case NightlySleepPhase::kS3FpredRetrain:
            return NightlySleepPhase::kS4Gates;
        case NightlySleepPhase::kS4Gates:
            return NightlySleepPhase::kS5AtomicCommit;
        case NightlySleepPhase::kS5AtomicCommit:
            return NightlySleepPhase::kS6WalVacuum;
        case NightlySleepPhase::kS6WalVacuum:
            return NightlySleepPhase::kS7SelfCheck;
        case NightlySleepPhase::kS7SelfCheck:
            return NightlySleepPhase::kIdle;
        case NightlySleepPhase::kSuspended:
            return NightlySleepPhase::kSuspended;
        case NightlySleepPhase::kAbortedRollback:
            return NightlySleepPhase::kAbortedRollback;
    }
    return NightlySleepPhase::kIdle;
}

inline bool is_suspendable_phase( NightlySleepPhase phase ) noexcept
{
    switch ( phase )
    {
        case NightlySleepPhase::kS1NremRem:
        case NightlySleepPhase::kS2EwcFisher:
        case NightlySleepPhase::kS2_5HomeoRecal:
            return true;
        case NightlySleepPhase::kIdle:
        case NightlySleepPhase::kS0Snapshot:
        case NightlySleepPhase::kS3FpredRetrain:
        case NightlySleepPhase::kS4Gates:
        case NightlySleepPhase::kS5AtomicCommit:
        case NightlySleepPhase::kS6WalVacuum:
        case NightlySleepPhase::kS7SelfCheck:
        case NightlySleepPhase::kSuspended:
        case NightlySleepPhase::kAbortedRollback:
            return false;
    }
    return false;
}

class NightlySleepFsm
{
public:
    NightlySleepFsm() noexcept = default;

    bool start_cycle() noexcept
    {
        if ( phase_ != NightlySleepPhase::kIdle )
        {
            record_transition( phase_, phase_, NightlyEvent::kRejectSkip, kNightlyFlagReject );
            return false;
        }
        commit_aborted_ = false;
        active_pair_kept_previous_ = true;
        new_pair_active_ = false;
        wake_deferred_ = false;
        maintenance_deferred_ = false;
        resume_phase_ = NightlySleepPhase::kIdle;
        phase_ = NightlySleepPhase::kS0Snapshot;
        record_transition( NightlySleepPhase::kIdle, phase_, NightlyEvent::kStartCycle, 0x00u );
        return true;
    }

    bool transition_to( NightlySleepPhase target ) noexcept
    {
        const bool blocked = ( phase_ == NightlySleepPhase::kIdle ) ||
                             ( phase_ == NightlySleepPhase::kSuspended ) ||
                             ( phase_ == NightlySleepPhase::kAbortedRollback );
        const NightlySleepPhase expected = next_sequential_phase( phase_ );
        if ( blocked || target != expected )
        {
            record_transition( phase_, target, NightlyEvent::kRejectSkip, kNightlyFlagReject );
            return false;
        }
        const NightlySleepPhase prev = phase_;
        phase_ = target;
        if ( prev == NightlySleepPhase::kS5AtomicCommit && target == NightlySleepPhase::kS6WalVacuum )
        {
            new_pair_active_ = true;
            active_pair_kept_previous_ = false;
            commit_aborted_ = false;
        }
        record_transition( prev, target, NightlyEvent::kAdvance, current_flags() );
        return true;
    }

    NightlyWakeResult on_kws_wake() noexcept
    {
        const NightlySleepPhase prev = phase_;
        switch ( phase_ )
        {
            case NightlySleepPhase::kIdle:
            case NightlySleepPhase::kSuspended:
            case NightlySleepPhase::kAbortedRollback:
                return make_wake_result( NightlyWakeAction::kNoOp );
            case NightlySleepPhase::kS0Snapshot:
                phase_ = NightlySleepPhase::kIdle;
                active_pair_kept_previous_ = true;
                record_transition( prev, phase_, NightlyEvent::kKwsWake, current_flags() );
                return make_wake_result( NightlyWakeAction::kAbortCleanToIdle );
            case NightlySleepPhase::kS1NremRem:
            case NightlySleepPhase::kS2EwcFisher:
            case NightlySleepPhase::kS2_5HomeoRecal:
                resume_phase_ = phase_;
                phase_ = NightlySleepPhase::kSuspended;
                record_transition( prev, phase_, NightlyEvent::kKwsWake, current_flags() );
                return make_wake_result( NightlyWakeAction::kSuspendAtTick );
            case NightlySleepPhase::kS3FpredRetrain:
            case NightlySleepPhase::kS4Gates:
                commit_aborted_ = true;
                active_pair_kept_previous_ = true;
                new_pair_active_ = false;
                phase_ = NightlySleepPhase::kAbortedRollback;
                record_transition( prev, phase_, NightlyEvent::kKwsWake, current_flags() );
                return make_wake_result( NightlyWakeAction::kAbortRollback );
            case NightlySleepPhase::kS5AtomicCommit:
                wake_deferred_ = true;
                record_transition( prev, phase_, NightlyEvent::kKwsWake, current_flags() );
                return make_wake_result( NightlyWakeAction::kDeferWakeUntilCommitDone );
            case NightlySleepPhase::kS6WalVacuum:
            case NightlySleepPhase::kS7SelfCheck:
                maintenance_deferred_ = true;
                wake_deferred_ = false;
                phase_ = NightlySleepPhase::kIdle;
                record_transition( prev, phase_, NightlyEvent::kKwsWake, current_flags() );
                return make_wake_result( NightlyWakeAction::kDeferMaintenanceToIdle );
        }
        return make_wake_result( NightlyWakeAction::kNoOp );
    }

    bool resume_after_wake() noexcept
    {
        if ( phase_ != NightlySleepPhase::kSuspended || !is_suspendable_phase( resume_phase_ ) )
        {
            record_transition( phase_, phase_, NightlyEvent::kRejectSkip, kNightlyFlagReject );
            return false;
        }
        const NightlySleepPhase target = resume_phase_;
        resume_phase_ = NightlySleepPhase::kIdle;
        phase_ = target;
        record_transition( NightlySleepPhase::kSuspended, phase_, NightlyEvent::kResumeAfterWake, current_flags() );
        return true;
    }

    NightlyCommitOutcome on_s3_fpred_rejected() noexcept
    {
        if ( phase_ != NightlySleepPhase::kS3FpredRetrain )
        {
            record_transition( phase_, phase_, NightlyEvent::kRejectSkip, kNightlyFlagReject );
            return current_outcome( false );
        }
        const NightlySleepPhase prev = phase_;
        commit_aborted_ = true;
        active_pair_kept_previous_ = true;
        new_pair_active_ = false;
        phase_ = NightlySleepPhase::kAbortedRollback;
        record_transition( prev, phase_, NightlyEvent::kS3FpredRejected, current_flags() );
        return current_outcome( false );
    }

    NightlyCommitOutcome on_s4_gate_failed() noexcept
    {
        if ( phase_ != NightlySleepPhase::kS4Gates )
        {
            record_transition( phase_, phase_, NightlyEvent::kRejectSkip, kNightlyFlagReject );
            return current_outcome( false );
        }
        const NightlySleepPhase prev = phase_;
        commit_aborted_ = true;
        active_pair_kept_previous_ = true;
        new_pair_active_ = false;
        phase_ = NightlySleepPhase::kAbortedRollback;
        record_transition( prev, phase_, NightlyEvent::kS4GateFailed, current_flags() );
        return current_outcome( false );
    }

    NightlyCommitOutcome recover_from_kill9( NightlySleepPhase phase_before_crash, bool new_pair_token_valid ) noexcept
    {
        NightlyCommitOutcome out {};
        switch ( phase_before_crash )
        {
            case NightlySleepPhase::kIdle:
                out.target_phase = NightlySleepPhase::kIdle;
                out.active_pair_kept_previous = true;
                break;
            case NightlySleepPhase::kS0Snapshot:
            case NightlySleepPhase::kS1NremRem:
            case NightlySleepPhase::kS2EwcFisher:
            case NightlySleepPhase::kS2_5HomeoRecal:
            case NightlySleepPhase::kS3FpredRetrain:
            case NightlySleepPhase::kS4Gates:
            case NightlySleepPhase::kSuspended:
            case NightlySleepPhase::kAbortedRollback:
                out.target_phase = NightlySleepPhase::kAbortedRollback;
                out.commit_aborted = true;
                out.active_pair_kept_previous = true;
                out.new_pair_active = false;
                out.wal_recoverable = false;
                break;
            case NightlySleepPhase::kS5AtomicCommit:
                out = recover_s5_barrier( new_pair_token_valid );
                break;
            case NightlySleepPhase::kS6WalVacuum:
            case NightlySleepPhase::kS7SelfCheck:
                out.target_phase = NightlySleepPhase::kIdle;
                out.commit_aborted = false;
                out.active_pair_kept_previous = false;
                out.new_pair_active = true;
                out.maintenance_deferred = true;
                out.wal_recoverable = true;
                break;
        }
        phase_ = out.target_phase;
        commit_aborted_ = out.commit_aborted;
        active_pair_kept_previous_ = out.active_pair_kept_previous;
        new_pair_active_ = out.new_pair_active;
        maintenance_deferred_ = out.maintenance_deferred;
        resume_phase_ = NightlySleepPhase::kIdle;
        wake_deferred_ = false;
        record_transition( phase_before_crash, phase_, NightlyEvent::kRecoverKill9, current_flags() );
        return out;
    }

    void reset_to_idle() noexcept
    {
        const NightlySleepPhase prev = phase_;
        phase_ = NightlySleepPhase::kIdle;
        resume_phase_ = NightlySleepPhase::kIdle;
        commit_aborted_ = false;
        active_pair_kept_previous_ = true;
        new_pair_active_ = false;
        wake_deferred_ = false;
        maintenance_deferred_ = false;
        record_transition( prev, phase_, NightlyEvent::kResetToIdle, 0x00u );
    }

    NightlySleepPhase phase() const noexcept { return phase_; }
    NightlySleepPhase resume_phase() const noexcept { return resume_phase_; }
    bool commit_aborted() const noexcept { return commit_aborted_; }
    bool active_pair_kept_previous() const noexcept { return active_pair_kept_previous_; }
    bool new_pair_active() const noexcept { return new_pair_active_; }
    bool wake_deferred() const noexcept { return wake_deferred_; }
    bool maintenance_deferred() const noexcept { return maintenance_deferred_; }
    std::size_t log_count() const noexcept { return log_count_; }

    NightlyTransitionRecord log_entry( std::size_t idx ) const noexcept
    {
        if ( idx >= log_count_ )
            return NightlyTransitionRecord {};
        const std::size_t oldest = ( log_count_ < kNightlyFsmLogCapacity ) ? 0u : log_head_;
        const std::size_t slot = ( oldest + idx ) % kNightlyFsmLogCapacity;
        return log_[slot];
    }

private:
    NightlyCommitOutcome recover_s5_barrier( bool new_pair_token_valid ) const noexcept
    {
        NightlyCommitOutcome out {};
        if ( new_pair_token_valid )
        {
            out.target_phase = NightlySleepPhase::kIdle;
            out.commit_aborted = false;
            out.active_pair_kept_previous = false;
            out.new_pair_active = true;
            out.maintenance_deferred = true;
            out.wal_recoverable = true;
            return out;
        }
        out.target_phase = NightlySleepPhase::kAbortedRollback;
        out.commit_aborted = true;
        out.active_pair_kept_previous = true;
        out.new_pair_active = false;
        out.maintenance_deferred = false;
        out.wal_recoverable = false;
        return out;
    }

    uint8_t current_flags() const noexcept
    {
        uint8_t f = 0u;
        if ( commit_aborted_ )
            f = static_cast<uint8_t>( f | kNightlyFlagCommitAborted );
        if ( active_pair_kept_previous_ )
            f = static_cast<uint8_t>( f | kNightlyFlagKeptPrevious );
        if ( wake_deferred_ )
            f = static_cast<uint8_t>( f | kNightlyFlagWakeDeferred );
        return f;
    }

    NightlyWakeResult make_wake_result( NightlyWakeAction action ) const noexcept
    {
        NightlyWakeResult res {};
        res.action = action;
        res.phase = phase_;
        res.commit_aborted = commit_aborted_;
        res.active_pair_kept_previous = active_pair_kept_previous_;
        res.wake_deferred = wake_deferred_;
        return res;
    }

    NightlyCommitOutcome current_outcome( bool wal_recoverable ) const noexcept
    {
        NightlyCommitOutcome out {};
        out.target_phase = phase_;
        out.commit_aborted = commit_aborted_;
        out.active_pair_kept_previous = active_pair_kept_previous_;
        out.new_pair_active = new_pair_active_;
        out.maintenance_deferred = maintenance_deferred_;
        out.wal_recoverable = wal_recoverable;
        return out;
    }

    void record_transition(
        NightlySleepPhase from_phase,
        NightlySleepPhase to_phase,
        NightlyEvent event,
        uint8_t flags ) noexcept
    {
        log_[log_head_] = NightlyTransitionRecord { from_phase, to_phase, event, flags };
        log_head_ = ( log_head_ + 1u ) % kNightlyFsmLogCapacity;
        if ( log_count_ < kNightlyFsmLogCapacity )
            ++log_count_;
    }

    NightlySleepPhase phase_ = NightlySleepPhase::kIdle;
    NightlySleepPhase resume_phase_ = NightlySleepPhase::kIdle;
    bool commit_aborted_ = false;
    bool active_pair_kept_previous_ = true;
    bool new_pair_active_ = false;
    bool wake_deferred_ = false;
    bool maintenance_deferred_ = false;
    std::array<NightlyTransitionRecord, kNightlyFsmLogCapacity> log_ {};
    std::size_t log_head_ = 0u;
    std::size_t log_count_ = 0u;
};

} // namespace light_ai
