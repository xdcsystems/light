// SPDX-License-Identifier: MIT
// Unit tests for NightlySleepFsm (K-56 Task 1).

#include <array>
#include <cstddef>
#include <cstdint>

#include "check.hpp"
#include "core/nightly_sleep_fsm.hpp"
#include "suites.hpp"

namespace
{

using light_ai::kNightlyFsmLogCapacity;
using light_ai::NightlyCommitOutcome;
using light_ai::NightlyEvent;
using light_ai::NightlySleepFsm;
using light_ai::NightlySleepPhase;
using light_ai::NightlyWakeAction;
using light_ai::NightlyWakeResult;

bool advance_to( NightlySleepFsm& fsm, NightlySleepPhase target ) noexcept
{
    if ( !fsm.start_cycle() )
        return false;
    const std::array<NightlySleepPhase, 9> seq = {
        NightlySleepPhase::kS1NremRem,
        NightlySleepPhase::kS2EwcFisher,
        NightlySleepPhase::kS2_5HomeoRecal,
        NightlySleepPhase::kS3FpredRetrain,
        NightlySleepPhase::kS4Gates,
        NightlySleepPhase::kS5AtomicCommit,
        NightlySleepPhase::kS6WalVacuum,
        NightlySleepPhase::kS7SelfCheck,
        NightlySleepPhase::kIdle,
    };
    if ( target == NightlySleepPhase::kS0Snapshot )
        return true;
    for ( const NightlySleepPhase phase : seq )
    {
        if ( !fsm.transition_to( phase ) )
            return false;
        if ( phase == target )
            return true;
    }
    return false;
}

void check_full_cycle_and_skip_reject( TestRun& t )
{
    NightlySleepFsm fsm;
    CHECK( t, !fsm.transition_to( NightlySleepPhase::kS1NremRem ) );
    CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
    CHECK( t, advance_to( fsm, NightlySleepPhase::kS1NremRem ) );

    // Reject illegal jump S1 -> S5 without mutating phase.
    CHECK( t, !fsm.transition_to( NightlySleepPhase::kS5AtomicCommit ) );
    CHECK( t, fsm.phase() == NightlySleepPhase::kS1NremRem );

    NightlySleepFsm full;
    CHECK( t, advance_to( full, NightlySleepPhase::kIdle ) );
    CHECK( t, full.phase() == NightlySleepPhase::kIdle );
    CHECK( t, full.new_pair_active() );
    CHECK( t, !full.commit_aborted() );
    CHECK( t, !full.active_pair_kept_previous() );
    CHECK_EQ( t, full.log_count(), 10u );
}

void check_kws_wake_suspend_and_resume( TestRun& t )
{
    const std::array<NightlySleepPhase, 3> suspend_phases = {
        NightlySleepPhase::kS1NremRem,
        NightlySleepPhase::kS2EwcFisher,
        NightlySleepPhase::kS2_5HomeoRecal,
    };
    for ( const NightlySleepPhase phase : suspend_phases )
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, phase ) );
        const NightlyWakeResult w = fsm.on_kws_wake();
        CHECK( t, w.action == NightlyWakeAction::kSuspendAtTick );
        CHECK( t, fsm.phase() == NightlySleepPhase::kSuspended );
        CHECK( t, fsm.resume_phase() == phase );
        CHECK( t, fsm.resume_after_wake() );
        CHECK( t, fsm.phase() == phase );
    }
}

void check_kws_wake_abort_defer_and_maintenance( TestRun& t )
{
    // S3 wake -> abort rollback, keep previous pair.
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, NightlySleepPhase::kS3FpredRetrain ) );
        const NightlyWakeResult w = fsm.on_kws_wake();
        CHECK( t, w.action == NightlyWakeAction::kAbortRollback );
        CHECK( t, w.commit_aborted );
        CHECK( t, w.active_pair_kept_previous );
        CHECK( t, fsm.phase() == NightlySleepPhase::kAbortedRollback );
    }
    // S5 wake -> defer until atomic commit finishes.
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, NightlySleepPhase::kS5AtomicCommit ) );
        const NightlyWakeResult w = fsm.on_kws_wake();
        CHECK( t, w.action == NightlyWakeAction::kDeferWakeUntilCommitDone );
        CHECK( t, w.wake_deferred );
        CHECK( t, fsm.phase() == NightlySleepPhase::kS5AtomicCommit );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS6WalVacuum ) );
        CHECK( t, fsm.new_pair_active() );
    }
    // S6 and S7 wake -> defer maintenance to idle, new pair stays committed.
    const std::array<NightlySleepPhase, 2> maint_phases = {
        NightlySleepPhase::kS6WalVacuum,
        NightlySleepPhase::kS7SelfCheck,
    };
    for ( const NightlySleepPhase phase : maint_phases )
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, phase ) );
        const NightlyWakeResult w = fsm.on_kws_wake();
        CHECK( t, w.action == NightlyWakeAction::kDeferMaintenanceToIdle );
        CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
        CHECK( t, fsm.new_pair_active() );
        CHECK( t, fsm.maintenance_deferred() );
    }
}

void check_s3_and_s4_failure_rollback( TestRun& t )
{
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, NightlySleepPhase::kS3FpredRetrain ) );
        const NightlyCommitOutcome out = fsm.on_s3_fpred_rejected();
        CHECK( t, out.commit_aborted );
        CHECK( t, out.active_pair_kept_previous );
        CHECK( t, !out.new_pair_active );
        CHECK( t, fsm.phase() == NightlySleepPhase::kAbortedRollback );
    }
    {
        NightlySleepFsm fsm;
        CHECK( t, advance_to( fsm, NightlySleepPhase::kS4Gates ) );
        const NightlyCommitOutcome out = fsm.on_s4_gate_failed();
        CHECK( t, out.commit_aborted );
        CHECK( t, out.active_pair_kept_previous );
        CHECK( t, !out.new_pair_active );
        CHECK( t, fsm.phase() == NightlySleepPhase::kAbortedRollback );
    }
}

void check_recover_from_kill9_all_phases( TestRun& t )
{
    const std::array<NightlySleepPhase, 6> pre_s5 = {
        NightlySleepPhase::kS0Snapshot,
        NightlySleepPhase::kS1NremRem,
        NightlySleepPhase::kS2EwcFisher,
        NightlySleepPhase::kS2_5HomeoRecal,
        NightlySleepPhase::kS3FpredRetrain,
        NightlySleepPhase::kS4Gates,
    };
    for ( const NightlySleepPhase phase : pre_s5 )
    {
        NightlySleepFsm fsm;
        const NightlyCommitOutcome out = fsm.recover_from_kill9( phase, true );
        CHECK( t, out.commit_aborted );
        CHECK( t, out.active_pair_kept_previous );
        CHECK( t, !out.new_pair_active );
        CHECK( t, out.target_phase == NightlySleepPhase::kAbortedRollback );
    }
    // S5 crash with invalid token -> rollback to previous pair.
    {
        NightlySleepFsm fsm;
        const NightlyCommitOutcome out = fsm.recover_from_kill9( NightlySleepPhase::kS5AtomicCommit, false );
        CHECK( t, out.commit_aborted );
        CHECK( t, out.active_pair_kept_previous );
        CHECK( t, !out.new_pair_active );
        CHECK( t, out.target_phase == NightlySleepPhase::kAbortedRollback );
    }
    // S5 crash with valid token -> new pair active + defer S6/S7.
    {
        NightlySleepFsm fsm;
        const NightlyCommitOutcome out = fsm.recover_from_kill9( NightlySleepPhase::kS5AtomicCommit, true );
        CHECK( t, !out.commit_aborted );
        CHECK( t, !out.active_pair_kept_previous );
        CHECK( t, out.new_pair_active );
        CHECK( t, out.maintenance_deferred );
        CHECK( t, out.wal_recoverable );
        CHECK( t, out.target_phase == NightlySleepPhase::kIdle );
    }
    // S6 and S7 crash -> new pair preserved, WAL recoverable.
    const std::array<NightlySleepPhase, 2> post_s5 = {
        NightlySleepPhase::kS6WalVacuum,
        NightlySleepPhase::kS7SelfCheck,
    };
    for ( const NightlySleepPhase phase : post_s5 )
    {
        NightlySleepFsm fsm;
        const NightlyCommitOutcome out = fsm.recover_from_kill9( phase, false );
        CHECK( t, !out.commit_aborted );
        CHECK( t, out.new_pair_active );
        CHECK( t, out.wal_recoverable );
        CHECK( t, out.target_phase == NightlySleepPhase::kIdle );
    }
}

void check_log_ring_wraparound( TestRun& t )
{
    NightlySleepFsm fsm;
    for ( std::size_t i = 0u; i < 8u; ++i )
    {
        CHECK( t, advance_to( fsm, NightlySleepPhase::kIdle ) );
    }
    CHECK_EQ( t, fsm.log_count(), kNightlyFsmLogCapacity );
    CHECK( t, fsm.log_entry( kNightlyFsmLogCapacity - 1u ).event == NightlyEvent::kAdvance );
}

void check_idle_transition_rejected_and_deferred_wake_cleared( TestRun& t )
{
    NightlySleepFsm fsm;
    // Initial kIdle must reject transition_to(kS0Snapshot); only start_cycle() may start a cycle.
    CHECK( t, !fsm.transition_to( NightlySleepPhase::kS0Snapshot ) );
    CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
    CHECK( t, fsm.log_entry( fsm.log_count() - 1u ).event == NightlyEvent::kRejectSkip );

    // Complete a full cycle with a deferred S5 wake, then verify transition_to(kS0Snapshot) from kIdle is rejected.
    CHECK( t, fsm.start_cycle() );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS1NremRem ) );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS2EwcFisher ) );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS2_5HomeoRecal ) );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS3FpredRetrain ) );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS4Gates ) );
    CHECK( t, fsm.transition_to( NightlySleepPhase::kS5AtomicCommit ) );
    const NightlyWakeResult w5 = fsm.on_kws_wake();
    CHECK( t, w5.action == NightlyWakeAction::kDeferWakeUntilCommitDone );
    CHECK( t, fsm.wake_deferred() );

    CHECK( t, fsm.transition_to( NightlySleepPhase::kS6WalVacuum ) );
    const NightlyWakeResult w6 = fsm.on_kws_wake();
    CHECK( t, w6.action == NightlyWakeAction::kDeferMaintenanceToIdle );
    CHECK( t, !w6.wake_deferred );
    CHECK( t, !fsm.wake_deferred() );
    CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
    CHECK( t, fsm.new_pair_active() );

    CHECK( t, !fsm.transition_to( NightlySleepPhase::kS0Snapshot ) );
    CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
    CHECK( t, fsm.start_cycle() );
    CHECK( t, !fsm.new_pair_active() );
    CHECK( t, fsm.active_pair_kept_previous() );
}

void check_missing_wake_suspend_kill9_and_ring_boundaries( TestRun& t )
{
    // S0 wake -> kAbortCleanToIdle; no-op in kIdle
    {
        NightlySleepFsm fsm;
        CHECK( t, fsm.on_kws_wake().action == NightlyWakeAction::kNoOp );
        CHECK( t, !fsm.resume_after_wake() );
        CHECK( t, fsm.start_cycle() );
        const NightlyWakeResult w0 = fsm.on_kws_wake();
        CHECK( t, w0.action == NightlyWakeAction::kAbortCleanToIdle );
        CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
        CHECK( t, fsm.active_pair_kept_previous() );
    }

    // S1 suspend blocks transition_to/start_cycle, wake is NoOp, resume finishes S7 -> Idle
    {
        NightlySleepFsm fsm;
        CHECK( t, fsm.start_cycle() );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS1NremRem ) );
        CHECK( t, fsm.on_kws_wake().action == NightlyWakeAction::kSuspendAtTick );
        CHECK( t, !fsm.transition_to( NightlySleepPhase::kS2EwcFisher ) );
        CHECK( t, !fsm.start_cycle() );
        CHECK( t, fsm.on_kws_wake().action == NightlyWakeAction::kNoOp );
        CHECK( t, fsm.resume_after_wake() );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS2EwcFisher ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS2_5HomeoRecal ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS3FpredRetrain ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS4Gates ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS5AtomicCommit ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS6WalVacuum ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS7SelfCheck ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kIdle ) );
        CHECK( t, fsm.new_pair_active() );
    }

    // S4 wake rollback, wrong-phase S3/S4 reject log, reset_to_idle recovery, kill9 boundaries
    {
        NightlySleepFsm fsm;
        const std::size_t before = fsm.log_count();
        (void)fsm.on_s3_fpred_rejected();
        (void)fsm.on_s4_gate_failed();
        CHECK_EQ( t, fsm.log_count(), before + 2u );
        CHECK( t, fsm.log_entry( fsm.log_count() - 1u ).event == NightlyEvent::kRejectSkip );

        CHECK( t, fsm.start_cycle() );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS1NremRem ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS2EwcFisher ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS2_5HomeoRecal ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS3FpredRetrain ) );
        CHECK( t, fsm.transition_to( NightlySleepPhase::kS4Gates ) );
        const NightlyWakeResult w4 = fsm.on_kws_wake();
        CHECK( t, w4.action == NightlyWakeAction::kAbortRollback );
        CHECK( t, fsm.phase() == NightlySleepPhase::kAbortedRollback );
        CHECK( t, !fsm.start_cycle() );
        CHECK( t, !fsm.transition_to( NightlySleepPhase::kS5AtomicCommit ) );
        CHECK( t, fsm.on_kws_wake().action == NightlyWakeAction::kNoOp );

        fsm.reset_to_idle();
        CHECK( t, fsm.phase() == NightlySleepPhase::kIdle );
        CHECK( t, fsm.start_cycle() );

        const NightlyCommitOutcome ki = fsm.recover_from_kill9( NightlySleepPhase::kIdle, false );
        CHECK( t, ki.target_phase == NightlySleepPhase::kIdle );
        const NightlyCommitOutcome ks = fsm.recover_from_kill9( NightlySleepPhase::kSuspended, false );
        CHECK( t, ks.target_phase == NightlySleepPhase::kAbortedRollback );
        const NightlyCommitOutcome ka = fsm.recover_from_kill9( NightlySleepPhase::kAbortedRollback, true );
        CHECK( t, ka.target_phase == NightlySleepPhase::kAbortedRollback );
    }

    // Ring buffer wraparound oldest-entry & out-of-bounds verification
    {
        NightlySleepFsm fsm;
        for ( int c = 0; c < 8; ++c )
        {
            CHECK( t, fsm.start_cycle() );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS1NremRem ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS2EwcFisher ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS2_5HomeoRecal ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS3FpredRetrain ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS4Gates ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS5AtomicCommit ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS6WalVacuum ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kS7SelfCheck ) );
            CHECK( t, fsm.transition_to( NightlySleepPhase::kIdle ) );
        }
        // 8 cycles x 10 transitions = 80 -> oldest retained is transition index 16 (cycle 1, offset 6: S4 -> S5)
        CHECK_EQ( t, fsm.log_count(), kNightlyFsmLogCapacity );
        const light_ai::NightlyTransitionRecord oldest = fsm.log_entry( 0u );
        CHECK( t, oldest.from_phase == NightlySleepPhase::kS4Gates );
        CHECK( t, oldest.to_phase == NightlySleepPhase::kS5AtomicCommit );
        const light_ai::NightlyTransitionRecord oob = fsm.log_entry( kNightlyFsmLogCapacity );
        CHECK( t, oob.from_phase == NightlySleepPhase::kIdle );
        CHECK( t, oob.to_phase == NightlySleepPhase::kIdle );
    }
}

} // namespace

void test_nightly_sleep_fsm( TestRun& t )
{
    check_full_cycle_and_skip_reject( t );
    check_kws_wake_suspend_and_resume( t );
    check_kws_wake_abort_defer_and_maintenance( t );
    check_s3_and_s4_failure_rollback( t );
    check_recover_from_kill9_all_phases( t );
    check_log_ring_wraparound( t );
    check_idle_transition_rejected_and_deferred_wake_cleared( t );
    check_missing_wake_suspend_kill9_and_ring_boundaries( t );
}
