// SPDX-License-Identifier: MIT
// tools/training_trial.hpp
// PR-TRAIN-00 Part 2: single-trial execution, readout decision, outcome-gated DA reward,
// deterministic integer-only label permutation, training modes, and session weight/drift guards.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "biocore/cpu_neon_fp64_backend.hpp"
#include "core/bit_cast.hpp"
#include "core/perf_clock.hpp"
#include "core/status.hpp"
#include "training/lesson_format.hpp"

namespace training
{
    inline constexpr double kDefaultFastTickDtMs = 0.05;
    inline constexpr double kHardSessionWeightDriftCap = 0.05;
    inline constexpr double kHardIonDriftCap = 1.0e-9;
    inline constexpr double kDefaultGovernorWindowBioSec = 0.1;
    inline constexpr double kMaxGovernorMaxHz = 1000.0;
    inline constexpr double kMaxGovernorZeroHzAbortSec = 10.0;
    inline constexpr double kMaxGovernorHighHzAbortSec = 5.0;
    inline constexpr double kMaxGovernorWindowBioSec = 1.0;
    inline constexpr uint32_t kWeightDriftCheckIntervalTrials = 20u;
    inline constexpr uint32_t kNonFatalInvariantIndicators = biocore::kInvDvDtStiff | biocore::kInvIonMinFloor;
    inline constexpr uint32_t kNoResponseClass = 0xFFFFFFFFu;
    inline constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037uLL;
    inline constexpr uint64_t kFnv1a64Prime = 1099511628211uLL;

    // Exit codes frozen by TZ 5.3 (T13, T14).
    inline constexpr int kTrialExitOk = 0;
    inline constexpr int kTrialExitError = 1;
    inline constexpr int kTrialExitSignalStop = 10;
    inline constexpr int kTrialExitLessonZeroWeightChange = 11;
    inline constexpr int kTrialExitSlowStdpCountMismatch = 13;
    inline constexpr int kTrialExitControlModeWeightChanged = 14;
    inline constexpr int kTrialExitWeightDriftExceeded = 15;
    inline constexpr int kTrialExitGovernorAbort = 16;
    inline constexpr int kTrialExitInvariantAbort = 17;
    inline constexpr int kTrialExitGuardAbort = 18;

    enum class TrialMode : uint8_t
    {
        Lesson = 0u,
        Shuffled = 1u,
        Zero = 2u,
        Gate0 = 3u,
        Eval = 4u,
    };

    enum class TrialResponseKind : uint8_t
    {
        NoResponse = 0u,
        Correct = 1u,
        Incorrect = 2u,
    };

    enum class TrialSessionStatus : uint8_t
    {
        Ok = 0u,
        InvalidInput = 1u,
        BackendError = 2u,
        SignalStop = 10u,
        LessonZeroWeightChange = 11u,
        SlowStdpCountMismatch = 13u,
        ControlModeWeightChanged = 14u,
        WeightDriftExceeded = 15u,
        GovernorZeroHzAbort = 16u,
        GovernorHighHzAbort = 17u,
        NanOrInvariantAbort = 18u,
        IonDriftAbort = 19u,
        AuditWriteFailed = 20u,
        HardAbort = 21u,
        GuardSafeHoldAbort = 22u,
    };

    struct ReadoutDecision
    {
        std::array<uint64_t, kMaxClasses> group_spikes{};
        uint32_t predicted_class = kNoResponseClass;
        uint64_t best_spikes = 0uLL;
        uint64_t second_spikes = 0uLL;
        uint64_t margin_observed = 0uLL;
        bool has_response = false;
    };

    struct TrialGovernorConfig
    {
        // Part 3 enables the governor explicitly from training INI.
        bool enabled = false;
        double max_hz = 80.0;
        double zero_hz_abort_sec = 0.5;
        double high_hz_abort_sec = 0.5;
        double window_bio_sec = kDefaultGovernorWindowBioSec;
    };

    // Per-trial bio-time silence/high-rate governor, separate from sys::BioRateMonitor (which owns 1 Hz
    // telemetry/guard windows). Defaults (100 ms, 0.5 s, 80 Hz) match BioRateMonitor; phase3a..7 INIs set
    // high_hz_abort_sec=5.0, so guard/BioRateMonitor (0.5 s) triggers earlier on sustained high rate if active.
    struct TrialGovernorState
    {
        double zero_hz_bio_sec = 0.0;
        double high_hz_bio_sec = 0.0;
        double last_rate_hz = 0.0;
        double win_bio_sec = 0.0;
        uint64_t win_spikes = 0uLL;
        bool win_has_stimulus = false;
        bool zero_hz_aborted = false;
        bool high_hz_aborted = false;
    };

    // Optional test-only step duration source (returns wall ms for step_idx).
    // When nullptr (production default), PerfClock::now() / ms_since() is used verbatim.
    using StepDurationMsFn = double ( * )( uint32_t step_idx, const void* ctx ) noexcept;

    struct TrialSessionConfig
    {
        TrialMode mode = TrialMode::Lesson;
        double dt_ms = kDefaultFastTickDtMs;
        double max_session_weight_drift = kHardSessionWeightDriftCap;
        uint32_t drift_check_interval_trials = kWeightDriftCheckIntervalTrials;
        TrialGovernorConfig governor{};
        StepDurationMsFn step_duration_ms_fn = nullptr;
        const void* step_duration_ms_ctx = nullptr;
    };

    struct TrialResult
    {
        uint32_t trial_index = 0u;
        uint32_t pattern_id = 0u;
        uint32_t target_class = 0u;
        ReadoutDecision decision{};
        TrialResponseKind response_kind = TrialResponseKind::NoResponse;
        float reward_da = 0.0f;
        uint64_t nonzero_rewards = 0uLL;
        uint64_t slow_stdp_passes = 0uLL;
        uint32_t steps_executed = 0u;
        uint32_t gate_open_steps = 0u;
        bool governor_aborted = false;
        bool governor_zero_hz = false;
        bool invariant_aborted = false;
        bool ion_drift_aborted = false;
        bool signal_stopped = false;
        bool guard_aborted = false;
        uint32_t guard_reason = 0u;
        uint64_t rewards_rejected = 0uLL;
        double max_ion_drift = 0.0;
        uint64_t max_w_hot_bytes = 0uLL;
        double rt_p99_jitter_ms = 0.0;
    };

    enum class TrialGuardAction : uint8_t
    {
        Continue = 0u,
        SignalStop = 1u,
        HoldAbort = 2u,
    };

    struct TrialStepTelemetry
    {
        double step_bio_ms = 0.0;
        double wall_step_ms = 0.0;
        double ion_drift_max = 0.0;
        float da_applied = 0.0f;
        uint32_t spike_count = 0u;
        uint32_t active_neurons = 0u;
        uint32_t trial_index = 0u;
        uint32_t step_index = 0u;
        uint32_t inv_flags = 0u;
        uint64_t w_hot_bytes = 0uLL;
        bool step_has_stim = false;
        bool reward_applied = false;
        bool reward_rejected = false;
    };

    // Plain function-pointer per-step hooks (no std::function); shared by signal stop and Part 4 guard/telemetry.
    using TrialStepStopFn = bool ( * )( const void* ctx ) noexcept;
    using TrialStepGuardFn = TrialGuardAction ( * )( void* ctx, uint32_t& out_reason ) noexcept;
    using TrialStepObserveFn = void ( * )( const TrialStepTelemetry& obs, void* ctx ) noexcept;
    using TrialPostStepFn = void ( * )( void* ctx ) noexcept;

    struct TrialStepHook
    {
        TrialStepStopFn should_stop = nullptr;
        const void* ctx = nullptr;
        TrialStepGuardFn pre_step_guard = nullptr;
        TrialStepObserveFn on_step = nullptr;
        void* mutable_ctx = nullptr;
        TrialPostStepFn on_post_step = nullptr;
    };

    // Plain function-pointer per-trial completion hook (e.g. per-trial audit write & disk flush).
    using TrialCompletedFn = Status ( * )( const TrialResult& tr, void* ctx );

    struct TrialAuditHook
    {
        TrialCompletedFn on_trial = nullptr;
        void* ctx = nullptr;
    };

    struct TrialSessionSummary
    {
        TrialSessionStatus outcome = TrialSessionStatus::Ok;
        int exit_code = kTrialExitOk;
        uint32_t trials_executed = 0u;
        uint32_t correct_count = 0u;
        uint32_t incorrect_count = 0u;
        uint32_t no_response_count = 0u;
        uint64_t nonzero_rewards = 0uLL;
        uint64_t rewards_rejected = 0uLL;
        uint64_t slow_stdp_passes = 0uLL;
        uint32_t guard_abort_reason = 0u;
        uint64_t w_curr_hash_before = 0uLL;
        uint64_t w_curr_hash_after = 0uLL;
        uint64_t w_late_hash_before = 0uLL;
        uint64_t w_late_hash_after = 0uLL;
        double max_abs_weight_drift = 0.0;
        double max_ion_drift = 0.0;
        uint32_t drift_checks_run = 0u;
        TrialGovernorState governor_state{};
        std::vector<TrialResult> trials;
    };

    struct TrialScratchBuffers
    {
        std::vector<uint16_t> bias_indices;
        std::vector<float> bias_currents;
        std::vector<uint16_t> stim_indices;
        std::vector<float> stim_currents;
        std::vector<double> step_lat_ms;
    };

    inline double compute_jitter_p99_minus_p50_inplace( std::vector<double>& samples ) noexcept
    {
        if ( samples.empty() )
        {
            return 0.0;
        }
        std::sort( samples.begin(), samples.end() );
        const std::size_t n = samples.size();
        const std::size_t i50 = ( ( n - 1u ) * 50u ) / 100u;
        const std::size_t i99 = ( ( n - 1u ) * 99u ) / 100u;
        return std::max( 0.0, samples[i99] - samples[i50] );
    }

    // Bit-exact FNV-1a 64-bit hash over IEEE-754 double (fp64) weights.
    // Distinct from TelemetrySnapshotShm::w_curr_fnv1a (fp32 hash in bio_rate_monitor.cpp); never cross-compared.
    inline uint64_t hash_weights_fnv1a( const double* data, const std::size_t count ) noexcept
    {
        uint64_t h = kFnv1a64OffsetBasis;
        if ( data == nullptr )
        {
            return h;
        }
        for ( std::size_t i = 0u; i < count; ++i )
        {
            const uint64_t bits = core::bit_cast<uint64_t>( data[i] );
            for ( uint32_t b = 0u; b < 8u; ++b )
            {
                const uint8_t byte = static_cast<uint8_t>( ( bits >> ( b * 8u ) ) & 0xFFuLL );
                h ^= static_cast<uint64_t>( byte );
                h *= kFnv1a64Prime;
            }
        }
        return h;
    }

    inline uint64_t hash_weights_fnv1a( const std::vector<double>& weights ) noexcept
    {
        return hash_weights_fnv1a( weights.empty() ? nullptr : weights.data(), weights.size() );
    }

    inline void snapshot_active_w_curr( const biocore::CpuNeonFp64Backend& backend, std::vector<double>& out )
    {
        const std::size_t n = backend.active_synapses();
        out.resize( n );
        for ( std::size_t s = 0u; s < n; ++s )
        {
            out[s] = backend.synapse_weight( s );
        }
    }

    inline bool double_vectors_bit_equal( const std::vector<double>& a, const std::vector<double>& b ) noexcept
    {
        if ( a.size() != b.size() )
        {
            return false;
        }
        for ( std::size_t i = 0u; i < a.size(); ++i )
        {
            if ( core::bit_cast<uint64_t>( a[i] ) != core::bit_cast<uint64_t>( b[i] ) )
            {
                return false;
            }
        }
        return true;
    }

    // Deterministic integer-only SplitMix64 step (Steele, Lea, Flood 2014).
    // Portable across ARM64 CoolPi and x86_64 host / Python (mask to 64 bits):
    //   state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    //   z = state
    //   z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    //   z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    //   return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    inline uint64_t splitmix64_next( uint64_t& state ) noexcept
    {
        state += 0x9E3779B97F4A7C15uLL;
        uint64_t z = state;
        z = ( z ^ ( z >> 30u ) ) * 0xBF58476D1CE4E5B9uLL;
        z = ( z ^ ( z >> 27u ) ) * 0x94D049BB133111EBuLL;
        return z ^ ( z >> 31u );
    }

    // Deterministic integer-only Fisher-Yates permutation of trial class labels from lesson seed.
    // Pattern order is preserved; only class_id labels are permuted across trials.
    // Exact host Python equivalent:
    //   labels = [t.class_id for t in lesson.trials]
    //   state = lesson.seed & 0xFFFFFFFFFFFFFFFF
    //   for i in range(len(labels) - 1, 0, -1):
    //       j = splitmix64_next(state) % (i + 1)
    //       labels[i], labels[j] = labels[j], labels[i]
    inline std::vector<uint32_t> build_shuffled_class_labels( const Lesson& lesson )
    {
        std::vector<uint32_t> labels;
        labels.reserve( lesson.trials.size() );
        for ( const LessonTrial& trial : lesson.trials )
        {
            labels.push_back( trial.class_id );
        }
        uint64_t state = lesson.header.seed;
        for ( std::size_t i = labels.size(); i > 1u; --i )
        {
            const std::size_t idx = i - 1u;
            const std::size_t swap_idx =
                static_cast<std::size_t>( splitmix64_next( state ) % static_cast<uint64_t>( idx + 1u ) );
            std::swap( labels[idx], labels[swap_idx] );
        }
        return labels;
    }

    inline ReadoutDecision evaluate_readout_response( const std::array<uint64_t, kMaxClasses>& group_spikes,
                                                      const uint32_t class_count,
                                                      const uint32_t margin_spikes ) noexcept
    {
        ReadoutDecision out{};
        out.group_spikes = group_spikes;
        if ( ( class_count < kMinClasses ) || ( class_count > kMaxClasses ) || ( margin_spikes == 0u ) )
        {
            return out;
        }
        uint32_t best_class = 0u;
        uint64_t best_spikes = group_spikes[0u];
        uint64_t second_spikes = 0uLL;
        for ( uint32_t c = 1u; c < class_count; ++c )
        {
            const uint64_t v = group_spikes[c];
            if ( v > best_spikes )
            {
                second_spikes = best_spikes;
                best_spikes = v;
                best_class = c;
                continue;
            }
            if ( v > second_spikes )
            {
                second_spikes = v;
            }
        }
        out.best_spikes = best_spikes;
        out.second_spikes = second_spikes;
        out.margin_observed = best_spikes - second_spikes;
        if ( out.margin_observed >= static_cast<uint64_t>( margin_spikes ) )
        {
            out.has_response = true;
            out.predicted_class = best_class;
        }
        return out;
    }

    inline TrialResponseKind classify_readout_decision( const ReadoutDecision& decision, const uint32_t target_class ) noexcept
    {
        if ( !decision.has_response )
        {
            return TrialResponseKind::NoResponse;
        }
        return ( decision.predicted_class == target_class ) ? TrialResponseKind::Correct : TrialResponseKind::Incorrect;
    }

    inline bool mode_allows_learning( const TrialMode mode ) noexcept
    {
        return ( mode == TrialMode::Lesson ) || ( mode == TrialMode::Shuffled );
    }

    inline bool mode_opens_da_gate( const TrialMode mode ) noexcept
    {
        return ( mode == TrialMode::Lesson ) || ( mode == TrialMode::Shuffled ) || ( mode == TrialMode::Zero );
    }

    inline bool mode_forbids_weight_change( const TrialMode mode ) noexcept
    {
        return ( mode == TrialMode::Zero ) || ( mode == TrialMode::Gate0 ) || ( mode == TrialMode::Eval );
    }

    // T8: all Phase 1 and Phase 2 CLI modes (lesson, shuffled, zero, gate0, eval) require aurora-guard.
    inline bool mode_requires_guard( const TrialMode mode ) noexcept
    {
        switch ( mode )
        {
            case TrialMode::Lesson:
            case TrialMode::Shuffled:
            case TrialMode::Zero:
            case TrialMode::Gate0:
            case TrialMode::Eval:
                return true;
        }
        return true;
    }

    inline float select_trial_reward_da( const TrialMode mode,
                                         const TrialResponseKind response_kind,
                                         const double da_abs ) noexcept
    {
        if ( !mode_allows_learning( mode ) )
        {
            return 0.0f;
        }
        if ( ( response_kind == TrialResponseKind::NoResponse ) || !std::isfinite( da_abs ) || ( da_abs <= 0.0 ) )
        {
            return 0.0f;
        }
        const double clamped = std::min( da_abs, biocore::kDaDeltaClampAbs );
        const double signed_da = ( response_kind == TrialResponseKind::Correct ) ? clamped : -clamped;
        return static_cast<float>( signed_da );
    }

    inline int check_slow_stdp_pass_parity( const uint64_t slow_stdp_passes, const uint64_t nonzero_rewards ) noexcept
    {
        return ( slow_stdp_passes == nonzero_rewards ) ? kTrialExitOk : kTrialExitSlowStdpCountMismatch;
    }

    inline double compute_max_abs_weight_drift( const biocore::CpuNeonFp64Backend& backend,
                                                const std::vector<double>& start_w_curr ) noexcept
    {
        const std::size_t n = std::min<std::size_t>( backend.active_synapses(), start_w_curr.size() );
        double max_drift = 0.0;
        for ( std::size_t s = 0u; s < n; ++s )
        {
            if ( !backend.synapse_active( s ) )
            {
                continue;
            }
            const double diff = std::fabs( backend.synapse_weight( s ) - start_w_curr[s] );
            if ( !std::isfinite( diff ) )
            {
                return std::numeric_limits<double>::infinity();
            }
            max_drift = std::max( max_drift, diff );
        }
        return max_drift;
    }

    namespace detail
    {
        inline Status validate_lesson_timing( const Lesson& lesson, const double dt_ms ) noexcept
        {
            if ( !std::isfinite( dt_ms ) || ( dt_ms <= 0.0 ) )
            {
                return make_status( Errc::Invalid, "training_trial: dt_ms must be finite and positive" );
            }
            const LessonHeader& h = lesson.header;
            const bool aligned = ( ( h.stim_ticks % kFusedK ) == 0u ) && ( ( h.resp_begin % kFusedK ) == 0u ) &&
                                 ( ( h.resp_end % kFusedK ) == 0u ) && ( ( h.trial_ticks % kFusedK ) == 0u );
            const bool bad_window = ( h.trial_ticks < kFusedK ) || ( h.stim_ticks < kFusedK ) ||
                                    ( h.resp_begin >= h.resp_end ) || ( h.resp_end >= h.trial_ticks ) ||
                                    ( ( h.trial_ticks - h.resp_end ) < kFusedK ) || ( h.stim_ticks > h.resp_end );
            if ( !aligned || bad_window )
            {
                return make_status( Errc::Invalid, "training_trial: invalid or unaligned trial timing" );
            }
            if ( ( lesson.num_classes < kMinClasses ) || ( lesson.num_classes > kMaxClasses ) ||
                 ( h.margin_spikes == 0u ) || ( h.da_abs_q16 > kMaxDaAbsQ16 ) )
            {
                return make_status( Errc::Invalid, "training_trial: invalid class_count, margin_spikes, or da_abs_q16" );
            }
            return {};
        }

        inline Status validate_lesson_neurons( const Lesson& lesson, const std::size_t n_neurons )
        {
            for ( const LessonBias& b : lesson.biases )
            {
                if ( static_cast<std::size_t>( b.neuron ) >= n_neurons )
                {
                    return make_status( Errc::Invalid, "training_trial: bias neuron exceeds backend active_neurons" );
                }
                if ( !std::isfinite( b.bias_na ) || !std::isfinite( static_cast<float>( b.bias_na ) ) )
                {
                    return make_status( Errc::Invalid, "training_trial: bias current is not finite" );
                }
            }
            std::vector<uint8_t> seen_readout( n_neurons, 0u );
            for ( uint32_t c = 0u; c < lesson.num_classes; ++c )
            {
                if ( lesson.readout_groups[c].empty() )
                {
                    return make_status( Errc::Invalid, "training_trial: empty readout group" );
                }
                for ( const uint32_t neuron : lesson.readout_groups[c] )
                {
                    const std::size_t idx = static_cast<std::size_t>( neuron );
                    if ( ( idx >= n_neurons ) || ( seen_readout[idx] != 0u ) )
                    {
                        return make_status( Errc::Invalid, "training_trial: readout neuron out of range or duplicate" );
                    }
                    seen_readout[idx] = 1u;
                }
            }
            return {};
        }

        inline Status validate_lesson_pattern_neurons( const Lesson& lesson, const std::size_t n_neurons ) noexcept
        {
            for ( const LessonPattern& pat : lesson.patterns )
            {
                for ( const LessonCurrent& cur : pat.currents )
                {
                    if ( static_cast<std::size_t>( cur.neuron ) >= n_neurons )
                    {
                        return make_status( Errc::Invalid,
                                            "training_trial: pattern neuron exceeds backend active_neurons" );
                    }
                    if ( !std::isfinite( cur.current_na ) || !std::isfinite( static_cast<float>( cur.current_na ) ) )
                    {
                        return make_status( Errc::Invalid, "training_trial: pattern current is not finite" );
                    }
                }
            }
            return {};
        }

        inline Status validate_lesson_trials( const Lesson& lesson ) noexcept
        {
            for ( const LessonTrial& lt : lesson.trials )
            {
                if ( lt.class_id >= lesson.num_classes )
                {
                    return make_status( Errc::Invalid, "training_trial: trial class_id out of range" );
                }
                if ( lesson.find_pattern( lt.pattern_id ) == nullptr )
                {
                    return make_status( Errc::Invalid, "training_trial: trial references unknown pattern_id" );
                }
            }
            return {};
        }

        inline Status validate_governor_config( const TrialGovernorConfig& gov ) noexcept
        {
            if ( !gov.enabled )
            {
                return {};
            }
            const bool all_finite = std::isfinite( gov.max_hz ) && std::isfinite( gov.zero_hz_abort_sec ) &&
                                    std::isfinite( gov.high_hz_abort_sec ) && std::isfinite( gov.window_bio_sec );
            if ( !all_finite )
            {
                return make_status( Errc::Invalid, "training_trial: governor config values must be finite" );
            }
            const bool abort_ok = ( gov.zero_hz_abort_sec > 0.0 ) &&
                                  ( gov.zero_hz_abort_sec <= kMaxGovernorZeroHzAbortSec ) &&
                                  ( gov.high_hz_abort_sec > 0.0 ) &&
                                  ( gov.high_hz_abort_sec <= kMaxGovernorHighHzAbortSec );
            const double min_abort_sec = std::min( gov.zero_hz_abort_sec, gov.high_hz_abort_sec );
            const bool window_ok = ( gov.window_bio_sec > 0.0 ) && ( gov.window_bio_sec <= kMaxGovernorWindowBioSec ) &&
                                   ( gov.window_bio_sec <= min_abort_sec );
            const bool hz_ok = ( gov.max_hz > 0.0 ) && ( gov.max_hz <= kMaxGovernorMaxHz );
            if ( !abort_ok || !window_ok || !hz_ok )
            {
                return make_status( Errc::Invalid, "training_trial: governor config out of valid bounds" );
            }
            return {};
        }

        inline Status validate_session_config( const TrialSessionConfig& cfg ) noexcept
        {
            const Status gov_st = validate_governor_config( cfg.governor );
            if ( !gov_st.ok() )
            {
                return gov_st;
            }
            if ( cfg.drift_check_interval_trials > kWeightDriftCheckIntervalTrials )
            {
                return make_status( Errc::Invalid, "training_trial: drift_check_interval_trials exceeds 20" );
            }
            return {};
        }

        inline void reserve_trial_scratch( const Lesson& lesson, TrialScratchBuffers& scratch )
        {
            std::size_t max_pat = 0u;
            for ( const LessonPattern& pat : lesson.patterns )
            {
                max_pat = std::max( max_pat, pat.currents.size() );
            }
            const std::size_t n_bias = lesson.biases.size();
            scratch.bias_indices.reserve( n_bias );
            scratch.bias_currents.reserve( n_bias );
            scratch.stim_indices.reserve( n_bias + max_pat );
            scratch.stim_currents.reserve( n_bias + max_pat );
            scratch.step_lat_ms.reserve( lesson.header.trial_ticks / kFusedK );
        }

        inline Status validate_lesson_for_backend( const Lesson& lesson,
                                                   const biocore::CpuNeonFp64Backend& backend,
                                                   const double dt_ms )
        {
            if ( !backend.initialized() )
            {
                return make_status( Errc::Invalid, "training_trial: backend is not initialized" );
            }
            const Status time_st = validate_lesson_timing( lesson, dt_ms );
            if ( !time_st.ok() )
            {
                return time_st;
            }
            const Status nst = validate_lesson_neurons( lesson, backend.active_neurons() );
            if ( !nst.ok() )
            {
                return nst;
            }
            const Status pst = validate_lesson_pattern_neurons( lesson, backend.active_neurons() );
            if ( !pst.ok() )
            {
                return pst;
            }
            return validate_lesson_trials( lesson );
        }

        inline Status prepare_trial_currents( const Lesson& lesson,
                                              const LessonPattern& pattern,
                                              const std::size_t active_neurons,
                                              TrialScratchBuffers& scratch )
        {
            scratch.bias_indices.clear();
            scratch.bias_currents.clear();
            scratch.stim_indices.clear();
            scratch.stim_currents.clear();

            for ( const LessonBias& b : lesson.biases )
            {
                if ( static_cast<std::size_t>( b.neuron ) >= active_neurons )
                {
                    return make_status( Errc::Invalid, "training_trial: bias neuron out of range" );
                }
                scratch.bias_indices.push_back( static_cast<uint16_t>( b.neuron ) );
                scratch.bias_currents.push_back( static_cast<float>( b.bias_na ) );
                scratch.stim_indices.push_back( static_cast<uint16_t>( b.neuron ) );
                scratch.stim_currents.push_back( static_cast<float>( b.bias_na ) );
            }
            for ( const LessonCurrent& p : pattern.currents )
            {
                if ( static_cast<std::size_t>( p.neuron ) >= active_neurons )
                {
                    return make_status( Errc::Invalid, "training_trial: pattern neuron out of range" );
                }
                scratch.stim_indices.push_back( static_cast<uint16_t>( p.neuron ) );
                scratch.stim_currents.push_back( static_cast<float>( p.current_na ) );
            }
            return {};
        }

        inline biocore::SensorySpikeBatch make_batch( const std::vector<uint16_t>& indices,
                                                      const std::vector<float>& currents ) noexcept
        {
            biocore::SensorySpikeBatch batch{};
            batch.neuron_indices = indices.empty() ? nullptr : indices.data();
            batch.input_currents_na = currents.empty() ? nullptr : currents.data();
            batch.neuron_count = indices.size();
            batch.current_count = currents.size();
            return batch;
        }

        inline void accumulate_readout_spikes( const biocore::CpuNeonFp64Backend& backend,
                                               const Lesson& lesson,
                                               std::array<uint64_t, kMaxClasses>& group_spikes ) noexcept
        {
            for ( uint32_t c = 0u; c < lesson.num_classes; ++c )
            {
                for ( const uint32_t neuron : lesson.readout_groups[c] )
                {
                    group_spikes[c] += static_cast<uint64_t>( backend.last_step_neuron_spikes( neuron ) );
                }
            }
        }

        inline bool close_governor_window( const TrialGovernorConfig& cfg,
                                           const std::size_t active_neurons,
                                           TrialGovernorState& state ) noexcept
        {
            const double win_sec = state.win_bio_sec;
            const double rate_hz =
                static_cast<double>( state.win_spikes ) / ( static_cast<double>( active_neurons ) * win_sec );
            state.last_rate_hz = rate_hz;
            // T11 + Entry 045/057: silence accumulates only in windows with stimulus (bias B is not stimulus);
            // any spike resets silence; a quiet window without stimulus leaves zero_hz_bio_sec unchanged.
            if ( state.win_spikes > 0uLL )
            {
                state.zero_hz_bio_sec = 0.0;
            }
            if ( ( state.win_spikes == 0uLL ) && state.win_has_stimulus )
            {
                state.zero_hz_bio_sec += win_sec;
            }
            if ( rate_hz > cfg.max_hz )
            {
                state.high_hz_bio_sec += win_sec;
            }
            if ( rate_hz <= cfg.max_hz )
            {
                state.high_hz_bio_sec = 0.0;
            }
            state.win_spikes = 0uLL;
            state.win_bio_sec = 0.0;
            state.win_has_stimulus = false;
            constexpr double bio_sec_eps = 1.0e-12;
            if ( ( cfg.zero_hz_abort_sec > 0.0 ) && ( ( state.zero_hz_bio_sec + bio_sec_eps ) >= cfg.zero_hz_abort_sec ) )
            {
                state.zero_hz_aborted = true;
                return true;
            }
            if ( ( cfg.high_hz_abort_sec > 0.0 ) && ( ( state.high_hz_bio_sec + bio_sec_eps ) >= cfg.high_hz_abort_sec ) )
            {
                state.high_hz_aborted = true;
                return true;
            }
            return false;
        }

        // FiringRateGovernor inside a trial NEVER closes da_stdp_gate; it may only abort the session.
        // Evaluates rate over 100 ms bio-time windows (matching window_steps = 200 in training_harness).
        inline bool observe_trial_governor( const TrialGovernorConfig& cfg,
                                            const uint32_t step_spikes,
                                            const std::size_t active_neurons,
                                            const double step_bio_sec,
                                            const bool step_has_stimulus,
                                            TrialGovernorState& state ) noexcept
        {
            if ( !cfg.enabled || ( active_neurons == 0u ) || !std::isfinite( step_bio_sec ) || ( step_bio_sec <= 0.0 ) )
            {
                return false;
            }
            const double target_win_sec =
                ( std::isfinite( cfg.window_bio_sec ) && ( cfg.window_bio_sec > 0.0 ) )
                    ? cfg.window_bio_sec
                    : kDefaultGovernorWindowBioSec;
            state.win_spikes += static_cast<uint64_t>( step_spikes );
            state.win_bio_sec += step_bio_sec;
            if ( step_has_stimulus )
            {
                state.win_has_stimulus = true;
            }
            if ( ( state.win_bio_sec + 1.0e-12 ) < target_win_sec )
            {
                return false;
            }
            return close_governor_window( cfg, active_neurons, state );
        }

        struct TrialStepContext
        {
            const Lesson& lesson;
            const TrialSessionConfig& cfg;
            const biocore::SensorySpikeBatch& stim_batch;
            const biocore::SensorySpikeBatch& bias_batch;
            uint32_t target_class;
            double step_bio_sec;
            bool gate_mode_enabled;
            bool pattern_has_stimulus;
        };

        inline bool has_fatal_invariant_flag( const uint32_t flags ) noexcept
        {
            return ( flags & ~kNonFatalInvariantIndicators ) != 0u;
        }

        inline bool check_step_invariants( const biocore::CpuNeonFp64Backend& backend,
                                           const biocore::FastStepMetrics& metrics,
                                           TrialResult& res ) noexcept
        {
            if ( ( metrics.nan_inf_detected != 0u ) || !std::isfinite( metrics.ion_drift_max ) )
            {
                res.invariant_aborted = true;
                return true;
            }
            if ( metrics.ion_drift_max > kHardIonDriftCap )
            {
                res.invariant_aborted = true;
                res.ion_drift_aborted = true;
                return true;
            }
            if ( has_fatal_invariant_flag( backend.last_invariant_telemetry().flags ) )
            {
                res.invariant_aborted = true;
                return true;
            }
            return false;
        }

        inline void resolve_step_reward( const TrialStepContext& ctx,
                                         const bool is_reward,
                                         const std::array<uint64_t, kMaxClasses>& group_spikes,
                                         TrialResult& res,
                                         float& out_step_da,
                                         uint8_t& out_step_slow ) noexcept
        {
            out_step_da = 0.0f;
            out_step_slow = 0u;
            if ( !is_reward )
            {
                return;
            }
            res.decision = evaluate_readout_response( group_spikes, ctx.lesson.num_classes,
                                                      ctx.lesson.header.margin_spikes );
            res.response_kind = classify_readout_decision( res.decision, ctx.target_class );
            out_step_da = select_trial_reward_da( ctx.cfg.mode, res.response_kind, ctx.lesson.header.da_abs() );
            res.reward_da = out_step_da;
            if ( out_step_da != 0.0f )
            {
                out_step_slow = 1u;
                ++res.nonzero_rewards;
            }
        }

        inline void record_guard_hold_suppression( const TrialStepContext& ctx,
                                                   const bool is_reward,
                                                   const std::array<uint64_t, kMaxClasses>& group_spikes,
                                                   const uint32_t hold_reason,
                                                   const uint32_t step,
                                                   const TrialStepHook* const step_hook,
                                                   TrialResult& res ) noexcept
        {
            bool rejected = false;
            if ( is_reward )
            {
                res.decision = evaluate_readout_response( group_spikes, ctx.lesson.num_classes,
                                                          ctx.lesson.header.margin_spikes );
                res.response_kind = classify_readout_decision( res.decision, ctx.target_class );
                const float would_da = select_trial_reward_da( ctx.cfg.mode, res.response_kind, ctx.lesson.header.da_abs() );
                if ( would_da != 0.0f )
                {
                    ++res.rewards_rejected;
                    rejected = true;
                }
            }
            res.reward_da = 0.0f;
            res.guard_aborted = true;
            res.guard_reason = hold_reason;
            if ( ( step_hook != nullptr ) && ( step_hook->on_step != nullptr ) )
            {
                TrialStepTelemetry obs {};
                obs.trial_index = res.trial_index;
                obs.step_index = step;
                obs.reward_rejected = rejected;
                step_hook->on_step( obs, step_hook->mutable_ctx );
            }
        }

        inline void emit_step_telemetry_obs( const biocore::CpuNeonFp64Backend& backend,
                                             const biocore::FastStepMetrics& metrics,
                                             const TrialStepContext& ctx,
                                             const TrialResult& res,
                                             const uint32_t step,
                                             const double wall_ms,
                                             const float step_da,
                                             const bool step_has_stim,
                                             const TrialStepHook* const step_hook ) noexcept
        {
            if ( ( step_hook == nullptr ) || ( step_hook->on_step == nullptr ) )
            {
                return;
            }
            const TrialStepTelemetry obs {
                ctx.step_bio_sec * 1.0e3,
                wall_ms,
                metrics.ion_drift_max,
                step_da,
                metrics.spike_count,
                backend.active_neurons(),
                res.trial_index,
                step,
                backend.last_invariant_telemetry().flags,
                static_cast<uint64_t>( metrics.w_hot_bytes ),
                step_has_stim,
                step_da != 0.0f,
                false,
            };
            step_hook->on_step( obs, step_hook->mutable_ctx );
        }

        inline Status execute_trial_step( biocore::CpuNeonFp64Backend& backend,
                                          const TrialStepContext& ctx,
                                          const uint32_t step,
                                          std::array<uint64_t, kMaxClasses>& group_spikes,
                                          TrialGovernorState& gov_state,
                                          TrialResult& res,
                                          const TrialStepHook* const step_hook,
                                          double& out_wall_ms ) noexcept
        {
            out_wall_ms = 0.0;
            const uint32_t t = step * kFusedK;
            const bool in_stim = ( t < ctx.lesson.header.stim_ticks );
            const bool in_resp = ( t >= ctx.lesson.header.resp_begin ) && ( t < ctx.lesson.header.resp_end );
            const bool is_reward = ( t == ctx.lesson.header.resp_end );

            // T8: check GuardControlShm BEFORE reward selection and BEFORE stepping the network.
            uint32_t hold_reason = 0u;
            const TrialGuardAction guard_act =
                ( ( step_hook != nullptr ) && ( step_hook->pre_step_guard != nullptr ) )
                    ? step_hook->pre_step_guard( step_hook->mutable_ctx, hold_reason )
                    : TrialGuardAction::Continue;
            if ( guard_act == TrialGuardAction::SignalStop )
            {
                res.signal_stopped = true;
                return {};
            }
            if ( guard_act == TrialGuardAction::HoldAbort )
            {
                record_guard_hold_suppression( ctx, is_reward, group_spikes, hold_reason, step, step_hook, res );
                return {};
            }

            float step_da = 0.0f;
            uint8_t step_slow = 0u;
            resolve_step_reward( ctx, is_reward, group_spikes, res, step_da, step_slow );

            const bool window_open = in_stim || in_resp || is_reward;
            const uint8_t step_gate = ( ctx.gate_mode_enabled && window_open ) ? 1u : 0u;
            res.gate_open_steps += static_cast<uint32_t>( step_gate );

            biocore::FastStepConfig step_cfg {};
            step_cfg.dt_ms = ctx.cfg.dt_ms;
            step_cfg.fused_k = kFusedK;
            step_cfg.da_delta = step_da;
            step_cfg.da_stdp_gate = step_gate;
            step_cfg.run_slow_stdp = step_slow;

            biocore::FastStepMetrics metrics {};
            const biocore::SensorySpikeBatch& batch = in_stim ? ctx.stim_batch : ctx.bias_batch;
            const auto t0 = PerfClock::now();
            const Status step_st = backend.step_fused( step_cfg, batch, -1, -1, metrics );
            out_wall_ms = ( ctx.cfg.step_duration_ms_fn != nullptr )
                              ? ctx.cfg.step_duration_ms_fn( step, ctx.cfg.step_duration_ms_ctx )
                              : ms_since( t0 );
            if ( !step_st.ok() )
            {
                if ( has_fatal_invariant_flag( backend.last_invariant_telemetry().flags ) )
                {
                    ++res.steps_executed;
                    res.invariant_aborted = true;
                    return {};
                }
                return step_st;
            }
            ++res.steps_executed;
            res.max_w_hot_bytes = std::max( res.max_w_hot_bytes, static_cast<uint64_t>( metrics.w_hot_bytes ) );
            if ( std::isfinite( metrics.ion_drift_max ) )
            {
                res.max_ion_drift = std::max( res.max_ion_drift, metrics.ion_drift_max );
            }
            const bool inv_abort = check_step_invariants( backend, metrics, res );
            const bool step_has_stim = in_stim && ctx.pattern_has_stimulus;
            if ( !inv_abort && in_resp )
            {
                accumulate_readout_spikes( backend, ctx.lesson, group_spikes );
            }
            if ( !inv_abort && observe_trial_governor( ctx.cfg.governor, metrics.spike_count, backend.active_neurons(),
                                                       ctx.step_bio_sec, step_has_stim, gov_state ) )
            {
                res.governor_aborted = true;
                res.governor_zero_hz = gov_state.zero_hz_aborted;
            }
            emit_step_telemetry_obs( backend, metrics, ctx, res, step, out_wall_ms, step_da, step_has_stim, step_hook );
            return {};
        }
    }  // namespace detail

    inline bool invoke_step_stop_hook( const TrialStepHook* const step_hook ) noexcept
    {
        return ( step_hook != nullptr ) && ( step_hook->should_stop != nullptr ) && step_hook->should_stop( step_hook->ctx );
    }

    inline TrialGuardAction invoke_pre_step_guard_hook( const TrialStepHook* const step_hook,
                                                        uint32_t& out_reason ) noexcept
    {
        out_reason = 0u;
        if ( ( step_hook == nullptr ) || ( step_hook->pre_step_guard == nullptr ) )
        {
            return TrialGuardAction::Continue;
        }
        return step_hook->pre_step_guard( step_hook->mutable_ctx, out_reason );
    }

    inline void invoke_step_observe_hook( const TrialStepHook* const step_hook,
                                          const TrialStepTelemetry& obs ) noexcept
    {
        if ( ( step_hook != nullptr ) && ( step_hook->on_step != nullptr ) )
        {
            step_hook->on_step( obs, step_hook->mutable_ctx );
        }
    }

    inline void invoke_post_step_hook( const TrialStepHook* const step_hook ) noexcept
    {
        if ( ( step_hook != nullptr ) && ( step_hook->on_post_step != nullptr ) )
        {
            step_hook->on_post_step( step_hook->mutable_ctx );
        }
    }

    // Executes one trial of `lesson` on `backend` using `pattern` and `target_class`.
    // Timing (t = step * fused_k):
    //   - Stimulus current P: t in [0, stim_ticks).
    //   - Sub-threshold bias B: entire trial [0, trial_ticks) (confirmed by Entry 057; note that PR-PROBE-06 reset the
    //     network to a warmed-up state before each trial, whereas in a lesson the network state evolves continuously).
    //   - Response spike accumulation: steps with t in [resp_begin, resp_end).
    //   - Reward & slow STDP: single step t == resp_end (run_slow_stdp = 1 iff reward_da != 0).
    //   - Pause: t > resp_end up to trial_ticks (gate closed once past stimulus, response, and reward).
    inline Status run_single_trial( biocore::CpuNeonFp64Backend& backend,
                                    const Lesson& lesson,
                                    const LessonPattern& pattern,
                                    const uint32_t trial_index,
                                    const uint32_t target_class,
                                    const TrialSessionConfig& cfg,
                                    TrialScratchBuffers& scratch,
                                    TrialGovernorState& gov_state,
                                    TrialResult& out,
                                    const TrialStepHook* const step_hook = nullptr )
    {
        const Status val_st = detail::validate_lesson_for_backend( lesson, backend, cfg.dt_ms );
        if ( !val_st.ok() )
        {
            return val_st;
        }
        const Status gov_st = detail::validate_session_config( cfg );
        if ( !gov_st.ok() )
        {
            return gov_st;
        }
        if ( target_class >= lesson.num_classes )
        {
            return make_status( Errc::Invalid, "training_trial: target_class out of range" );
        }
        const Status prep_st = detail::prepare_trial_currents( lesson, pattern, backend.active_neurons(), scratch );
        if ( !prep_st.ok() )
        {
            return prep_st;
        }

        const biocore::SensorySpikeBatch stim_batch = detail::make_batch( scratch.stim_indices, scratch.stim_currents );
        const biocore::SensorySpikeBatch bias_batch = detail::make_batch( scratch.bias_indices, scratch.bias_currents );
        const uint32_t total_steps = lesson.header.trial_ticks / kFusedK;
        const double step_bio_sec = ( cfg.dt_ms * static_cast<double>( kFusedK ) ) * 1.0e-3;
        const bool gate_mode_enabled = mode_opens_da_gate( cfg.mode );

        TrialResult res{};
        res.trial_index = trial_index;
        res.pattern_id = pattern.pattern_id;
        res.target_class = target_class;
        std::array<uint64_t, kMaxClasses> group_spikes{};

        scratch.step_lat_ms.clear();
        const uint64_t slow_passes_before = backend.slow_stdp_pass_count();
        const detail::TrialStepContext step_ctx{
            lesson, cfg, stim_batch, bias_batch, target_class, step_bio_sec, gate_mode_enabled,
            !pattern.currents.empty(),
        };
        for ( uint32_t step = 0u; step < total_steps; ++step )
        {
            if ( invoke_step_stop_hook( step_hook ) )
            {
                res.signal_stopped = true;
                break;
            }
            double step_wall_ms = 0.0;
            const Status step_st =
                detail::execute_trial_step( backend, step_ctx, step, group_spikes, gov_state, res, step_hook, step_wall_ms );
            if ( !step_st.ok() )
            {
                return step_st;
            }
            if ( !res.signal_stopped && !res.guard_aborted )
            {
                scratch.step_lat_ms.push_back( step_wall_ms );
            }
            if ( res.signal_stopped || res.guard_aborted || res.governor_aborted || res.invariant_aborted )
            {
                break;
            }
        }
        if ( !res.signal_stopped && !res.guard_aborted && !res.governor_aborted && !res.invariant_aborted &&
             invoke_step_stop_hook( step_hook ) )
        {
            res.signal_stopped = true;
        }
        res.rt_p99_jitter_ms = compute_jitter_p99_minus_p50_inplace( scratch.step_lat_ms );
        res.slow_stdp_passes = backend.slow_stdp_pass_count() - slow_passes_before;

        out = res;
        return {};
    }

    namespace detail
    {
        inline void tally_trial_outcome( const TrialResult& tr, TrialSessionSummary& summary ) noexcept
        {
            ++summary.trials_executed;
            summary.nonzero_rewards += tr.nonzero_rewards;
            summary.rewards_rejected += tr.rewards_rejected;
            summary.max_ion_drift = std::max( summary.max_ion_drift, tr.max_ion_drift );
            switch ( tr.response_kind )
            {
                case TrialResponseKind::Correct:
                    ++summary.correct_count;
                    break;
                case TrialResponseKind::Incorrect:
                    ++summary.incorrect_count;
                    break;
                case TrialResponseKind::NoResponse:
                    ++summary.no_response_count;
                    break;
            }
        }

        inline void finalize_session_weight_checks( const biocore::CpuNeonFp64Backend& backend,
                                                    const TrialSessionConfig& cfg,
                                                    const uint32_t drift_interval,
                                                    const double drift_cap,
                                                    const uint64_t session_passes_before,
                                                    const std::vector<double>& start_w_curr,
                                                    const std::vector<double>& start_w_late,
                                                    TrialSessionSummary& summary )
        {
            std::vector<double> end_w_curr;
            snapshot_active_w_curr( backend, end_w_curr );
            const std::vector<double>& end_w_late = backend.w_late_view();
            summary.w_curr_hash_after = hash_weights_fnv1a( end_w_curr );
            summary.w_late_hash_after = hash_weights_fnv1a( end_w_late );
            summary.slow_stdp_passes = backend.slow_stdp_pass_count() - session_passes_before;
            const double final_drift = compute_max_abs_weight_drift( backend, start_w_curr );
            summary.max_abs_weight_drift = std::max( summary.max_abs_weight_drift, final_drift );

            if ( summary.outcome != TrialSessionStatus::Ok )
            {
                return;
            }
            if ( check_slow_stdp_pass_parity( summary.slow_stdp_passes, summary.nonzero_rewards ) != kTrialExitOk )
            {
                summary.outcome = TrialSessionStatus::SlowStdpCountMismatch;
                summary.exit_code = kTrialExitSlowStdpCountMismatch;
                return;
            }
            const bool w_curr_same = double_vectors_bit_equal( start_w_curr, end_w_curr );
            const bool w_late_same = double_vectors_bit_equal( start_w_late, end_w_late );
            if ( mode_forbids_weight_change( cfg.mode ) && ( !w_curr_same || !w_late_same ) )
            {
                summary.outcome = TrialSessionStatus::ControlModeWeightChanged;
                summary.exit_code = kTrialExitControlModeWeightChanged;
                return;
            }
            // Entry 057 #1: enforce the 0.05 session drift cap on the trailing partial block too.
            const uint32_t safe_interval =
                ( drift_interval > 0u ) ? drift_interval : kWeightDriftCheckIntervalTrials;
            if ( ( summary.trials_executed % safe_interval ) != 0u )
            {
                ++summary.drift_checks_run;
            }
            if ( final_drift > drift_cap )
            {
                summary.outcome = TrialSessionStatus::WeightDriftExceeded;
                summary.exit_code = kTrialExitWeightDriftExceeded;
                return;
            }
            if ( ( cfg.mode == TrialMode::Lesson ) && w_curr_same && w_late_same )
            {
                summary.outcome = TrialSessionStatus::LessonZeroWeightChange;
                summary.exit_code = kTrialExitLessonZeroWeightChange;
            }
        }

        inline double resolve_drift_cap( const TrialSessionConfig& cfg ) noexcept
        {
            if ( std::isfinite( cfg.max_session_weight_drift ) && ( cfg.max_session_weight_drift > 0.0 ) )
            {
                return std::min( cfg.max_session_weight_drift, kHardSessionWeightDriftCap );
            }
            return kHardSessionWeightDriftCap;
        }

        inline uint32_t resolve_drift_interval( const TrialSessionConfig& cfg ) noexcept
        {
            if ( cfg.drift_check_interval_trials > 0u )
            {
                return cfg.drift_check_interval_trials;
            }
            return kWeightDriftCheckIntervalTrials;
        }

        inline bool check_trial_session_guards( const biocore::CpuNeonFp64Backend& backend,
                                                const TrialResult& tr,
                                                const std::size_t trials_done,
                                                const uint32_t drift_interval,
                                                const double drift_cap,
                                                const std::vector<double>& start_w_curr,
                                                TrialSessionSummary& summary ) noexcept
        {
            if ( tr.guard_aborted )
            {
                summary.outcome = TrialSessionStatus::GuardSafeHoldAbort;
                summary.exit_code = kTrialExitGuardAbort;
                summary.guard_abort_reason = tr.guard_reason;
                return true;
            }
            if ( tr.invariant_aborted )
            {
                summary.outcome = tr.ion_drift_aborted ? TrialSessionStatus::IonDriftAbort
                                                       : TrialSessionStatus::NanOrInvariantAbort;
                summary.exit_code = kTrialExitInvariantAbort;
                return true;
            }
            if ( tr.governor_aborted )
            {
                summary.outcome = tr.governor_zero_hz ? TrialSessionStatus::GovernorZeroHzAbort
                                                      : TrialSessionStatus::GovernorHighHzAbort;
                summary.exit_code = kTrialExitGovernorAbort;
                return true;
            }
            if ( check_slow_stdp_pass_parity( summary.slow_stdp_passes, summary.nonzero_rewards ) != kTrialExitOk )
            {
                summary.outcome = TrialSessionStatus::SlowStdpCountMismatch;
                summary.exit_code = kTrialExitSlowStdpCountMismatch;
                return true;
            }
            const uint32_t safe_interval =
                ( drift_interval > 0u ) ? drift_interval : kWeightDriftCheckIntervalTrials;
            if ( ( trials_done % static_cast<std::size_t>( safe_interval ) ) != 0u )
            {
                return false;
            }
            ++summary.drift_checks_run;
            const double drift = compute_max_abs_weight_drift( backend, start_w_curr );
            summary.max_abs_weight_drift = std::max( summary.max_abs_weight_drift, drift );
            if ( drift > drift_cap )
            {
                summary.outcome = TrialSessionStatus::WeightDriftExceeded;
                summary.exit_code = kTrialExitWeightDriftExceeded;
                return true;
            }
            return false;
        }

        inline Status validate_lesson_session( const Lesson& lesson,
                                               const biocore::CpuNeonFp64Backend& backend,
                                               const TrialSessionConfig& cfg )
        {
            const Status val_st = validate_lesson_for_backend( lesson, backend, cfg.dt_ms );
            if ( !val_st.ok() )
            {
                return val_st;
            }
            const Status gov_st = validate_session_config( cfg );
            if ( !gov_st.ok() )
            {
                return gov_st;
            }
            if ( lesson.trials.empty() )
            {
                return make_status( Errc::Invalid, "training_trial: lesson contains zero trials" );
            }
            return {};
        }

        inline Status invoke_trial_audit_hook( const TrialAuditHook* const audit_hook,
                                               const TrialResult& tr,
                                               TrialSessionSummary& summary )
        {
            if ( ( audit_hook == nullptr ) || ( audit_hook->on_trial == nullptr ) )
            {
                return {};
            }
            const Status ast = audit_hook->on_trial( tr, audit_hook->ctx );
            if ( !ast.ok() )
            {
                summary.outcome = ( ast.code() == Errc::BlowUpDetected ) ? TrialSessionStatus::HardAbort
                                                                         : TrialSessionStatus::AuditWriteFailed;
                summary.exit_code = kTrialExitError;
                return ast;
            }
            return {};
        }

        struct TrialSessionRunContext
        {
            const Lesson& lesson;
            const TrialSessionConfig& cfg;
            const std::vector<uint32_t>& shuffled_labels;
            const std::vector<double>& start_w_curr;
            const TrialStepHook* step_hook;
            const TrialAuditHook* audit_hook;
            uint64_t session_passes_before;
            double drift_cap;
            uint32_t drift_interval;
            bool is_shuffled;
        };

        inline Status run_and_record_session_trial( biocore::CpuNeonFp64Backend& backend,
                                                    const TrialSessionRunContext& ctx,
                                                    const std::size_t trial_pos,
                                                    TrialScratchBuffers& scratch,
                                                    TrialSessionSummary& summary )
        {
            const LessonTrial& lt = ctx.lesson.trials[trial_pos];
            const LessonPattern* const pat = ctx.lesson.find_pattern( lt.pattern_id );
            if ( pat == nullptr )
            {
                return make_status( Errc::Invalid, "training_trial: trial references unknown pattern_id" );
            }
            const uint32_t target_class = ctx.is_shuffled ? ctx.shuffled_labels[trial_pos] : lt.class_id;

            TrialResult tr{};
            const Status tr_st = run_single_trial( backend, ctx.lesson, *pat, lt.idx, target_class, ctx.cfg, scratch,
                                                   summary.governor_state, tr, ctx.step_hook );
            if ( !tr_st.ok() )
            {
                return tr_st;
            }
            tally_trial_outcome( tr, summary );
            summary.slow_stdp_passes = backend.slow_stdp_pass_count() - ctx.session_passes_before;
            summary.trials.push_back( tr );
            return {};
        }

        inline bool check_post_trial_stop( const biocore::CpuNeonFp64Backend& backend,
                                           const TrialSessionRunContext& ctx,
                                           const TrialResult& tr,
                                           const std::size_t trials_done,
                                           TrialSessionSummary& summary,
                                           Status& audit_st )
        {
            audit_st = invoke_trial_audit_hook( ctx.audit_hook, tr, summary );
            if ( !audit_st.ok() )
            {
                return true;
            }
            if ( tr.signal_stopped )
            {
                summary.outcome = TrialSessionStatus::SignalStop;
                summary.exit_code = kTrialExitSignalStop;
                return true;
            }
            return check_trial_session_guards( backend, tr, trials_done, ctx.drift_interval, ctx.drift_cap,
                                               ctx.start_w_curr, summary );
        }
    }  // namespace detail

    // Executes all trials of `lesson` in `cfg.mode` (does NOT run post-session sleep).
    // Enforces T1, T2, T4, T5, T13 (exit 11 on lesson zero weight change; control modes immutable),
    // T14 (exit 13 on slow-STDP/reward mismatch), and T15 (every 20 trials drift <= 0.05).
    inline Status run_lesson_trials( biocore::CpuNeonFp64Backend& backend,
                                     const Lesson& lesson,
                                     const TrialSessionConfig& cfg,
                                     TrialSessionSummary& out,
                                     const TrialStepHook* const step_hook = nullptr,
                                     const TrialAuditHook* const audit_hook = nullptr )
    {
        const Status pre_st = detail::validate_lesson_session( lesson, backend, cfg );
        if ( !pre_st.ok() )
        {
            return pre_st;
        }
        const double drift_cap = detail::resolve_drift_cap( cfg );
        const uint32_t drift_interval = detail::resolve_drift_interval( cfg );

        std::vector<double> start_w_curr;
        snapshot_active_w_curr( backend, start_w_curr );
        const std::vector<double> start_w_late = backend.w_late_view();
        const uint64_t session_passes_before = backend.slow_stdp_pass_count();

        TrialSessionSummary summary{};
        summary.w_curr_hash_before = hash_weights_fnv1a( start_w_curr );
        summary.w_late_hash_before = hash_weights_fnv1a( start_w_late );
        summary.trials.reserve( lesson.trials.size() );

        const bool is_shuffled = ( cfg.mode == TrialMode::Shuffled );
        const std::vector<uint32_t> shuffled_labels =
            is_shuffled ? build_shuffled_class_labels( lesson ) : std::vector<uint32_t>{};
        TrialScratchBuffers scratch{};
        detail::reserve_trial_scratch( lesson, scratch );

        const detail::TrialSessionRunContext run_ctx{
            lesson,     cfg,                   shuffled_labels, start_w_curr, step_hook,
            audit_hook, session_passes_before, drift_cap,       drift_interval, is_shuffled,
        };
        Status audit_st{};
        for ( std::size_t i = 0u; i < lesson.trials.size(); ++i )
        {
            const Status tr_st = detail::run_and_record_session_trial( backend, run_ctx, i, scratch, summary );
            if ( !tr_st.ok() )
            {
                summary.outcome = TrialSessionStatus::BackendError;
                summary.exit_code = kTrialExitError;
                out = std::move( summary );
                return tr_st;
            }
            if ( detail::check_post_trial_stop( backend, run_ctx, summary.trials.back(), i + 1u, summary, audit_st ) )
            {
                break;
            }
        }

        detail::finalize_session_weight_checks( backend, cfg, drift_interval, drift_cap, session_passes_before,
                                                start_w_curr, start_w_late, summary );
        out = std::move( summary );
        return audit_st;
    }
}  // namespace training
