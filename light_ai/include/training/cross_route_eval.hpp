// SPDX-License-Identifier: MIT
// include/training/cross_route_eval.hpp
// Cross-route recall evaluation: the same clips as four lessons (full AV and one probe per modality), the recall of a
// route over a batch of forced-choice trials, and the two clocks of a run, model time and wall time.
//
// Outcome of one trial, as evaluate_readout_fc_*() decides it:
//   answered    decision_ready: correct when chosen_class is the expected one, otherwise incorrect;
//   abstained   tie, inhibition or low confidence; chosen_class means nothing then and is not looked at;
//   suppressed  the robot heard itself.
// Every metrics object keeps answered + abstain + self_voice_suppressed == total and correct + incorrect == answered.
//
// Invariants:
//   batches     a batch has at most 2^32 - 1 trials, so no counter of it can saturate and the sums above are exact;
//   memory      only build_cross_route_bundle() allocates; the evaluation is noexcept and heap-free;
//   isolation   activity is read by the readout only, never at or above kAreaRegistryT0CorticalCount;
//   platform    sums and divisions only, no product that a compiler could fuse: bit-exact on x86_64 and aarch64;
//   outputs     every function leaves its output parameter untouched unless it succeeds.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>

#include "biocore/basal_ganglia.hpp"
#include "core/status.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training/readout_fc.hpp"

namespace light_ai::training
{
    // The bridge lives in ::training, which this namespace would otherwise hide.
    using ::training::AvSdrBridgeConfig;
    using ::training::AvSdrBuildStats;
    using ::training::AvSdrClip;
    using ::training::AvSdrRouteMode;
    using ::training::LessonV2SlotMap;

    struct TwoClocksReport
    {
        double sim_time_ms { 0.0 };
        double wall_time_ms { 0.0 };
        double time_scale { 0.0 };  // sim / wall: above 1 the model runs faster than real time; 0: a clock did not advance
        bool valid { false };       // set by compute_two_clocks()
    };

    struct CrossRouteLessonBundle
    {
        Lesson full_av {};
        Lesson audio_probe {};
        Lesson vision_probe {};
        Lesson spatial_probe {};
        AvSdrBuildStats full_stats {};
        AvSdrBuildStats audio_stats {};
        AvSdrBuildStats vision_stats {};
        AvSdrBuildStats spatial_stats {};
    };

    // One trial on Tier-0 activity; the pointer and the count go to evaluate_readout_fc_scores() as they are.
    struct Tier0RecallTrial
    {
        uint32_t expected_class { 0u };
        const float* t0_activity { nullptr };
        std::size_t t0_count { 0u };
        bool self_voice_active { false };
        bool stn_brake_fired { false };
        double sim_time_ms { 0.0 };
        double wall_time_ms { 0.0 };
    };

    // One trial on the intent pool of Col 14. The BG speech gate is closed unless the caller opens it.
    struct IntentPoolRecallTrial
    {
        uint32_t expected_class { 0u };
        const biocore::IntentReadoutHotState* intent_state { nullptr };
        bool bg_speech_disinhibited { false };
        bool self_voice_active { false };
        bool stn_brake_fired { false };
        double sim_time_ms { 0.0 };
        double wall_time_ms { 0.0 };
    };

    struct RouteRecallMetrics
    {
        AvSdrRouteMode route_mode { AvSdrRouteMode::FullAv };
        uint32_t total_trials { 0u };
        uint32_t answered_trials { 0u };
        uint32_t correct_trials { 0u };
        uint32_t incorrect_trials { 0u };
        uint32_t abstain_trials { 0u };  // tie_abstain_trials included, self_voice_suppressed_trials not
        uint32_t tie_abstain_trials { 0u };
        uint32_t self_voice_suppressed_trials { 0u };
        float accuracy_on_answered { 0.0f };  // correct / answered, 0 without an answer
        float coverage { 0.0f };              // answered / total
        ReadoutFcTelemetry telemetry {};      // of this batch alone, in the order of its trials
        TwoClocksReport clocks {};            // the sums over the trials
    };

    struct CrossRouteSummary
    {
        RouteRecallMetrics full_av {};
        RouteRecallMetrics audio_probe {};
        RouteRecallMetrics vision_probe {};
        RouteRecallMetrics spatial_probe {};
        TwoClocksReport total_clocks {};
        // Over the three probes, each minimum on its own: they may come from different routes.
        float min_probe_accuracy { 0.0f };
        float min_probe_coverage { 0.0f };
    };

    static_assert( std::is_trivially_copyable_v<TwoClocksReport> );
    static_assert( std::is_trivially_copyable_v<Tier0RecallTrial> );
    static_assert( std::is_trivially_copyable_v<IntentPoolRecallTrial> );
    static_assert( std::is_trivially_copyable_v<RouteRecallMetrics> );
    static_assert( std::is_trivially_copyable_v<CrossRouteSummary> );

    namespace detail
    {
        // In double: is_finite_non_negative() would round a tiny negative time to zero.
        inline bool is_clock_time( double time_ms ) noexcept
        {
            return std::isfinite( time_ms ) && time_ms >= 0.0;
        }

        inline float recall_ratio( uint32_t part, uint32_t whole ) noexcept
        {
            return whole == 0u ? 0.0f : static_cast<float>( static_cast<double>( part ) / static_cast<double>( whole ) );
        }
    }  // namespace detail

    // Both times finite and >= 0. A time_scale that overflows a double is an error as well.
    [[nodiscard]] inline Status compute_two_clocks( double sim_time_ms, double wall_time_ms, TwoClocksReport& out ) noexcept
    {
        if ( !detail::is_clock_time( sim_time_ms ) || !detail::is_clock_time( wall_time_ms ) )
        {
            return make_status( Errc::Invalid, "clock time negative or not finite" );
        }
        const bool both_ran = sim_time_ms > 0.0 && wall_time_ms > 0.0;
        const double time_scale = both_ran ? sim_time_ms / wall_time_ms : 0.0;
        if ( !std::isfinite( time_scale ) )
        {
            return make_status( Errc::Invalid, "time_scale is not finite" );
        }
        out = TwoClocksReport { sim_time_ms, wall_time_ms, time_scale, true };
        return {};
    }

    // Builds the lessons of all four routes from the same clips; only route_mode differs between them, and the one in
    // base_cfg is checked but not used. Every clip must therefore carry all three modalities, each with a bound slot.
    [[nodiscard]] inline Status build_cross_route_bundle( const AvSdrBridgeConfig& base_cfg,
                                                          const LessonV2SlotMap& map,
                                                          const AvSdrClip* clips,
                                                          std::size_t clip_count,
                                                          CrossRouteLessonBundle& out )
    {
        const Status cfg_st = ::training::validate_av_sdr_bridge_config( base_cfg, map );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        struct Route
        {
            AvSdrRouteMode mode;
            Lesson* lesson;
            AvSdrBuildStats* stats;
        };
        CrossRouteLessonBundle bundle {};
        const std::array<Route, 4u> routes = { {
            { AvSdrRouteMode::FullAv, &bundle.full_av, &bundle.full_stats },
            { AvSdrRouteMode::AudioOnlyProbe, &bundle.audio_probe, &bundle.audio_stats },
            { AvSdrRouteMode::VisionOnlyProbe, &bundle.vision_probe, &bundle.vision_stats },
            { AvSdrRouteMode::SpatialOnlyProbe, &bundle.spatial_probe, &bundle.spatial_stats },
        } };
        AvSdrBridgeConfig cfg = base_cfg;
        for ( const Route& route : routes )
        {
            cfg.route_mode = route.mode;
            const Status st = ::training::build_av_sdr_lesson( cfg, map, clips, clip_count, *route.lesson, route.stats );
            if ( !st.ok() )
            {
                return st;
            }
        }
        out = std::move( bundle );
        return {};
    }

    namespace detail
    {
        // Evaluate: Status( const Trial&, ReadoutFcDecision&, ReadoutFcTelemetry& ) noexcept, one readout call.
        template <typename Trial, typename Evaluate>
        Status evaluate_route_recall( AvSdrRouteMode route_mode,
                                      const ReadoutFcConfig& cfg,
                                      const Trial* trials,
                                      std::size_t trial_count,
                                      const Evaluate& evaluate,
                                      RouteRecallMetrics& out ) noexcept
        {
            static_assert( std::is_nothrow_invocable_r_v<Status, const Evaluate&, const Trial&, ReadoutFcDecision&, ReadoutFcTelemetry&> );
            const Status cfg_st = validate_readout_fc_config( cfg );
            if ( !cfg_st.ok() )
            {
                return cfg_st;
            }
            if ( route_mode > AvSdrRouteMode::SpatialOnlyProbe )
            {
                return make_status( Errc::Invalid, "unknown route mode" );
            }
            if ( trials == nullptr || trial_count == 0u || trial_count > std::numeric_limits<uint32_t>::max() )
            {
                return make_status( Errc::Invalid, "trial batch missing, empty or over 2^32 - 1 trials" );
            }
            RouteRecallMetrics metrics {};
            metrics.route_mode = route_mode;
            metrics.total_trials = static_cast<uint32_t>( trial_count );
            double sim_time_ms = 0.0;
            double wall_time_ms = 0.0;
            for ( std::size_t i = 0u; i < trial_count; ++i )
            {
                const Trial& trial = trials[i];
                if ( trial.expected_class >= cfg.num_classes )
                {
                    return make_status( Errc::Invalid, "expected_class out of range" );
                }
                if ( !is_clock_time( trial.sim_time_ms ) || !is_clock_time( trial.wall_time_ms ) )
                {
                    return make_status( Errc::Invalid, "trial time negative or not finite" );
                }
                ReadoutFcDecision decision {};
                const Status st = evaluate( trial, decision, metrics.telemetry );
                if ( !st.ok() )
                {
                    return st;
                }
                const bool correct = decision.decision_ready && decision.chosen_class == trial.expected_class;
                metrics.answered_trials += decision.decision_ready ? 1u : 0u;
                metrics.correct_trials += correct ? 1u : 0u;
                sim_time_ms += trial.sim_time_ms;
                wall_time_ms += trial.wall_time_ms;
            }
            metrics.incorrect_trials = metrics.answered_trials - metrics.correct_trials;
            // The telemetry started at 0 with this batch, so its counters are the trial counts.
            metrics.abstain_trials = metrics.telemetry.abstains;
            metrics.tie_abstain_trials = metrics.telemetry.tie_abstains;
            metrics.self_voice_suppressed_trials = metrics.telemetry.self_voice_suppressed;
            metrics.accuracy_on_answered = recall_ratio( metrics.correct_trials, metrics.answered_trials );
            metrics.coverage = recall_ratio( metrics.answered_trials, metrics.total_trials );
            // Refuses sums that left the range of a double.
            const Status clocks_st = compute_two_clocks( sim_time_ms, wall_time_ms, metrics.clocks );
            if ( !clocks_st.ok() )
            {
                return clocks_st;
            }
            out = metrics;
            return {};
        }

        // Everything in metrics that follows from its other fields. Sums in 64 bits, so that they cannot wrap.
        inline bool is_recall_consistent( const RouteRecallMetrics& metrics ) noexcept
        {
            const ReadoutFcTelemetry& telemetry = metrics.telemetry;
            const uint64_t outcomes = uint64_t { metrics.answered_trials } + metrics.abstain_trials + metrics.self_voice_suppressed_trials;
            const uint64_t answers = uint64_t { metrics.correct_trials } + metrics.incorrect_trials;
            const uint64_t wins = std::accumulate( telemetry.wins.begin(), telemetry.wins.end(), uint64_t { 0u } );
            const bool counters_ok = metrics.total_trials > 0u && outcomes == metrics.total_trials && answers == metrics.answered_trials;
            const bool telemetry_ok = wins == metrics.answered_trials && telemetry.abstains == metrics.abstain_trials &&
                                      telemetry.tie_abstains == metrics.tie_abstain_trials &&
                                      telemetry.tie_abstains <= telemetry.abstains &&
                                      telemetry.self_voice_suppressed == metrics.self_voice_suppressed_trials;
            const bool ratios_ok = metrics.accuracy_on_answered == recall_ratio( metrics.correct_trials, metrics.answered_trials ) &&
                                   metrics.coverage == recall_ratio( metrics.answered_trials, metrics.total_trials );
            return counters_ok && telemetry_ok && ratios_ok;
        }

        inline bool is_clocks_consistent( const TwoClocksReport& clocks ) noexcept
        {
            TwoClocksReport expected {};
            return clocks.valid && compute_two_clocks( clocks.sim_time_ms, clocks.wall_time_ms, expected ).ok() &&
                   clocks.time_scale == expected.time_scale;
        }
    }  // namespace detail

    // Recall of one route from Tier-0 activity. route_mode only labels the metrics: which route drove the network is up to
    // the caller. The streak of equal answers in the telemetry follows the order of the trials.
    [[nodiscard]] inline Status evaluate_route_recall_from_t0( AvSdrRouteMode route_mode,
                                                               const ReadoutFcConfig& cfg,
                                                               const Tier0RecallTrial* trials,
                                                               std::size_t trial_count,
                                                               RouteRecallMetrics& out ) noexcept
    {
        const auto evaluate = [&cfg]( const Tier0RecallTrial& trial, ReadoutFcDecision& decision,
                                      ReadoutFcTelemetry& telemetry ) noexcept -> Status {
            return evaluate_readout_fc_scores( cfg, trial.t0_activity, trial.t0_count, trial.self_voice_active, trial.stn_brake_fired,
                                               decision, telemetry );
        };
        return detail::evaluate_route_recall( route_mode, cfg, trials, trial_count, evaluate, out );
    }

    // The same from the intent pool; a closed BG speech gate makes the trial an abstention.
    [[nodiscard]] inline Status evaluate_route_recall_from_intent_state( AvSdrRouteMode route_mode,
                                                                         const ReadoutFcConfig& cfg,
                                                                         const IntentPoolRecallTrial* trials,
                                                                         std::size_t trial_count,
                                                                         RouteRecallMetrics& out ) noexcept
    {
        const auto evaluate = [&cfg]( const IntentPoolRecallTrial& trial, ReadoutFcDecision& decision,
                                      ReadoutFcTelemetry& telemetry ) noexcept -> Status {
            if ( trial.intent_state == nullptr )
            {
                return make_status( Errc::Invalid, "intent_state is null" );
            }
            return evaluate_readout_fc_from_intent_state( cfg, *trial.intent_state, trial.bg_speech_disinhibited,
                                                          trial.self_voice_active, trial.stn_brake_fired, decision, telemetry );
        };
        return detail::evaluate_route_recall( route_mode, cfg, trials, trial_count, evaluate, out );
    }

    // Takes the metrics of the four routes, each as evaluate_route_recall_*() returned it: a wrong route, a count, ratio
    // or clock that does not follow from the rest, or an empty batch is refused. The batches may differ in size. A probe
    // without an answer has accuracy 0 and so has the minimum. Any of the inputs may be a part of out.
    [[nodiscard]] inline Status summarize_cross_route_recall( const RouteRecallMetrics& full_av,
                                                              const RouteRecallMetrics& audio_probe,
                                                              const RouteRecallMetrics& vision_probe,
                                                              const RouteRecallMetrics& spatial_probe,
                                                              CrossRouteSummary& out ) noexcept
    {
        // The position in the array is the value of AvSdrRouteMode.
        const std::array<const RouteRecallMetrics*, 4u> routes = { &full_av, &audio_probe, &vision_probe, &spatial_probe };
        double sim_time_ms = 0.0;
        double wall_time_ms = 0.0;
        for ( std::size_t i = 0u; i < routes.size(); ++i )
        {
            const RouteRecallMetrics& metrics = *routes[i];
            if ( static_cast<std::size_t>( metrics.route_mode ) != i )
            {
                return make_status( Errc::Invalid, "metrics belong to another route" );
            }
            if ( !detail::is_recall_consistent( metrics ) || !detail::is_clocks_consistent( metrics.clocks ) )
            {
                return make_status( Errc::Invalid, "route metrics empty or inconsistent" );
            }
            sim_time_ms += metrics.clocks.sim_time_ms;
            wall_time_ms += metrics.clocks.wall_time_ms;
        }
        CrossRouteSummary summary {};
        const Status clocks_st = compute_two_clocks( sim_time_ms, wall_time_ms, summary.total_clocks );
        if ( !clocks_st.ok() )
        {
            return clocks_st;
        }
        summary.full_av = full_av;
        summary.audio_probe = audio_probe;
        summary.vision_probe = vision_probe;
        summary.spatial_probe = spatial_probe;
        summary.min_probe_accuracy = std::min( { audio_probe.accuracy_on_answered, vision_probe.accuracy_on_answered,
                                                 spatial_probe.accuracy_on_answered } );
        summary.min_probe_coverage = std::min( { audio_probe.coverage, vision_probe.coverage, spatial_probe.coverage } );
        out = summary;
        return {};
    }
}  // namespace light_ai::training
