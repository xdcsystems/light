// SPDX-License-Identifier: MIT
// include/training/readout_fc.hpp
// Cortical forced-choice readout: picks one of 2 .. 8 classes from the mean activity of the readout groups of a
// Lesson (Tier-0 neurons), or from the 64N intent pool of Col 14 (VLPFC_E), biocore::IntentReadoutHotState.
//
// Scores:
//   score       mean activity of the class, so the size of a group gives no advantage;
//   margin      top1_score - top2_score, in units of activity;
//   confidence  top1_score / sum of the scores of all classes, 0 when every class is silent.
// Outcome of one valid evaluation, the first line that applies:
//   self voice  the robot hears itself and reject_on_self_voice is set: suppressed_self_voice;
//   inhibited   STN brake, or a closed BG speech gate (intent pool only): an abstention;
//   tie         top1_score == top2_score (silence included) or margin < min_margin: an abstention, tie_abstained;
//   unsure      confidence < min_confidence: an abstention;
//   win         decision_ready, the only outcome that sets chosen_class and moves the streak of equal answers.
// Every evaluation counts once: sum( wins ) + abstains + self_voice_suppressed grows by 1 (each counter saturates).
//
// Invariants:
//   isolation   classes never map to BG channels, and nothing at or above kAreaRegistryT0CorticalCount is read;
//   memory      evaluation does not allocate and only reads the intent pool; building a config copies the groups;
//   platform    sums and divisions only, no product that a compiler could fuse: bit-exact on x86_64 and aarch64;
//   outputs     every function leaves its output parameters untouched unless it succeeds.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "core/status.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"

namespace light_ai::training
{
    // The lesson formats live in ::training, which this namespace would otherwise hide.
    using ::training::kMaxClasses;
    using ::training::kMinClasses;
    using ::training::Lesson;

    static_assert( ::training::kValidNeuronLimit == biocore::kAreaRegistryT0CorticalCount );
    static_assert( biocore::kIntentReadoutNodes == biocore::kVlpfcIntentReadoutNeurons );
    static_assert( sizeof( biocore::IntentReadoutHotState ) == biocore::kVlpfcIntentReadoutHotBytes );
    static_assert( kMaxClasses <= biocore::kIntentReadoutNodes );
    static_assert( std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559 );

    // Value of class_to_intent_node for a class without an explicit node.
    inline constexpr uint32_t kIntentNodeUnbound = std::numeric_limits<uint32_t>::max();

    namespace detail
    {
        constexpr std::array<uint32_t, kMaxClasses> make_unbound_intent_nodes() noexcept
        {
            std::array<uint32_t, kMaxClasses> nodes {};
            for ( uint32_t& node : nodes )
            {
                node = kIntentNodeUnbound;
            }
            return nodes;
        }
    }  // namespace detail

    struct ReadoutFcConfig
    {
        uint32_t num_classes { 0u };
        // Tier-0 neurons of each class: groups 0 .. num_classes - 1 in use, the rest empty.
        std::array<std::vector<uint32_t>, kMaxClasses> groups {};
        // All unbound: the nodes of a class are those whose IntentReadoutHotState::intent_class names it.
        // Otherwise one distinct node for each of the classes 0 .. num_classes - 1, and the rest unbound.
        std::array<uint32_t, kMaxClasses> class_to_intent_node { detail::make_unbound_intent_nodes() };
        float min_confidence { 0.0f };         // [0, 1]
        float min_margin { 0.0f };             // >= 0, in units of activity
        uint32_t max_consecutive_same { 0u };  // a longer streak of one class sets sticking_warning; 0: off
        bool reject_on_self_voice { true };
    };

    struct ReadoutFcTelemetry
    {
        std::array<uint32_t, kMaxClasses> wins {};
        uint32_t abstains { 0u };  // tie_abstains included, self_voice_suppressed not
        uint32_t self_voice_suppressed { 0u };
        uint32_t tie_abstains { 0u };
        uint32_t last_class { 0u };  // of the last win; no win yet while consecutive_same is 0
        uint32_t consecutive_same { 0u };
        uint32_t max_consecutive_same_seen { 0u };
    };

    // The scores, margin and confidence describe the activity whatever the outcome was.
    struct ReadoutFcDecision
    {
        uint32_t chosen_class { 0u };  // meaningful only with decision_ready
        float top1_score { 0.0f };
        float top2_score { 0.0f };
        float margin { 0.0f };
        float confidence { 0.0f };
        bool decision_ready { false };
        bool sticking_warning { false };  // diagnostic: the decision stands
        bool suppressed_self_voice { false };
        bool tie_abstained { false };
    };

    static_assert( std::is_trivially_copyable_v<ReadoutFcTelemetry> );
    static_assert( std::is_trivially_copyable_v<ReadoutFcDecision> );

    namespace detail
    {
        enum class ReadoutFcOutcome : uint8_t
        {
            SelfVoice = 0u,
            Inhibited = 1u,
            Tie = 2u,
            Unsure = 3u,
            Win = 4u
        };

        struct ReadoutFcRanking
        {
            uint32_t best_class { 0u };
            ReadoutFcDecision scored {};  // scores, margin and confidence only
        };

        using ReadoutFcScores = std::array<float, kMaxClasses>;

        inline uint32_t saturating_next( uint32_t value ) noexcept
        {
            return value == std::numeric_limits<uint32_t>::max() ? value : value + 1u;
        }

        inline bool is_finite_non_negative( float value ) noexcept
        {
            return std::isfinite( value ) && value >= 0.0f;
        }

        inline ::training::detail::LessonNeuronMask make_sensory_mask() noexcept
        {
            ::training::detail::LessonNeuronMask mask {};
            for ( const ::training::LessonModalitySlice& slice : ::training::kLessonModalitySlices )
            {
                std::fill_n( mask.data() + slice.begin, slice.size(), uint8_t { 1u } );
            }
            return mask;
        }

        inline bool has_intent_nodes( const ReadoutFcConfig& cfg ) noexcept
        {
            return cfg.class_to_intent_node.front() != kIntentNodeUnbound;
        }

        inline Status check_intent_nodes( const ReadoutFcConfig& cfg ) noexcept
        {
            const bool bound = has_intent_nodes( cfg );
            std::array<uint8_t, biocore::kIntentReadoutNodes> taken {};
            for ( uint32_t c = 0u; c < kMaxClasses; ++c )
            {
                const uint32_t node = cfg.class_to_intent_node[c];
                const bool want_node = bound && c < cfg.num_classes;
                if ( ( node != kIntentNodeUnbound ) != want_node )
                {
                    return make_status( Errc::Invalid, "intent nodes do not match num_classes" );
                }
                if ( !want_node )
                {
                    continue;
                }
                if ( node >= taken.size() || taken[node] != 0u )
                {
                    return make_status( Errc::Invalid, "intent node out of range or already in use" );
                }
                taken[node] = 1u;
            }
            return {};
        }

        // Mean of a class: the sum is exact enough in double and cannot overflow, the result is a finite float.
        struct ReadoutFcMean
        {
            void add( float value ) noexcept
            {
                sum += static_cast<double>( value );
                count += 1u;
            }
            float mean() const noexcept { return static_cast<float>( sum / static_cast<double>( count ) ); }

            double sum { 0.0 };
            uint32_t count { 0u };
        };

        // scores: finite and >= 0 for the classes in use. Equal scores rank by the lowest class index.
        inline ReadoutFcRanking rank_scores( const ReadoutFcScores& scores, uint32_t num_classes ) noexcept
        {
            ReadoutFcRanking ranking {};
            double total = static_cast<double>( scores[0u] );
            float second = 0.0f;
            for ( uint32_t c = 1u; c < num_classes; ++c )
            {
                const float best = scores[ranking.best_class];
                total += static_cast<double>( scores[c] );
                second = std::max( second, std::min( best, scores[c] ) );
                ranking.best_class = scores[c] > best ? c : ranking.best_class;
            }
            const float top = scores[ranking.best_class];
            ranking.scored.top1_score = top;
            ranking.scored.top2_score = second;
            ranking.scored.margin = top - second;
            ranking.scored.confidence = total > 0.0 ? static_cast<float>( static_cast<double>( top ) / total ) : 0.0f;
            return ranking;
        }

        // The gates compare the same floats that the decision reports.
        inline ReadoutFcOutcome judge_scores( const ReadoutFcConfig& cfg, const ReadoutFcDecision& scored ) noexcept
        {
            if ( scored.top1_score == scored.top2_score || scored.margin < cfg.min_margin )
            {
                return ReadoutFcOutcome::Tie;
            }
            return scored.confidence < cfg.min_confidence ? ReadoutFcOutcome::Unsure : ReadoutFcOutcome::Win;
        }

        inline void record_win( uint32_t winner, ReadoutFcTelemetry& telemetry ) noexcept
        {
            const bool same = telemetry.last_class == winner;
            telemetry.wins[winner] = saturating_next( telemetry.wins[winner] );
            telemetry.last_class = winner;
            // Before the first win the streak is 0, so either branch starts it at 1.
            telemetry.consecutive_same = same ? saturating_next( telemetry.consecutive_same ) : 1u;
            telemetry.max_consecutive_same_seen = std::max( telemetry.max_consecutive_same_seen, telemetry.consecutive_same );
        }

        // Last step of an evaluation, after every check has passed.
        inline void commit_decision( const ReadoutFcConfig& cfg,
                                     const ReadoutFcScores& scores,
                                     bool self_voice_active,
                                     bool inhibited,
                                     ReadoutFcDecision& out,
                                     ReadoutFcTelemetry& telemetry ) noexcept
        {
            const ReadoutFcRanking ranking = rank_scores( scores, cfg.num_classes );
            ReadoutFcOutcome outcome = inhibited ? ReadoutFcOutcome::Inhibited : judge_scores( cfg, ranking.scored );
            if ( self_voice_active && cfg.reject_on_self_voice )
            {
                outcome = ReadoutFcOutcome::SelfVoice;
            }
            ReadoutFcDecision decision = ranking.scored;
            switch ( outcome )
            {
                case ReadoutFcOutcome::SelfVoice:
                    decision.suppressed_self_voice = true;
                    telemetry.self_voice_suppressed = saturating_next( telemetry.self_voice_suppressed );
                    break;
                case ReadoutFcOutcome::Tie:
                    decision.tie_abstained = true;
                    telemetry.tie_abstains = saturating_next( telemetry.tie_abstains );
                    telemetry.abstains = saturating_next( telemetry.abstains );
                    break;
                case ReadoutFcOutcome::Inhibited:
                case ReadoutFcOutcome::Unsure:
                    telemetry.abstains = saturating_next( telemetry.abstains );
                    break;
                case ReadoutFcOutcome::Win:
                    record_win( ranking.best_class, telemetry );
                    decision.chosen_class = ranking.best_class;
                    decision.decision_ready = true;
                    decision.sticking_warning =
                        cfg.max_consecutive_same > 0u && telemetry.consecutive_same > cfg.max_consecutive_same;
                    break;
            }
            out = decision;
        }

        // Class of every pool node; a value >= num_classes takes no part in the choice.
        inline std::array<uint32_t, biocore::kIntentReadoutNodes> map_intent_nodes(
            const ReadoutFcConfig& cfg,
            const biocore::IntentReadoutHotState& intent_state ) noexcept
        {
            std::array<uint32_t, biocore::kIntentReadoutNodes> node_class {};
            if ( !has_intent_nodes( cfg ) )
            {
                std::copy( intent_state.intent_class.begin(), intent_state.intent_class.end(), node_class.begin() );
                return node_class;
            }
            node_class.fill( kMaxClasses );
            for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
            {
                node_class[cfg.class_to_intent_node[c]] = c;
            }
            return node_class;
        }
    }  // namespace detail

    // num_classes in [2, 8], groups in use exactly for these classes, every readout neuron cortical, used once and
    // outside the whole V2_IT, A1_AUD and PAR_ATT slices, sound intent nodes, finite gates in range.
    [[nodiscard]] inline Status validate_readout_fc_config( const ReadoutFcConfig& cfg ) noexcept
    {
        ::training::detail::LessonNeuronMask taken = detail::make_sensory_mask();
        const Status groups_st = ::training::detail::claim_readout_neurons( cfg.num_classes, cfg.groups, taken );
        if ( !groups_st.ok() )
        {
            return groups_st;
        }
        if ( !detail::is_finite_non_negative( cfg.min_confidence ) || cfg.min_confidence > 1.0f )
        {
            return make_status( Errc::Invalid, "min_confidence out of [0, 1]" );
        }
        if ( !detail::is_finite_non_negative( cfg.min_margin ) )
        {
            return make_status( Errc::Invalid, "min_margin negative or not finite" );
        }
        return detail::check_intent_nodes( cfg );
    }

    // Takes num_classes and the groups from the lesson and every other field from gates, whose own num_classes and
    // groups are ignored. out may be the same object as gates.
    [[nodiscard]] inline Status build_readout_fc_from_lesson( const Lesson& lesson, const ReadoutFcConfig& gates, ReadoutFcConfig& out )
    {
        ReadoutFcConfig cfg = gates;
        cfg.num_classes = lesson.num_classes;
        cfg.groups = lesson.readout_groups;
        const Status st = validate_readout_fc_config( cfg );
        if ( !st.ok() )
        {
            return st;
        }
        out = std::move( cfg );
        return {};
    }

    // t0_activity: one value per Tier-0 neuron, at least the 208 cortical ones, all of them finite. Negative activity
    // counts as 0, as in biocore::intent_readout_step(). Values from index 208 on (BG) are not read.
    [[nodiscard]] inline Status evaluate_readout_fc_scores( const ReadoutFcConfig& cfg,
                                                            const float* t0_activity,
                                                            std::size_t t0_count,
                                                            bool self_voice_active,
                                                            bool stn_brake_fired,
                                                            ReadoutFcDecision& out,
                                                            ReadoutFcTelemetry& telemetry ) noexcept
    {
        const Status cfg_st = validate_readout_fc_config( cfg );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( t0_activity == nullptr || t0_count < biocore::kAreaRegistryT0CorticalCount )
        {
            return make_status( Errc::Invalid, "t0_activity does not cover the cortical neurons" );
        }
        if ( !std::all_of( t0_activity, t0_activity + biocore::kAreaRegistryT0CorticalCount,
                           []( float value ) { return std::isfinite( value ); } ) )
        {
            return make_status( Errc::Invalid, "t0_activity is not finite" );
        }
        detail::ReadoutFcScores scores {};
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            detail::ReadoutFcMean mean {};
            for ( const uint32_t neuron : cfg.groups[c] )
            {
                mean.add( std::max( 0.0f, t0_activity[neuron] ) );
            }
            scores[c] = mean.mean();
        }
        detail::commit_decision( cfg, scores, self_voice_active, stn_brake_fired, out, telemetry );
        return {};
    }

    // The same choice over the intent pool that biocore::intent_readout_step() maintains. Its state must be sound as
    // that function requires (activity finite and >= 0, trace finite), and every class needs at least one node.
    [[nodiscard]] inline Status evaluate_readout_fc_from_intent_state( const ReadoutFcConfig& cfg,
                                                                       const biocore::IntentReadoutHotState& intent_state,
                                                                       bool bg_speech_disinhibited,
                                                                       bool self_voice_active,
                                                                       bool stn_brake_fired,
                                                                       ReadoutFcDecision& out,
                                                                       ReadoutFcTelemetry& telemetry ) noexcept
    {
        const Status cfg_st = validate_readout_fc_config( cfg );
        if ( !cfg_st.ok() )
        {
            return cfg_st;
        }
        if ( !std::all_of( intent_state.activity.begin(), intent_state.activity.end(), detail::is_finite_non_negative ) ||
             !std::all_of( intent_state.trace.begin(), intent_state.trace.end(), []( float value ) { return std::isfinite( value ); } ) )
        {
            return make_status( Errc::Invalid, "intent state is not finite or has negative activity" );
        }
        const std::array<uint32_t, biocore::kIntentReadoutNodes> node_class = detail::map_intent_nodes( cfg, intent_state );
        std::array<detail::ReadoutFcMean, kMaxClasses> means {};
        for ( std::size_t node = 0u; node < node_class.size(); ++node )
        {
            if ( node_class[node] < cfg.num_classes )
            {
                means[node_class[node]].add( intent_state.activity[node] );
            }
        }
        detail::ReadoutFcScores scores {};
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            if ( means[c].count == 0u )
            {
                return make_status( Errc::Invalid, "class without an intent node" );
            }
            scores[c] = means[c].mean();
        }
        detail::commit_decision( cfg, scores, self_voice_active, stn_brake_fired || !bg_speech_disinhibited, out, telemetry );
        return {};
    }
}  // namespace light_ai::training
