// SPDX-License-Identifier: MIT
// tests/test_training_readout_fc.cpp
// Unit tests, golden stream and 40k-case fuzzer for the cortical forced-choice readout (PR-READOUT-FC).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "audio/fast_predictor_head.hpp"
#include "biocore/area_registry.hpp"
#include "biocore/basal_ganglia.hpp"
#include "biocore/modular_cortex_scale.hpp"
#include "check.hpp"
#include "core/crc32c.hpp"
#include "training/av_sdr_bridge.hpp"
#include "training/lesson_format.hpp"
#include "training/lesson_v2_map.hpp"
#include "training/readout_fc.hpp"

namespace
{
    namespace fc = light_ai::training;
    using biocore::IntentReadoutHotState;
    using fc::ReadoutFcConfig;
    using fc::ReadoutFcDecision;
    using fc::ReadoutFcTelemetry;

    // The readout must not grow any frozen ABI.
    static_assert( sizeof( IntentReadoutHotState ) == 768u );
    static_assert( std::is_trivially_copyable_v<IntentReadoutHotState> );
    static_assert( sizeof( light_ai::audio::PairManifest ) == 40u );
    static_assert( offsetof( light_ai::audio::PairManifest, crc32c ) == 36u );
    static_assert( sizeof( biocore::EcRouteFields ) == 8u );
    static_assert( biocore::kAreaRegistryT0CorticalCount == 208u );
    static_assert( biocore::kBgMotorSliceBegin == biocore::kAreaRegistryT0CorticalCount );

    // Without padding, so memcmp compares every field and every float bit for bit.
    static_assert( sizeof( ReadoutFcDecision ) == 24u );
    static_assert( sizeof( ReadoutFcTelemetry ) == 56u );

    static_assert( noexcept( fc::validate_readout_fc_config( std::declval<const ReadoutFcConfig&>() ) ) );
    static_assert( noexcept( fc::evaluate_readout_fc_scores( std::declval<const ReadoutFcConfig&>(),
                                                             nullptr,
                                                             0u,
                                                             false,
                                                             false,
                                                             std::declval<ReadoutFcDecision&>(),
                                                             std::declval<ReadoutFcTelemetry&>() ) ) );
    static_assert( noexcept( fc::evaluate_readout_fc_from_intent_state( std::declval<const ReadoutFcConfig&>(),
                                                                        std::declval<const IntentReadoutHotState&>(),
                                                                        true,
                                                                        false,
                                                                        false,
                                                                        std::declval<ReadoutFcDecision&>(),
                                                                        std::declval<ReadoutFcTelemetry&>() ) ) );
    // build_readout_fc_from_lesson() assigns its output after the last check; the assignment must not fail half-way.
    static_assert( std::is_nothrow_move_assignable_v<ReadoutFcConfig> );

    inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    inline constexpr float kInf = std::numeric_limits<float>::infinity();
    inline constexpr float kFloatMax = std::numeric_limits<float>::max();
    inline constexpr uint32_t kU32Max = std::numeric_limits<uint32_t>::max();

    // Production Tier-0 activity: 208 cortical values, then 48 BG values that the readout must never read.
    using Activity = std::array<float, biocore::kBgMotorSliceEnd>;

    struct Flags
    {
        bool self_voice { false };
        bool stn_brake { false };
        bool disinhibited { true };
    };

    struct Outputs
    {
        ReadoutFcDecision decision {};
        ReadoutFcTelemetry telemetry {};
    };

    template <typename T>
    bool same_bytes( const T& a, const T& b ) noexcept
    {
        static_assert( std::is_trivially_copyable_v<T> );
        return std::memcmp( &a, &b, sizeof( T ) ) == 0;
    }

    // Recognizable values that no success path produces.
    Outputs sentinel_outputs() noexcept
    {
        Outputs outputs {};
        outputs.decision = { 77u, 1.5f, 2.5f, 3.5f, 4.5f, true, true, true, true };
        outputs.telemetry.wins = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u };
        outputs.telemetry.abstains = 9u;
        outputs.telemetry.self_voice_suppressed = 10u;
        outputs.telemetry.tie_abstains = 11u;
        outputs.telemetry.last_class = 12u;
        outputs.telemetry.consecutive_same = 13u;
        outputs.telemetry.max_consecutive_same_seen = 14u;
        return outputs;
    }

    bool is_untouched( const Outputs& outputs ) noexcept
    {
        const Outputs want = sentinel_outputs();
        return same_bytes( outputs.decision, want.decision ) && same_bytes( outputs.telemetry, want.telemetry );
    }

    Activity make_activity() noexcept
    {
        Activity activity {};
        std::fill( activity.begin() + biocore::kAreaRegistryT0CorticalCount, activity.end(), kNaN );
        return activity;
    }

    void set_group( Activity& activity, const std::vector<uint32_t>& group, float value )
    {
        for ( const uint32_t neuron : group )
        {
            activity[neuron] = value;
        }
    }

    // Class 0: 2 neurons, class 1: 4 neurons, class 2: 1 neuron.
    ReadoutFcConfig make_config()
    {
        ReadoutFcConfig cfg {};
        cfg.num_classes = 3u;
        cfg.groups[0u] = { 200u, 201u };
        cfg.groups[1u] = { 202u, 203u, 0u, 207u };
        cfg.groups[2u] = { 60u };
        return cfg;
    }

    Activity make_activity( const ReadoutFcConfig& cfg, const std::vector<float>& levels )
    {
        Activity activity = make_activity();
        for ( std::size_t c = 0u; c < levels.size(); ++c )
        {
            set_group( activity, cfg.groups[c], levels[c] );
        }
        return activity;
    }

    IntentReadoutHotState make_intent_state( const std::vector<float>& levels ) noexcept
    {
        IntentReadoutHotState state {};
        biocore::intent_readout_reset( state );
        std::copy( levels.begin(), levels.end(), state.activity.begin() );
        return state;
    }

    Status evaluate( const ReadoutFcConfig& cfg, const Activity& activity, const Flags& flags, Outputs& outputs ) noexcept
    {
        return fc::evaluate_readout_fc_scores( cfg, activity.data(), activity.size(), flags.self_voice, flags.stn_brake,
                                               outputs.decision, outputs.telemetry );
    }

    Status evaluate( const ReadoutFcConfig& cfg, const IntentReadoutHotState& state, const Flags& flags, Outputs& outputs ) noexcept
    {
        return fc::evaluate_readout_fc_from_intent_state( cfg, state, flags.disinhibited, flags.self_voice, flags.stn_brake,
                                                          outputs.decision, outputs.telemetry );
    }

    template <typename Source>
    bool is_rejected( const ReadoutFcConfig& cfg, const Source& source )
    {
        Outputs outputs = sentinel_outputs();
        return evaluate( cfg, source, {}, outputs ).code() == Errc::Invalid && is_untouched( outputs );
    }

    uint32_t total_wins( const ReadoutFcTelemetry& telemetry ) noexcept
    {
        return std::accumulate( telemetry.wins.begin(), telemetry.wins.end(), 0u );
    }

    // decision_ready, sticking_warning, suppressed_self_voice, tie_abstained as bits 0 .. 3.
    uint32_t flag_bits( const ReadoutFcDecision& decision ) noexcept
    {
        return ( decision.decision_ready ? 1u : 0u ) | ( decision.sticking_warning ? 2u : 0u ) |
               ( decision.suppressed_self_voice ? 4u : 0u ) | ( decision.tie_abstained ? 8u : 0u );
    }

    inline constexpr uint32_t kAbstained = 0u;
    inline constexpr uint32_t kReady = 1u;
    inline constexpr uint32_t kReadySticking = 3u;
    inline constexpr uint32_t kSelfVoice = 4u;
    inline constexpr uint32_t kTie = 8u;

    template <typename Target>
    struct Defect
    {
        const char* name;
        void ( *apply )( Target& target );
    };

    // One defect each; the validator and both evaluations must refuse every one of them.
    inline constexpr std::array<Defect<ReadoutFcConfig>, 45u> kConfigDefects = { {
        { "0 classes", []( ReadoutFcConfig& c ) { c.num_classes = 0u; } },
        { "1 class", []( ReadoutFcConfig& c ) { c.num_classes = 1u; } },
        { "9 classes", []( ReadoutFcConfig& c ) { c.num_classes = 9u; } },
        { "huge class count", []( ReadoutFcConfig& c ) { c.num_classes = kU32Max; } },
        { "0 classes, no groups", []( ReadoutFcConfig& c ) { c = ReadoutFcConfig {}; } },
        { "1 class, 1 group", []( ReadoutFcConfig& c ) {
             c.num_classes = 1u;
             c.groups[1u].clear();
             c.groups[2u].clear();
         } },
        { "9 classes, all groups", []( ReadoutFcConfig& c ) {
             c.num_classes = 9u;
             for ( uint32_t i = 3u; i < fc::kMaxClasses; ++i )
             {
                 c.groups[i] = { 180u + i };
             }
         } },
        { "class without a group", []( ReadoutFcConfig& c ) { c.num_classes = 4u; } },
        { "group not in use", []( ReadoutFcConfig& c ) { c.num_classes = 2u; } },
        { "group 7 not in use", []( ReadoutFcConfig& c ) { c.groups[7u] = { 204u }; } },
        { "empty group 0", []( ReadoutFcConfig& c ) { c.groups[0u].clear(); } },
        { "empty last group", []( ReadoutFcConfig& c ) { c.groups[2u].clear(); } },
        { "neuron 208", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( 208u ); } },
        { "neuron 255", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( 255u ); } },
        { "neuron 2^32-1", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( kU32Max ); } },
        { "neuron repeated in a group", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( 203u ); } },
        { "neuron in two groups", []( ReadoutFcConfig& c ) { c.groups[2u].push_back( 200u ); } },
        { "V2_IT first", []( ReadoutFcConfig& c ) { c.groups[0u].push_back( 24u ); } },
        { "V2_IT last", []( ReadoutFcConfig& c ) { c.groups[0u].push_back( 43u ); } },
        { "A1_AUD first", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( 44u ); } },
        { "A1_AUD last", []( ReadoutFcConfig& c ) { c.groups[1u].push_back( 59u ); } },
        { "PAR_ATT first", []( ReadoutFcConfig& c ) { c.groups[2u].push_back( 92u ); } },
        { "PAR_ATT last", []( ReadoutFcConfig& c ) { c.groups[2u].push_back( 107u ); } },
        { "confidence NaN", []( ReadoutFcConfig& c ) { c.min_confidence = kNaN; } },
        { "confidence inf", []( ReadoutFcConfig& c ) { c.min_confidence = kInf; } },
        { "confidence -inf", []( ReadoutFcConfig& c ) { c.min_confidence = -kInf; } },
        { "confidence negative", []( ReadoutFcConfig& c ) { c.min_confidence = -0.001f; } },
        { "confidence over 1", []( ReadoutFcConfig& c ) { c.min_confidence = 1.0f + std::numeric_limits<float>::epsilon(); } },
        { "margin NaN", []( ReadoutFcConfig& c ) { c.min_margin = kNaN; } },
        { "margin inf", []( ReadoutFcConfig& c ) { c.min_margin = kInf; } },
        { "margin -inf", []( ReadoutFcConfig& c ) { c.min_margin = -kInf; } },
        { "margin negative", []( ReadoutFcConfig& c ) { c.min_margin = -0.001f; } },
        { "node for class 0 only", []( ReadoutFcConfig& c ) { c.class_to_intent_node[0u] = 5u; } },
        { "node for class 1 only", []( ReadoutFcConfig& c ) { c.class_to_intent_node[1u] = 5u; } },
        { "node for the last class missing", []( ReadoutFcConfig& c ) {
             c.class_to_intent_node[0u] = 5u;
             c.class_to_intent_node[1u] = 6u;
         } },
        { "node for an unused class", []( ReadoutFcConfig& c ) { c.class_to_intent_node[3u] = 5u; } },
        { "nodes past num_classes", []( ReadoutFcConfig& c ) { c.class_to_intent_node = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u }; } },
        { "node 64", []( ReadoutFcConfig& c ) {
             c.class_to_intent_node[0u] = 64u;
             c.class_to_intent_node[1u] = 6u;
             c.class_to_intent_node[2u] = 7u;
         } },
        { "last node 64", []( ReadoutFcConfig& c ) {
             c.class_to_intent_node[0u] = 5u;
             c.class_to_intent_node[1u] = 6u;
             c.class_to_intent_node[2u] = 64u;
         } },
        { "node 2^32-2", []( ReadoutFcConfig& c ) {
             c.class_to_intent_node[0u] = kU32Max - 1u;
             c.class_to_intent_node[1u] = 6u;
             c.class_to_intent_node[2u] = 7u;
         } },
        { "node repeated", []( ReadoutFcConfig& c ) {
             c.class_to_intent_node[0u] = 5u;
             c.class_to_intent_node[1u] = 6u;
             c.class_to_intent_node[2u] = 5u;
         } },
        { "all groups empty", []( ReadoutFcConfig& c ) { c.groups = {}; } },
        { "first group moved to 7", []( ReadoutFcConfig& c ) { std::swap( c.groups[0u], c.groups[7u] ); } },
        { "sensory group", []( ReadoutFcConfig& c ) { c.groups[2u] = { 30u }; } },
        { "BG group", []( ReadoutFcConfig& c ) { c.groups[2u] = { 210u }; } },
    } };

    struct ActivityDefect
    {
        const char* name;
        uint32_t neuron;
        float value;
    };

    // One bad value each: in readout, sensory and unused cortical neurons.
    inline constexpr std::array<ActivityDefect, 8u> kActivityDefects = { {
        { "readout NaN", 200u, kNaN },
        { "readout inf", 201u, kInf },
        { "readout -inf", 60u, -kInf },
        { "first neuron NaN", 0u, kNaN },
        { "last cortical neuron NaN", 207u, kNaN },
        { "sensory neuron NaN", 30u, kNaN },
        { "unused neuron inf", 150u, kInf },
        { "unused neuron -inf", 150u, -kInf },
    } };

    inline constexpr std::array<Defect<IntentReadoutHotState>, 11u> kIntentDefects = { {
        { "activity NaN", []( IntentReadoutHotState& s ) { s.activity[1u] = kNaN; } },
        { "activity inf", []( IntentReadoutHotState& s ) { s.activity[0u] = kInf; } },
        { "activity -inf", []( IntentReadoutHotState& s ) { s.activity[0u] = -kInf; } },
        { "activity negative", []( IntentReadoutHotState& s ) { s.activity[2u] = -0.1f; } },
        { "unused activity NaN", []( IntentReadoutHotState& s ) { s.activity[63u] = kNaN; } },
        { "unused activity negative", []( IntentReadoutHotState& s ) { s.activity[63u] = -0.1f; } },
        { "trace NaN", []( IntentReadoutHotState& s ) { s.trace[0u] = kNaN; } },
        { "trace inf", []( IntentReadoutHotState& s ) { s.trace[63u] = kInf; } },
        { "trace -inf", []( IntentReadoutHotState& s ) { s.trace[63u] = -kInf; } },
        { "class 2 without a node", []( IntentReadoutHotState& s ) { s.intent_class[2u] = 3u; } },
        { "no labels", []( IntentReadoutHotState& s ) { s.intent_class.fill( 0xFFFFu ); } },
    } };

    void expect_named( TestRun& t, bool ok, const char* name )
    {
        CHECK_STR_EQ( t, ok ? std::string() : std::string( name ), "" );
    }

    void test_config_validation( TestRun& t )
    {
        const ReadoutFcConfig good = make_config();
        const Activity activity = make_activity( good, { 0.5f, 0.25f, 0.125f } );
        const IntentReadoutHotState state = make_intent_state( { 0.5f, 0.25f, 0.125f } );
        CHECK( t, fc::validate_readout_fc_config( good ).ok() );
        CHECK( t, !is_rejected( good, activity ) );
        CHECK( t, !is_rejected( good, state ) );
        for ( const Defect<ReadoutFcConfig>& defect : kConfigDefects )
        {
            ReadoutFcConfig cfg = good;
            defect.apply( cfg );
            expect_named( t, fc::validate_readout_fc_config( cfg ).code() == Errc::Invalid, defect.name );
            expect_named( t, is_rejected( cfg, activity ) && is_rejected( cfg, state ), defect.name );
        }
    }

    void test_config_limits( TestRun& t )
    {
        for ( const uint32_t classes : { 2u, 8u } )
        {
            ReadoutFcConfig cfg {};
            cfg.num_classes = classes;
            for ( uint32_t c = 0u; c < classes; ++c )
            {
                cfg.groups[c] = { 200u + c };
                cfg.class_to_intent_node[c] = 63u - c;
            }
            CHECK( t, fc::validate_readout_fc_config( cfg ).ok() );
            // The highest class can win on both paths.
            Outputs outputs {};
            Activity activity = make_activity();
            activity[200u + classes - 1u] = 1.0f;
            CHECK( t, evaluate( cfg, activity, {}, outputs ).ok() );
            CHECK_EQ( t, outputs.decision.chosen_class, classes - 1u );
            IntentReadoutHotState state = make_intent_state( {} );
            state.activity[64u - classes] = 1.0f;
            CHECK( t, evaluate( cfg, state, {}, outputs ).ok() );
            CHECK_EQ( t, outputs.decision.chosen_class, classes - 1u );
            CHECK_EQ( t, outputs.telemetry.wins[classes - 1u], 2u );
        }
        // Every neuron outside the sensory slices is a legal readout.
        ReadoutFcConfig cfg {};
        cfg.num_classes = 2u;
        for ( uint32_t neuron = 0u; neuron < 208u; ++neuron )
        {
            const bool sensory = ( neuron >= 24u && neuron < 60u ) || ( neuron >= 92u && neuron < 108u );
            if ( !sensory )
            {
                cfg.groups[neuron % 2u].push_back( neuron );
            }
        }
        cfg.min_confidence = 1.0f;
        cfg.min_margin = kFloatMax;
        cfg.max_consecutive_same = kU32Max;
        CHECK_EQ( t, cfg.groups[0u].size() + cfg.groups[1u].size(), std::size_t { 156u } );
        CHECK( t, fc::validate_readout_fc_config( cfg ).ok() );
    }

    void test_input_defects( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const Activity good = make_activity( cfg, { 0.5f, 0.25f, 0.125f } );
        for ( const ActivityDefect& defect : kActivityDefects )
        {
            Activity activity = good;
            activity[defect.neuron] = defect.value;
            expect_named( t, is_rejected( cfg, activity ), defect.name );
        }
        for ( const Defect<IntentReadoutHotState>& defect : kIntentDefects )
        {
            IntentReadoutHotState state = make_intent_state( { 0.5f, 0.25f, 0.125f } );
            defect.apply( state );
            expect_named( t, is_rejected( cfg, state ), defect.name );
        }
        // A short or missing buffer; 208 values are enough.
        for ( const std::size_t count : { std::size_t { 0u }, std::size_t { 204u }, std::size_t { 207u } } )
        {
            Outputs outputs = sentinel_outputs();
            CHECK( t, fc::evaluate_readout_fc_scores( cfg, good.data(), count, false, false, outputs.decision, outputs.telemetry )
                              .code() == Errc::Invalid );
            CHECK( t, is_untouched( outputs ) );
        }
        Outputs outputs = sentinel_outputs();
        CHECK( t, !fc::evaluate_readout_fc_scores( cfg, nullptr, 208u, false, false, outputs.decision, outputs.telemetry ).ok() );
        CHECK( t, is_untouched( outputs ) );
        // Invalid input is refused before the self-voice and brake gates could count it.
        Activity bad = good;
        bad[200u] = kNaN;
        CHECK( t, !evaluate( cfg, bad, { true, true, false }, outputs ).ok() );
        CHECK( t, is_untouched( outputs ) );
    }

    // Exactly 208 values on the heap, where ASan sees a read past them, give the same decision as 256 with NaN in BG.
    void test_bg_is_not_read( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        const Activity activity = make_activity( cfg, { 0.1f, 0.7f, 0.3f } );
        const std::vector<float> cortical( activity.begin(), activity.begin() + 208 );
        Outputs full {};
        Outputs exact {};
        CHECK( t, evaluate( cfg, activity, {}, full ).ok() );
        CHECK( t, fc::evaluate_readout_fc_scores( cfg, cortical.data(), cortical.size(), false, false, exact.decision, exact.telemetry )
                      .ok() );
        CHECK( t, same_bytes( full.decision, exact.decision ) );
        CHECK_EQ( t, full.decision.chosen_class, 1u );
    }

    void test_scores( TestRun& t )
    {
        // 2 neurons at 0.8 beat 4 neurons at 0.5, although the sum of the 4 is larger.
        ReadoutFcConfig cfg {};
        cfg.num_classes = 2u;
        cfg.groups[0u] = { 200u, 201u, 202u, 203u };
        cfg.groups[1u] = { 204u, 205u };
        Outputs outputs {};
        CHECK( t, evaluate( cfg, make_activity( cfg, { 0.5f, 0.8f } ), {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.decision.chosen_class, 1u );
        CHECK_EQ( t, outputs.decision.top1_score, 0.8f );
        CHECK_EQ( t, outputs.decision.top2_score, 0.5f );
        CHECK_EQ( t, outputs.decision.margin, 0.8f - 0.5f );
        CHECK_NEAR( t, outputs.decision.confidence, 0.8 / 1.3, 1e-7 );

        // The mean of unequal values, and the runner-up in any position.
        const ReadoutFcConfig three = make_config();
        Activity activity = make_activity( three, { 0.0f, 0.0f, 0.5f } );
        activity[200u] = 1.0f;
        activity[201u] = 0.5f;
        CHECK( t, evaluate( three, activity, {}, outputs ).ok() );
        CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        CHECK_EQ( t, outputs.decision.top1_score, 0.75f );
        CHECK_EQ( t, outputs.decision.top2_score, 0.5f );
        CHECK_EQ( t, outputs.decision.confidence, 0.6f );

        // Negative activity counts as 0 and does not lower the mean of its group.
        activity[201u] = -5.0f;
        CHECK( t, evaluate( three, activity, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kTie );
        CHECK_EQ( t, outputs.decision.top1_score, 0.5f );

        // The largest floats neither overflow nor lose the winner.
        CHECK( t, evaluate( three, make_activity( three, { kFloatMax, kFloatMax / 2.0f, kFloatMax } ), {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kTie );
        CHECK( t, evaluate( three, make_activity( three, { 0.0f, kFloatMax, kFloatMax / 2.0f } ), {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.decision.top1_score, kFloatMax );
        CHECK_NEAR( t, outputs.decision.confidence, 2.0 / 3.0, 1e-7 );

        // The smallest subnormal is still an answer.
        const float tiny = std::numeric_limits<float>::denorm_min();
        CHECK( t, evaluate( three, make_activity( three, { 0.0f, 0.0f, tiny } ), {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.decision.margin, tiny );
        CHECK_EQ( t, outputs.decision.confidence, 1.0f );
    }

    void test_ties_and_gates( TestRun& t )
    {
        ReadoutFcConfig cfg = make_config();
        Outputs outputs {};
        // Equal scores never fall to the lowest index, with min_margin 0 too; silence is such a tie.
        for ( const std::vector<float>& levels : { std::vector<float> { 0.1f, 0.1f, 0.0f }, { 0.0f, 0.1f, 0.1f }, { 0.0f, 0.0f, 0.0f } } )
        {
            CHECK( t, evaluate( cfg, make_activity( cfg, levels ), {}, outputs ).ok() );
            CHECK_EQ( t, flag_bits( outputs.decision ), kTie );
            CHECK_EQ( t, outputs.decision.margin, 0.0f );
            CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        }
        CHECK_EQ( t, outputs.decision.confidence, 0.0f );
        CHECK_EQ( t, outputs.telemetry.tie_abstains, 3u );
        CHECK_EQ( t, outputs.telemetry.abstains, 3u );

        // margin == min_margin passes, the next float above it does not.
        const Activity close = make_activity( cfg, { 0.5f, 0.75f, 0.0f } );
        cfg.min_margin = 0.25f;
        CHECK( t, evaluate( cfg, close, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        cfg.min_margin = std::nextafter( 0.25f, 1.0f );
        CHECK( t, evaluate( cfg, close, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kTie );
        CHECK_EQ( t, outputs.decision.margin, 0.25f );

        // confidence 0.75 / 1.25 == 0.6f passes at the limit; below it the abstention is not a tie.
        cfg.min_margin = 0.0f;
        cfg.min_confidence = 0.6f;
        CHECK( t, evaluate( cfg, close, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        cfg.min_confidence = std::nextafter( 0.6f, 1.0f );
        CHECK( t, evaluate( cfg, close, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kAbstained );
        CHECK_EQ( t, outputs.telemetry.abstains, 5u );
        CHECK_EQ( t, outputs.telemetry.tie_abstains, 4u );
        CHECK_EQ( t, outputs.telemetry.wins[1u], 2u );
        CHECK_EQ( t, total_wins( outputs.telemetry ), 2u );
    }

    template <typename Source>
    void check_suppression( TestRun& t, ReadoutFcConfig cfg, const Source& source )
    {
        Outputs outputs {};
        CHECK( t, evaluate( cfg, source, { true, false, true }, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kSelfVoice );
        CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        CHECK_EQ( t, outputs.decision.top1_score, 0.5f );  // the scores stay visible for diagnosis
        // Self voice comes before the brake and is no abstention.
        CHECK( t, evaluate( cfg, source, { true, true, false }, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kSelfVoice );
        CHECK_EQ( t, outputs.telemetry.self_voice_suppressed, 2u );
        CHECK_EQ( t, outputs.telemetry.abstains, 0u );

        CHECK( t, evaluate( cfg, source, { false, true, true }, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kAbstained );
        CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        CHECK_EQ( t, outputs.telemetry.abstains, 1u );
        CHECK_EQ( t, total_wins( outputs.telemetry ), 0u );
        CHECK_EQ( t, outputs.telemetry.consecutive_same, 0u );

        cfg.reject_on_self_voice = false;
        CHECK( t, evaluate( cfg, source, { true, false, true }, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.decision.chosen_class, 2u );
        CHECK_EQ( t, outputs.telemetry.self_voice_suppressed, 2u );
        CHECK_EQ( t, total_wins( outputs.telemetry ), 1u );
    }

    void test_suppression( TestRun& t )
    {
        const ReadoutFcConfig cfg = make_config();
        check_suppression( t, cfg, make_activity( cfg, { 0.25f, 0.125f, 0.5f } ) );
        check_suppression( t, cfg, make_intent_state( { 0.25f, 0.125f, 0.5f } ) );
        CHECK( t, ReadoutFcConfig {}.reject_on_self_voice );

        // A closed BG speech gate inhibits like the brake, and a tie under it is not reported as one.
        Outputs outputs {};
        CHECK( t, evaluate( cfg, make_intent_state( { 0.5f, 0.5f } ), { false, false, false }, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kAbstained );
        CHECK_EQ( t, outputs.telemetry.abstains, 1u );
        CHECK_EQ( t, outputs.telemetry.tie_abstains, 0u );
    }

    void test_streak( TestRun& t )
    {
        ReadoutFcConfig cfg = make_config();
        cfg.max_consecutive_same = 2u;
        const Activity zero = make_activity( cfg, { 1.0f, 0.0f, 0.0f } );
        const Activity two = make_activity( cfg, { 0.0f, 0.0f, 1.0f } );
        const Activity silent = make_activity();
        Outputs outputs {};
        // Class 0 first: the initial last_class 0 is not a win.
        CHECK( t, evaluate( cfg, zero, {}, outputs ).ok() );
        CHECK_EQ( t, outputs.telemetry.consecutive_same, 1u );
        CHECK( t, evaluate( cfg, zero, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        // Abstentions and self voice neither extend nor break the streak.
        CHECK( t, evaluate( cfg, silent, {}, outputs ).ok() );
        CHECK( t, evaluate( cfg, two, { true, false, true }, outputs ).ok() );
        CHECK( t, evaluate( cfg, two, { false, true, true }, outputs ).ok() );
        CHECK_EQ( t, outputs.telemetry.consecutive_same, 2u );
        // The third answer exceeds the limit: a warning, and the decision stands.
        CHECK( t, evaluate( cfg, zero, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReadySticking );
        CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        CHECK_EQ( t, outputs.telemetry.consecutive_same, 3u );
        // Another class starts a new streak; the maximum stays.
        CHECK( t, evaluate( cfg, two, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.telemetry.last_class, 2u );
        CHECK_EQ( t, outputs.telemetry.consecutive_same, 1u );
        CHECK_EQ( t, outputs.telemetry.max_consecutive_same_seen, 3u );
        CHECK_EQ( t, outputs.telemetry.wins[0u], 3u );
        CHECK_EQ( t, outputs.telemetry.wins[2u], 1u );

        // 0 turns the warning off.
        cfg.max_consecutive_same = 0u;
        outputs.telemetry.consecutive_same = 1000u;
        CHECK( t, evaluate( cfg, two, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
    }

    void test_saturation( TestRun& t )
    {
        ReadoutFcConfig cfg = make_config();
        cfg.max_consecutive_same = kU32Max - 1u;
        Outputs outputs {};
        outputs.telemetry.wins.fill( kU32Max - 1u );
        outputs.telemetry.abstains = kU32Max - 1u;
        outputs.telemetry.self_voice_suppressed = kU32Max - 1u;
        outputs.telemetry.tie_abstains = kU32Max - 1u;
        outputs.telemetry.last_class = 1u;
        outputs.telemetry.consecutive_same = kU32Max - 1u;
        outputs.telemetry.max_consecutive_same_seen = kU32Max - 1u;
        for ( uint32_t round = 0u; round < 2u; ++round )
        {
            CHECK( t, evaluate( cfg, make_activity( cfg, { 0.0f, 1.0f, 0.0f } ), {}, outputs ).ok() );
            CHECK_EQ( t, flag_bits( outputs.decision ), kReadySticking );
            CHECK( t, evaluate( cfg, make_activity(), {}, outputs ).ok() );
            CHECK( t, evaluate( cfg, make_activity(), { true, false, true }, outputs ).ok() );
            CHECK_EQ( t, outputs.telemetry.wins[1u], kU32Max );
            CHECK_EQ( t, outputs.telemetry.abstains, kU32Max );
            CHECK_EQ( t, outputs.telemetry.self_voice_suppressed, kU32Max );
            CHECK_EQ( t, outputs.telemetry.tie_abstains, kU32Max );
            CHECK_EQ( t, outputs.telemetry.consecutive_same, kU32Max );
            CHECK_EQ( t, outputs.telemetry.max_consecutive_same_seen, kU32Max );
        }
        CHECK_EQ( t, outputs.telemetry.wins[0u], kU32Max - 1u );
    }

    void test_intent_pool( TestRun& t )
    {
        // Spikes of VLPFC_E through the real pool step: node = id % 64, class = label of the node.
        ReadoutFcConfig cfg = make_config();
        IntentReadoutHotState state {};
        biocore::intent_readout_reset( state );
        const std::array<uint32_t, 4u> spikes = { 1u, 65u, 129u, 2u };
        const std::array<float, biocore::kIntentReadoutT0SliceLen> slice {};
        biocore::IntentReadoutOutput pool {};
        CHECK( t, biocore::intent_readout_step( state, spikes.data(), spikes.size(), 16384u, slice, true, false, 0.5f, pool ).ok() );
        const IntentReadoutHotState before = state;
        Outputs outputs {};
        CHECK( t, evaluate( cfg, state, {}, outputs ).ok() );
        CHECK_EQ( t, flag_bits( outputs.decision ), kReady );
        CHECK_EQ( t, outputs.decision.chosen_class, static_cast<uint32_t>( pool.top_intent_class ) );
        CHECK_EQ( t, outputs.decision.chosen_class, 1u );
        CHECK_EQ( t, outputs.decision.top1_score, 3.0f );
        CHECK_EQ( t, outputs.decision.confidence, pool.confidence );
        CHECK( t, same_bytes( state, before ) );

        // Explicit nodes override the labels; the other nodes, however active, take no part.
        IntentReadoutHotState spread = make_intent_state( { 9.0f, 9.0f, 9.0f } );
        cfg.class_to_intent_node[0u] = 63u;
        cfg.class_to_intent_node[1u] = 10u;
        cfg.class_to_intent_node[2u] = 31u;
        spread.activity[63u] = 0.5f;
        spread.activity[10u] = 0.25f;
        spread.activity[31u] = 0.25f;
        spread.intent_class.fill( 0xFFFFu );
        CHECK( t, evaluate( cfg, spread, {}, outputs ).ok() );
        CHECK_EQ( t, outputs.decision.chosen_class, 0u );
        CHECK_EQ( t, outputs.decision.confidence, 0.5f );

        // Several nodes with one label: their mean counts, not their number.
        cfg.class_to_intent_node = ReadoutFcConfig {}.class_to_intent_node;
        IntentReadoutHotState labelled = make_intent_state( {} );
        labelled.intent_class.fill( 0u );
        labelled.activity.fill( 0.5f );
        labelled.intent_class[40u] = 1u;
        labelled.intent_class[41u] = 2u;
        labelled.activity[41u] = 0.75f;
        CHECK( t, evaluate( cfg, labelled, {}, outputs ).ok() );
        CHECK_EQ( t, outputs.decision.chosen_class, 2u );
        CHECK_EQ( t, outputs.decision.top1_score, 0.75f );
        CHECK_EQ( t, outputs.decision.top2_score, 0.5f );
    }

    std::string finish_lesson( std::string body )
    {
        const auto records = static_cast<uint32_t>( std::count( body.begin(), body.end(), '\n' ) );
        const auto hex = ::training::detail::crc_to_hex( core::crc32c( body.data(), body.size() ) );
        body += "E," + std::to_string( records ) + "," + hex.data() + "\n";
        return body;
    }

    ::training::Lesson parse_lesson( TestRun& t )
    {
        const std::string text = finish_lesson(
            "H,format,1\nH,lesson_seq,1\nH,phase,1\nH,base_generation,0\n"
            "H,base_sha256,0000000000000000000000000000000000000000000000000000000000000000\n"
            "H,base_crc32c,00000000\nH,seed,1\nH,da_abs_q16,16384\nH,margin_spikes,2\nH,stim_ticks,100\n"
            "H,resp_begin,100\nH,resp_end,200\nH,trial_ticks,300\n"
            "R,0,200\nR,0,201\nR,1,202\nR,1,203\nR,1,204\n"
            "P,0,24,10\nP,1,44,10\nT,0,0,0\nT,1,1,1\n" );
        ::training::Lesson lesson {};
        CHECK( t, ::training::parse_lesson_v1( text, lesson ).ok() );
        return lesson;
    }

    bool configs_equal( const ReadoutFcConfig& a, const ReadoutFcConfig& b )
    {
        return a.num_classes == b.num_classes && a.groups == b.groups && a.class_to_intent_node == b.class_to_intent_node &&
               same_bytes( a.min_confidence, b.min_confidence ) && same_bytes( a.min_margin, b.min_margin ) &&
               a.max_consecutive_same == b.max_consecutive_same && a.reject_on_self_voice == b.reject_on_self_voice;
    }

    bool is_build_rejected( const ::training::Lesson& lesson, const ReadoutFcConfig& gates )
    {
        ReadoutFcConfig out = make_config();
        out.max_consecutive_same = 99u;
        const ReadoutFcConfig before = out;
        return fc::build_readout_fc_from_lesson( lesson, gates, out ).code() == Errc::Invalid && configs_equal( out, before );
    }

    void test_build_from_lesson( TestRun& t )
    {
        const ::training::Lesson lesson = parse_lesson( t );
        ReadoutFcConfig gates {};
        gates.min_confidence = 0.5f;
        gates.min_margin = 0.125f;
        gates.max_consecutive_same = 7u;
        gates.reject_on_self_voice = false;
        gates.class_to_intent_node[0u] = 8u;
        gates.class_to_intent_node[1u] = 9u;
        ReadoutFcConfig want = gates;
        want.num_classes = 2u;
        want.groups[0u] = { 200u, 201u };
        want.groups[1u] = { 202u, 203u, 204u };
        ReadoutFcConfig cfg {};
        CHECK( t, fc::build_readout_fc_from_lesson( lesson, gates, cfg ).ok() );
        CHECK( t, configs_equal( cfg, want ) );
        CHECK( t, fc::build_readout_fc_from_lesson( lesson, gates, gates ).ok() );
        CHECK( t, configs_equal( gates, want ) );

        Outputs outputs {};
        CHECK( t, evaluate( cfg, make_activity( cfg, { 0.25f, 0.5f } ), {}, outputs ).ok() );
        CHECK_EQ( t, outputs.decision.chosen_class, 1u );

        // Lesson v1 accepts a readout in a sensory slice; the forced-choice readout does not.
        ::training::Lesson bad = lesson;
        bad.readout_groups[1u].push_back( 30u );
        CHECK( t, is_build_rejected( bad, gates ) );
        bad = lesson;
        bad.readout_groups[1u].push_back( 208u );
        CHECK( t, is_build_rejected( bad, gates ) );
        bad = lesson;
        bad.num_classes = 3u;
        CHECK( t, is_build_rejected( bad, gates ) );
        CHECK( t, is_build_rejected( ::training::Lesson {}, gates ) );
        gates.min_margin = kNaN;
        CHECK( t, is_build_rejected( lesson, gates ) );
    }

    // Clips -> av_sdr_bridge -> lesson -> readout config; for each trial its class drives its own group.
    void test_av_bridge_chain( TestRun& t )
    {
        ::training::LessonV2SlotMap map {};
        CHECK( t, ::training::build_lesson_v2_slot_map( 20270101u, 20u, 16u, 16u, map ).ok() );
        ::training::AvSdrBridgeConfig bridge {};
        bridge.header = parse_lesson( t ).header;
        bridge.num_classes = 3u;
        bridge.readout_groups[0u] = { 200u, 201u };
        bridge.readout_groups[1u] = { 202u, 203u };
        bridge.readout_groups[2u] = { 196u, 197u, 198u, 199u };
        std::vector<::training::AvSdrClip> clips( 3u );
        for ( uint32_t i = 0u; i < clips.size(); ++i )
        {
            clips[i].clip_id = i;
            clips[i].class_id = 2u - i;
            clips[i].has_audio = true;
            clips[i].audio_sdr.bits[0u] = uint64_t { 3u } << i;
            clips[i].audio_sdr.active_count = 2u;
        }
        ::training::Lesson lesson {};
        CHECK( t, ::training::build_av_sdr_lesson( bridge, map, clips, lesson ).ok() );
        ReadoutFcConfig cfg {};
        CHECK( t, fc::build_readout_fc_from_lesson( lesson, {}, cfg ).ok() );
        CHECK( t, cfg.groups == bridge.readout_groups );

        Outputs outputs {};
        for ( const ::training::LessonTrial& trial : lesson.trials )
        {
            Activity activity = make_activity( cfg, { 0.1f, 0.1f, 0.1f } );
            // Stimulus neurons are far more active and must not matter.
            for ( const ::training::LessonCurrent& current : lesson.find_pattern( trial.pattern_id )->currents )
            {
                activity[current.neuron] = 100.0f;
            }
            set_group( activity, cfg.groups[trial.class_id], 0.4f );
            CHECK( t, evaluate( cfg, activity, {}, outputs ).ok() );
            CHECK( t, outputs.decision.decision_ready );
            CHECK_EQ( t, outputs.decision.chosen_class, trial.class_id );
            CHECK_EQ( t, outputs.decision.top1_score, 0.4f );
        }
        CHECK_EQ( t, total_wins( outputs.telemetry ), 3u );
        CHECK_EQ( t, outputs.telemetry.max_consecutive_same_seen, 1u );
    }

    uint64_t next_xorshift64( uint64_t& state ) noexcept
    {
        state ^= state << 13u;
        state ^= state >> 7u;
        state ^= state << 17u;
        return state;
    }

    uint32_t draw( uint64_t& rng, uint32_t bound ) noexcept
    {
        return static_cast<uint32_t>( next_xorshift64( rng ) % bound );
    }

    // Exact in float: 24 random bits in [0, 1), or a coarse grid that makes ties likely.
    float draw_level( uint64_t& rng, bool coarse ) noexcept
    {
        return coarse ? static_cast<float>( draw( rng, 4u ) ) / 4.0f : static_cast<float>( draw( rng, 1u << 24u ) ) / 16777216.0f;
    }

    struct Case
    {
        ReadoutFcConfig cfg {};
        Activity activity {};
        IntentReadoutHotState state {};
        Flags flags {};
    };

    // Always valid, except that a class may lack a labelled node in state. The golden model replays these draws.
    Case draw_case( uint64_t& rng )
    {
        Case sample {};
        ReadoutFcConfig& cfg = sample.cfg;
        cfg.num_classes = 2u + draw( rng, 7u );
        uint32_t position = draw( rng, 156u );
        for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
        {
            const uint32_t size = 1u + draw( rng, 6u );
            for ( uint32_t i = 0u; i < size; ++i )
            {
                // The 156 neurons outside [24, 60) and [92, 108), in ascending order.
                const uint32_t shifted = position < 24u ? position : position + 36u;
                cfg.groups[c].push_back( shifted < 92u ? shifted : shifted + 16u );
                position = ( position + 1u ) % 156u;
            }
        }
        const bool coarse = draw( rng, 4u ) == 0u;
        sample.activity = make_activity();
        for ( uint32_t neuron = 0u; neuron < 208u; ++neuron )
        {
            sample.activity[neuron] = draw_level( rng, coarse ) - 0.25f;
        }
        for ( uint32_t node = 0u; node < biocore::kIntentReadoutNodes; ++node )
        {
            sample.state.activity[node] = draw_level( rng, coarse );
            sample.state.intent_class[node] = static_cast<uint16_t>( draw( rng, 10u ) );
        }
        if ( draw( rng, 2u ) == 0u )
        {
            const uint32_t first = draw( rng, 64u );
            for ( uint32_t c = 0u; c < cfg.num_classes; ++c )
            {
                cfg.class_to_intent_node[c] = ( first + ( 7u * c ) ) % 64u;
            }
        }
        cfg.min_confidence = static_cast<float>( draw( rng, 64u ) ) / 128.0f;
        cfg.min_margin = static_cast<float>( draw( rng, 32u ) ) / 256.0f;
        cfg.max_consecutive_same = draw( rng, 4u );
        cfg.reject_on_self_voice = draw( rng, 4u ) != 0u;
        sample.flags = { draw( rng, 8u ) == 0u, draw( rng, 8u ) == 0u, draw( rng, 8u ) != 0u };
        return sample;
    }

    void add_word( uint32_t& crc, uint32_t word ) noexcept
    {
        crc = core::crc32c_update( crc, &word, sizeof( word ) );
    }

    void add_float( uint32_t& crc, float value ) noexcept
    {
        uint32_t word = 0u;
        std::memcpy( &word, &value, sizeof( word ) );
        add_word( crc, word );
    }

    void add_outputs( uint32_t& crc, bool ok, const Outputs& outputs ) noexcept
    {
        add_word( crc, ok ? 1u : 0u );
        add_word( crc, outputs.decision.chosen_class );
        add_float( crc, outputs.decision.top1_score );
        add_float( crc, outputs.decision.top2_score );
        add_float( crc, outputs.decision.margin );
        add_float( crc, outputs.decision.confidence );
        add_word( crc, flag_bits( outputs.decision ) );
        crc = core::crc32c_update( crc, &outputs.telemetry, sizeof( outputs.telemetry ) );
    }

    // Every output bit of 4096 cases on both paths against an independent Python model, on x86_64 and on aarch64.
    void test_golden_stream( TestRun& t )
    {
        uint64_t rng = 0x5EED0005uLL;
        uint32_t crc = 0u;
        Outputs tier0 {};
        Outputs pool {};
        for ( uint32_t i = 0u; i < 4096u; ++i )
        {
            const Case sample = draw_case( rng );
            const bool tier0_ok = evaluate( sample.cfg, sample.activity, sample.flags, tier0 ).ok();
            add_outputs( crc, tier0_ok, tier0 );
            const bool pool_ok = evaluate( sample.cfg, sample.state, sample.flags, pool ).ok();
            add_outputs( crc, pool_ok, pool );
        }
        CHECK_EQ( t, crc, 0x5f33a468u );
    }

    // Reference for the fuzzer: sorts the scores instead of scanning them.
    void apply_reference( const ReadoutFcConfig& cfg, const std::vector<double>& means, bool inhibited, bool self_voice, Outputs& io )
    {
        std::vector<float> scores( means.begin(), means.end() );
        const auto winner = static_cast<uint32_t>( std::max_element( scores.begin(), scores.end() ) - scores.begin() );
        const double total = std::accumulate( scores.begin(), scores.end(), 0.0 );
        std::sort( scores.begin(), scores.end(), std::greater<>() );
        io.decision = {};
        io.decision.top1_score = scores[0u];
        io.decision.top2_score = scores[1u];
        io.decision.margin = scores[0u] - scores[1u];
        io.decision.confidence = total > 0.0 ? static_cast<float>( scores[0u] / total ) : 0.0f;
        ReadoutFcTelemetry& tel = io.telemetry;
        if ( self_voice && cfg.reject_on_self_voice )
        {
            io.decision.suppressed_self_voice = true;
            tel.self_voice_suppressed += 1u;
            return;
        }
        const bool tie = !inhibited && ( io.decision.margin == 0.0f || io.decision.margin < cfg.min_margin );
        if ( inhibited || tie || io.decision.confidence < cfg.min_confidence )
        {
            io.decision.tie_abstained = tie;
            tel.tie_abstains += tie ? 1u : 0u;
            tel.abstains += 1u;
            return;
        }
        tel.consecutive_same = ( tel.consecutive_same != 0u && tel.last_class == winner ) ? tel.consecutive_same + 1u : 1u;
        tel.max_consecutive_same_seen = std::max( tel.max_consecutive_same_seen, tel.consecutive_same );
        tel.last_class = winner;
        tel.wins[winner] += 1u;
        io.decision.chosen_class = winner;
        io.decision.decision_ready = true;
        io.decision.sticking_warning = cfg.max_consecutive_same != 0u && tel.consecutive_same > cfg.max_consecutive_same;
    }

    std::vector<double> reference_means( const Case& sample )
    {
        std::vector<double> means;
        for ( uint32_t c = 0u; c < sample.cfg.num_classes; ++c )
        {
            double sum = 0.0;
            for ( const uint32_t neuron : sample.cfg.groups[c] )
            {
                sum += sample.activity[neuron] > 0.0f ? static_cast<double>( sample.activity[neuron] ) : 0.0;
            }
            means.push_back( sum / static_cast<double>( sample.cfg.groups[c].size() ) );
        }
        return means;
    }

    // Empty when a class has no node.
    std::vector<double> reference_pool_means( const Case& sample )
    {
        std::vector<double> means;
        for ( uint32_t c = 0u; c < sample.cfg.num_classes; ++c )
        {
            const uint32_t node = sample.cfg.class_to_intent_node[c];
            double sum = 0.0;
            uint32_t count = 0u;
            for ( uint32_t i = 0u; i < 64u; ++i )
            {
                const bool mine = node == fc::kIntentNodeUnbound ? sample.state.intent_class[i] == c : i == node;
                sum += mine ? static_cast<double>( sample.state.activity[i] ) : 0.0;
                count += mine ? 1u : 0u;
            }
            if ( count == 0u )
            {
                return {};
            }
            means.push_back( sum / count );
        }
        return means;
    }

    bool outputs_equal( const Outputs& a, const Outputs& b ) noexcept
    {
        return same_bytes( a.decision, b.decision ) && same_bytes( a.telemetry, b.telemetry );
    }

    struct FuzzTotals
    {
        uint32_t violations { 0u };
        uint32_t accepted { 0u };
        uint32_t refused { 0u };
        Outputs tier0 {};
        Outputs pool {};
    };

    void check_valid_case( const Case& sample, FuzzTotals& totals )
    {
        Outputs want = totals.tier0;
        apply_reference( sample.cfg, reference_means( sample ), sample.flags.stn_brake, sample.flags.self_voice, want );
        const bool tier0_ok = evaluate( sample.cfg, sample.activity, sample.flags, totals.tier0 ).ok();
        totals.violations += ( tier0_ok && outputs_equal( totals.tier0, want ) ) ? 0u : 1u;
        totals.accepted += 1u;

        const std::vector<double> pool_means = reference_pool_means( sample );
        want = totals.pool;
        if ( !pool_means.empty() )
        {
            apply_reference( sample.cfg, pool_means, sample.flags.stn_brake || !sample.flags.disinhibited, sample.flags.self_voice,
                             want );
        }
        const bool pool_ok = evaluate( sample.cfg, sample.state, sample.flags, totals.pool ).ok();
        totals.violations += ( pool_ok != pool_means.empty() && outputs_equal( totals.pool, want ) ) ? 0u : 1u;
    }

    // One defect that is invalid in every case: both paths refuse it and leave no trace.
    void check_damaged_case( Case sample, uint64_t& rng, FuzzTotals& totals )
    {
        const std::array<float, 3u> bad_values = { kNaN, kInf, -kInf };
        const float bad = bad_values[draw( rng, 3u )];
        const uint32_t group = draw( rng, sample.cfg.num_classes );
        switch ( draw( rng, 7u ) )
        {
            case 0u:
                sample.cfg.groups[group].clear();
                break;
            case 1u:
                sample.cfg.groups[group].push_back( 208u + draw( rng, 1000u ) );
                break;
            case 2u:
                sample.cfg.groups[group].push_back( sample.cfg.groups[draw( rng, sample.cfg.num_classes )].front() );
                break;
            case 3u:
                sample.cfg.groups[group].push_back( draw( rng, 2u ) == 0u ? 24u + draw( rng, 36u ) : 92u + draw( rng, 16u ) );
                break;
            case 4u:
                sample.cfg.min_margin = bad;
                break;
            case 5u:
                sample.cfg.min_confidence = bad;
                break;
            default:
                sample.activity[draw( rng, 208u )] = bad;
                sample.state.activity[draw( rng, 64u )] = bad;
                break;
        }
        totals.violations += is_rejected( sample.cfg, sample.activity ) && is_rejected( sample.cfg, sample.state ) ? 0u : 1u;
        totals.refused += 1u;
    }

    void test_fuzzer( TestRun& t )
    {
        uint64_t rng = 0x5EED0006uLL;
        FuzzTotals totals {};
        for ( uint32_t i = 0u; i < 40000u; ++i )
        {
            const Case sample = draw_case( rng );
            if ( draw( rng, 4u ) == 0u )
            {
                check_damaged_case( sample, rng, totals );
                continue;
            }
            check_valid_case( sample, totals );
        }
        CHECK_EQ( t, totals.violations, 0u );
        // Every side is exercised.
        CHECK( t, totals.refused > 5000u );
        CHECK( t, totals.accepted > 25000u );
        for ( const ReadoutFcTelemetry& telemetry : { totals.tier0.telemetry, totals.pool.telemetry } )
        {
            CHECK( t, *std::min_element( telemetry.wins.begin(), telemetry.wins.end() ) > 50u );
            CHECK( t, telemetry.tie_abstains > 1000u );
            CHECK( t, telemetry.abstains - telemetry.tie_abstains > 1000u );
            CHECK( t, telemetry.self_voice_suppressed > 1000u );
            CHECK( t, telemetry.max_consecutive_same_seen > 2u );
        }
        const ReadoutFcTelemetry& tier0 = totals.tier0.telemetry;
        CHECK_EQ( t, total_wins( tier0 ) + tier0.abstains + tier0.self_voice_suppressed, totals.accepted );
    }
}  // namespace

void test_training_readout_fc( TestRun& t )
{
    test_config_validation( t );
    test_config_limits( t );
    test_input_defects( t );
    test_bg_is_not_read( t );
    test_scores( t );
    test_ties_and_gates( t );
    test_suppression( t );
    test_streak( t );
    test_saturation( t );
    test_intent_pool( t );
    test_build_from_lesson( t );
    test_av_bridge_chain( t );
    test_golden_stream( t );
    test_fuzzer( t );
}
